"""
Shared functions used by article_final.py:
metrics, cluster (patient-level) bootstrap confidence intervals, Bland-Altman /
prediction-interval plot, UF quantile models and their cross-validation, and the
UF prediction-interval check.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_SEED = 142
PD_TYPE = "CAPD"          # callers override nb_shared.PD_TYPE as needed
quantile_configs = {
    "q10": {"alpha": 0.10, "target_col": "lower_UF"},
    "q50": {"alpha": 0.50, "target_col": "avg_UF"},
    "q90": {"alpha": 0.90, "target_col": "upper_UF"},
}


# ════════════════════════════════════════════════════════════════════════════
# Metrics
# ════════════════════════════════════════════════════════════════════════════
from scipy.stats import pearsonr

def calc_metrics(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    mae      = mean_absolute_error(y_true, y_pred)
    rmse     = np.sqrt(mean_squared_error(y_true, y_pred))
    r2       = r2_score(y_true, y_pred)
    pearson_r, pearson_p = pearsonr(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2,
            'Pearson_r': pearson_r, 'Pearson_p': pearson_p}


# ══════════════════════════════════════════════════════════════════════
# Bootstrap 95% CI utilities (shared by Kt/V and UF)
#
# Why bootstrap?
#   Metrics such as MAE have no simple closed-form standard error. To report a 95% CI,
#   the most general approach is to resample the (y_true, y_pred) pairs of the test set,
#   recompute the metric each time, and take the 2.5 / 97.5 percentiles (percentile bootstrap).
#
# Why cluster bootstrap by default?
#   The same patient has several visits in the test set, which are highly correlated.
#   An ordinary iid bootstrap (resampling rows) treats correlated samples as independent,
#   underestimating variance and giving CIs that are too narrow. Resampling by patient (all of a patient's rows together)
#   respects the repeated-measures structure of the data. Enabled by passing groups=patient IDs.
# ══════════════════════════════════════════════════════════════════════
CI_N_BOOT       = 2000    # number of bootstrap resamples
CI_LEVEL        = 95      # confidence level (%)


# ────────────────────────────────────────────────────────────────────
# Metric functions (all in numpy, avoiding sklearn validation overhead that slows the bootstrap)
# ────────────────────────────────────────────────────────────────────




def pinball_score(y_true, y_pred, alpha):
    """
    Pinball loss (quantile loss), defined as in run_uf_quantile_cv:
        error = y - ŷ;  penalty alpha*error if error >= 0, otherwise (alpha-1)*error
    i.e. under-prediction is penalised by alpha and over-prediction by (1-alpha); lower is better.
    It is a mean of per-sample losses -> like MAE, its CI can be bootstrapped directly.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err    = y_true - y_pred
    return float(np.mean(np.where(err >= 0, alpha * err, (alpha - 1) * err)))


def _m_mae(t, p):
    return float(np.mean(np.abs(t - p)))


def _m_rmse(t, p):
    return float(np.sqrt(np.mean((t - p) ** 2)))


def _m_r2(t, p):
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot == 0:
        return np.nan
    return float(1.0 - np.sum((t - p) ** 2) / ss_tot)


def _m_pearson(t, p):
    if t.std() == 0 or p.std() == 0:
        return np.nan
    return float(np.corrcoef(t, p)[0, 1])


def _build_metric_funcs(pinball_alpha=None):
    """
    Returns {metric name: f(y_true, y_pred)}; inputs are guaranteed to be float ndarrays.
    Pinball needs alpha (the quantile level) -> it appears only when pinball_alpha is passed,
    so a caller who forgets alpha does not get a plausible-looking but wrong number.
    """
    funcs = {
        'MAE':       _m_mae,
        'RMSE':      _m_rmse,
        'R2':        _m_r2,
        'Pearson_r': _m_pearson,
        'Bias':      lambda t, p: float(np.mean(p - t)),      # mean bias (positive = over-prediction)
        'Coverage':  lambda t, p: float(np.mean(t <= p)),     # coverage of a quantile model
    }
    if pinball_alpha is not None:
        funcs['Pinball'] = lambda t, p: pinball_score(t, p, pinball_alpha)
    return funcs


SUPPORTED_CI_METRICS = tuple(_build_metric_funcs(pinball_alpha=0.5).keys())


# ────────────────────────────────────────────────────────────────────
# Core: bootstrap CI
# ────────────────────────────────────────────────────────────────────
def bootstrap_metrics_ci(y_true, y_pred,
                         metrics=('MAE', 'RMSE', 'R2'),
                         groups=None,
                         n_boot=None,
                         ci_level=None,
                         random_state=42,
                         pinball_alpha=None):
    """
    Percentile bootstrap of (y_true, y_pred); returns the point estimate and 95% CI of each metric.

    Parameters
    ----------
    y_true, y_pred : array-like of equal length (observed and predicted values of the test set)
    metrics        : names of the metrics to compute; see SUPPORTED_CI_METRICS
    groups         : array-like or None
        Patient ID. If given, a cluster bootstrap (resampling by patient) is used,
        which is the correct approach for repeated-measures data; None falls back to an ordinary iid bootstrap.
    n_boot         : number of resamples; default CI_N_BOOT
    random_state   : random seed for reproducibility
    pinball_alpha  : required for a Pinball CI; must equal the alpha of that quantile model

    Returns
    -------
    dict {metric: {'point', 'lo', 'hi', 'se', 'n', 'n_clusters', 'n_boot_valid'}}
    """
    n_boot   = CI_N_BOOT   if n_boot   is None else int(n_boot)
    ci_level = CI_LEVEL if ci_level is None else float(ci_level)

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError(f'y_true ({len(y_true)}) and y_pred ({len(y_pred)}) differ in length')

    # Drop pairs where either side is NaN/inf
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if groups is not None:
        groups = np.asarray(groups).ravel()
        if len(groups) != len(ok):
            raise ValueError(f'groups ({len(groups)}) and y ({len(ok)}) differ in length')
        groups = groups[ok]
    y_true, y_pred = y_true[ok], y_pred[ok]
    n = len(y_true)
    if n == 0:
        raise ValueError('no valid samples to compute a CI')

    funcs = _build_metric_funcs(pinball_alpha)
    if 'Pinball' in metrics and pinball_alpha is None:
        print('  ⚠ Pinball CI requested but pinball_alpha not given → skipping Pinball')
    metrics = [m for m in metrics if m in funcs]

    # cluster bootstrap: first collect the row indices of each patient
    if groups is None:
        cluster_idx = None
        n_clusters  = None
    else:
        uniq        = pd.unique(groups)
        cluster_idx = [np.flatnonzero(groups == g) for g in uniq]
        n_clusters  = len(uniq)

    rng  = np.random.RandomState(random_state)
    boot = {m: np.full(n_boot, np.nan) for m in metrics}

    for b in range(n_boot):
        if cluster_idx is None:
            idx = rng.randint(0, n, n)                       # resample rows
        else:
            pick = rng.randint(0, n_clusters, n_clusters)    # resample patients
            idx  = np.concatenate([cluster_idx[k] for k in pick])
        tb, pb = y_true[idx], y_pred[idx]
        for m in metrics:
            try:
                boot[m][b] = funcs[m](tb, pb)
            except Exception:
                boot[m][b] = np.nan

    lo_q, hi_q = (100 - ci_level) / 2, 100 - (100 - ci_level) / 2
    out = {}
    for m in metrics:
        vals  = boot[m][np.isfinite(boot[m])]
        point = funcs[m](y_true, y_pred)
        out[m] = {
            'point':        float(point) if np.isfinite(point) else np.nan,
            'lo':           float(np.percentile(vals, lo_q)) if len(vals) else np.nan,
            'hi':           float(np.percentile(vals, hi_q)) if len(vals) else np.nan,
            'se':           float(np.std(vals, ddof=1))      if len(vals) > 1 else np.nan,
            'n':            int(n),
            'n_clusters':   n_clusters,
            'n_boot_valid': int(len(vals)),
        }
    return out


# ════════════════════════════════════════════════════════════════════════════
# UF quantile models (q10 / q50 / q90)
# ════════════════════════════════════════════════════════════════════════════
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

def make_quantile_models(alpha):
    return {
        'LightGBM': {
            'model': lgb.LGBMRegressor(
                objective='quantile', alpha=alpha,
                n_estimators=1000, max_depth=5, learning_rate=0.01,
                num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=0.1,
                random_state=RANDOM_SEED, verbose=-1),
            'use_scaled': False,
        },
        'XGBoost': {
            'model': xgb.XGBRegressor(
                objective='reg:quantileerror', quantile_alpha=alpha,
                n_estimators=1000, max_depth=5, learning_rate=0.01,
                subsample=0.8, colsample_bytree=0.8,
                random_state=RANDOM_SEED, verbosity=0),
            'use_scaled': False,
        },
        'CatBoost': {
            'model': CatBoostRegressor(
                loss_function=f'Quantile:alpha={alpha}',
                iterations=1000, depth=5, learning_rate=0.01,
                random_seed=RANDOM_SEED, verbose=0),
            'use_scaled': False,
        },
        'GradientBoosting': {
            'model': GradientBoostingRegressor(
                loss='quantile', alpha=alpha,
                n_estimators=1000, max_depth=5, learning_rate=0.01,
                subsample=0.8, random_state=RANDOM_SEED),
            'use_scaled': False,
        },
        'HistGradientBoosting': {
            'model': HistGradientBoostingRegressor(
                loss='quantile', quantile=alpha,
                max_iter=1000, max_depth=5, learning_rate=0.01,
                random_state=RANDOM_SEED),
            'use_scaled': False,
        },
    }


from sklearn.base import clone

def run_uf_quantile_cv(feature_cols=None,
                       X_train=None, X_test=None,
                       y_train=None, y_test_=None,
                       groups=None):
    """
    Run cross-validation for several quantile targets and select one common best model.

    Overview:
      1. For each quantile (e.g. q10, q50, q90), run 5-fold GroupKFold CV
      2. Record CV Pinball loss, MAE, RMSE, R2 and Coverage of each model for each quantile
      3. Sum CV Pinball loss across quantiles and rank the candidate model types by it
      4. Starting from the top-ranked, take the first candidate whose q10 / q50 / q90
         predictions do not cross on the held-out test records (in all four reported models the top-ranked CV candidate was selected)
      5. Return the test results of that model type (retrained on all training data) for each quantile

    Parameters
    ----------
    feature_cols : dict {q_name: [col_list]}, optional
        Feature columns to use for each quantile.
        If not given, every quantile uses all columns of X_train.
    X_train / X_test : DataFrame
        Training / test features.
    y_train / y_test_ : DataFrame
        Training / test labels (lower_UF / avg_UF / upper_UF).
    groups : array-like
        Groups for GroupKFold (patient IDs).

    Returns
    -------
    uf_trained_models : dict
        key = q_name; value holds the full training information for that quantile:
          - best_name       : name of the final common model
          - best_model      : best model object after retraining
          - all_trained     : all candidate models after retraining (for later flexible use)
          - q_models_config : settings of each candidate model for that quantile
          - imputer / scaler: fitted objects for preprocessing new data
          - alpha           : quantile level (e.g. 0.1, 0.5, 0.9)
          - target_col      : target column name
          - feature_cols    : list of feature columns used
          - cv_results      : evaluation metrics of each fold
          - cv_preds        : y_true / y_pred of each fold (for plots or diagnostics)
          - y_te_true       : test-set observed values
          - y_te_pred       : test-set predicted values
          - valid_test_mask : boolean mask of test rows whose target is not NaN
    """

    # ══════════════════════════════════════════════════════════════════
    # Step 1: data sources (passed in by the caller)
    # ══════════════════════════════════════════════════════════════════
    _X_train      = X_train
    _X_test       = X_test
    _y_UF_train   = y_train
    _y_UF_test    = y_test_
    _groups_train = groups

    # Trained models and related information for each quantile
    uf_trained_models = {}
    # CV summary statistics across all quantiles (used for the cross-quantile ranking at the end)
    cv_summary_rows   = []

    # ══════════════════════════════════════════════════════════════════
    # Step 2: process each quantile in turn
    # ══════════════════════════════════════════════════════════════════
    for q_name, cfg in quantile_configs.items():
        # Quantile level (e.g. 0.1, 0.5, 0.9) and the corresponding target column
        alpha      = cfg['alpha']
        target_col = cfg['target_col']

        # Build all candidate models for this alpha (LightGBM, XGBoost, CatBoost, GBR, HistGB)
        q_models   = make_quantile_models(alpha)

        # ── 2-1. Filter NaN: samples with a NaN target cannot be used for training or evaluation ──
        y_train_full = _y_UF_train[target_col]   # training targets (including NaN)
        y_test_full  = _y_UF_test[target_col]    # test targets (including NaN)
        valid_train  = y_train_full.notna().values  # boolean mask of valid training samples
        valid_test   = y_test_full.notna().values   # boolean mask of valid test samples

        # Keep valid samples only, as numpy arrays for the steps below
        y_tr_arr = y_train_full[valid_train].values
        y_te_arr = y_test_full[valid_test].values

        # ── 2-2. Select feature columns ──
        if feature_cols and q_name in feature_cols:
            # If the caller specified a feature subset for this quantile, use it
            cols     = feature_cols[q_name]
            X_tr_arr = _X_train[cols].values[valid_train]
            X_te_arr = _X_test[cols].values[valid_test]
        else:
            # Otherwise use all columns
            cols     = list(_X_train.columns)
            X_tr_arr = np.array(_X_train)[valid_train]
            X_te_arr = np.array(_X_test)[valid_test]

        # Group labels of the valid training samples (GroupKFold needs patient IDs)
        groups_cv = _groups_train.values[valid_train]

        # Print basic information for this quantile
        print(f'\n{"="*65}')
        print(f' {q_name.upper()} (alpha={alpha}) | target={target_col}')
        print(f' features={len(cols)} | train={len(y_tr_arr)} / test={len(y_te_arr)}')
        print(f'{"="*65}')

        # ══════════════════════════════════════════════════════════════
        # Step 3: 5-fold GroupKFold cross-validation
        #   GroupKFold ensures samples of the same group never appear in both train and val,
        #   avoiding data leakage.
        # ══════════════════════════════════════════════════════════════
        gkf = GroupKFold(n_splits=5)

        # Initialise CV result containers
        #   cv_results: {model_name: [fold_0_metrics, fold_1_metrics, ...]}
        cv_results = {name: [] for name in q_models}
        #   cv_preds: {model_name: {'y_true': [...], 'y_pred': [...]}}
        #   Predictions of all folds are pooled for later calibration plots
        cv_preds   = {name: {'y_true': [], 'y_pred': []} for name in q_models}

        for fold, (tr_idx, val_idx) in enumerate(
                gkf.split(X_tr_arr, y_tr_arr, groups=groups_cv)):

            # Split this fold into training and validation data
            X_f_tr_raw  = X_tr_arr[tr_idx]
            X_f_val_raw = X_tr_arr[val_idx]
            y_f_tr      = y_tr_arr[tr_idx]
            y_f_val     = y_tr_arr[val_idx]

            # ── Preprocessing: fitted separately in each fold so val information does not leak into train ──

            # Median imputation (handles NaN in features)
            # Note: fit on the train fold only; the val fold is only transformed
            fold_imputer   = SimpleImputer(strategy='median')
            X_f_tr_imp     = fold_imputer.fit_transform(X_f_tr_raw)
            X_f_val_imp    = fold_imputer.transform(X_f_val_raw)

            # Standardisation (Z-score normalisation)
            # Also fitted on the train fold only
            fold_scaler    = StandardScaler()
            X_f_tr_scaled  = fold_scaler.fit_transform(X_f_tr_imp)
            X_f_val_scaled = fold_scaler.transform(X_f_val_imp)

            # ── Train and evaluate each candidate model ──
            for model_name, config in q_models.items():
                # Some models need standardised features (e.g. Ridge), others do not (e.g. GBR, LGBM)
                X_f_tr  = X_f_tr_scaled  if config['use_scaled'] else X_f_tr_imp
                X_f_val = X_f_val_scaled if config['use_scaled'] else X_f_val_imp

                # clone gives a fresh model each time, unaffected by the previous fold
                m = clone(config['model'])
                m.fit(X_f_tr, y_f_tr)
                y_pred = m.predict(X_f_val)

                # Collect predictions of all folds (for later diagnostics)
                cv_preds[model_name]['y_true'].extend(y_f_val.tolist())
                cv_preds[model_name]['y_pred'].extend(y_pred.tolist())

                # ── Pinball loss (the core loss of quantile regression) ──
                # Formula: L(y, ŷ) = alpha * max(y-ŷ, 0) + (1-alpha) * max(ŷ-y, 0)
                # Intuition: under-prediction is penalised by alpha, over-prediction by (1-alpha)
                errors  = y_f_val - y_pred
                pinball = np.mean(np.where(errors >= 0,
                                           alpha * errors,       # under-prediction (observed > predicted)
                                           (alpha - 1) * errors  # over-prediction (observed < predicted)
                                           ))

                # ── Coverage: share of samples where the prediction is above the observed value ──
                # Ideally close to alpha (e.g. Coverage of q90 should be about 0.90)
                cv_results[model_name].append({
                    'MAE':      mean_absolute_error(y_f_val, y_pred),
                    'RMSE':     np.sqrt(mean_squared_error(y_f_val, y_pred)),
                    'R2':       r2_score(y_f_val, y_pred),
                    'Pinball':  pinball,
                    'Coverage': float(np.mean(y_f_val <= y_pred)),  # share with observed ≤ predicted
                })

        # ══════════════════════════════════════════════════════════════
        # Step 4: CV summary statistics for this quantile (mean ± std)
        # ══════════════════════════════════════════════════════════════
        print(f'\n--- CV results summary ---')
        cv_df_rows = []
        for model_name, folds in cv_results.items():
            row = {'model': model_name}
            for metric in ['MAE', 'RMSE', 'R2', 'Pinball', 'Coverage']:
                vals = [f[metric] for f in folds]
                row[f'{metric}_mean'] = np.mean(vals)   # mean over 5 folds
                row[f'{metric}_std']  = np.std(vals)    # SD over 5 folds (stability indicator)
            cv_df_rows.append(row)

        # Sort by Pinball_mean ascending (lower Pinball is better)
        cv_df = (pd.DataFrame(cv_df_rows)
                   .set_index('model')
                   .sort_values('Pinball_mean'))
        print(cv_df[['MAE_mean', 'RMSE_mean', 'R2_mean',
                      'Pinball_mean', 'Coverage_mean']].round(3))

        # ══════════════════════════════════════════════════════════════
        # Step 5: retrain all candidate models on all training data (full retrain)
        #   CV is used only for model selection; the final model is trained on the full data for best generalisation.
        # ══════════════════════════════════════════════════════════════

        # Full-train preprocessing (fitted on the full training set)
        final_imputer = SimpleImputer(strategy='median')
        X_tr_imp_full = final_imputer.fit_transform(X_tr_arr)
        X_te_imp      = final_imputer.transform(X_te_arr)   # test set is only transformed

        final_scaler  = StandardScaler()
        X_tr_scaled   = final_scaler.fit_transform(X_tr_imp_full)
        X_te_scaled   = final_scaler.transform(X_te_imp)

        # Retrain every candidate so the cross-quantile common selection below can use them directly
        all_trained = {}
        for model_name, config in q_models.items():
            X_tr_ = X_tr_scaled if config['use_scaled'] else X_tr_imp_full
            m = clone(config['model'])
            m.fit(X_tr_, y_tr_arr)
            all_trained[model_name] = m

        # ── Store all information for this quantile (best_name / best_model / y_te_pred are overwritten by the common selection below) ──
        uf_trained_models[q_name] = {
            'best_name':       cv_df['Pinball_mean'].idxmin(),  # provisional best (overwritten later by the common best)
            'best_model':      None,           # filled in after the cross-quantile selection
            'all_trained':     all_trained,    # all candidate models after retraining
            'q_models_config': q_models,       # candidate model settings (incl. use_scaled)
            'imputer':         final_imputer,  # fitted imputer (for predicting new data)
            'scaler':          final_scaler,   # fitted scaler
            'alpha':           alpha,
            'target_col':      target_col,
            'feature_cols':    cols,
            'cv_results':      cv_results,
            'cv_preds':        cv_preds,
            'y_te_true':       y_te_arr,       # test-set observed values
            'y_te_pred':       None,           # filled in below
            'valid_test_mask': valid_test,     # test-set valid-sample mask
        }

        # Add all model statistics of this quantile to the global summary (for the cross-quantile ranking)
        for row in cv_df_rows:
            row.update({'q_name':     q_name,
                        'alpha':      alpha,
                        'target':     target_col,
                        'n_features': len(cols),
                        'is_best':    False})  # best model is flagged below
            cv_summary_rows.append(row)

    # ════════════════════════════════════════════════════════════════════
    # Step 6: choose one common model type across quantiles
    #
    #   q10 / q50 / q90 use the same model type to reduce the risk of the three prediction lines crossing.
    #   Candidates are ranked by summed CV pinball loss (q10 + q50 + q90); the
    #   first candidate whose q10/q50/q90 predictions do not cross on the held-out
    #   test records is used (in all four reported models the top-ranked CV
    #   candidate was selected).
    # ════════════════════════════════════════════════════════════════════

    # Order quantiles by alpha ascending (e.g. q10 < q50 < q90)
    q_names_ordered = sorted(quantile_configs.keys(),
                             key=lambda q: quantile_configs[q]['alpha'])
    model_names = list(uf_trained_models[q_names_ordered[0]]['q_models_config'].keys())

    # ── 6-1. Sum the CV Pinball loss of each model type over all quantiles ──
    total_pinball = {}
    for m in model_names:
        total_pinball[m] = sum(
            next(r['Pinball_mean'] for r in cv_summary_rows
                 if r['q_name'] == q and r['model'] == m)
            for q in q_names_ordered
        )
    # Sort ascending (lower summed Pinball is considered first)
    ranked = sorted(total_pinball.items(), key=lambda x: x[1])

    print('\n' + '='*65)
    print(' Global CV Pinball ranking (summed over quantiles)')
    print('='*65)
    for m, pb in ranked:
        per_q = '  '.join(
            f"{q}: {next(r['Pinball_mean'] for r in cv_summary_rows if r['q_name']==q and r['model']==m):.3f}"
            for q in q_names_ordered
        )
        print(f'  {m:<28} total={pb:.4f}  |  {per_q}')

    # ── 6-2. Find test samples with valid targets for all three quantiles (crossing must be judged on these) ──
    # The three prediction lines can only be compared where all three quantile targets are non-NaN
    common_valid = np.ones(len(_X_test), dtype=bool)
    for q_name in q_names_ordered:
        target_col = quantile_configs[q_name]['target_col']
        common_valid &= _y_UF_test[target_col].notna().values

    # ── 6-3. Test candidates in order of Pinball rank for absence of crossing ──
    print(f'\n--- Crossing check (common valid test samples n={common_valid.sum()}) ---')
    final_best_name = None
    for candidate, total_pb in ranked:
        q_preds = {}
        for q_name in q_names_ordered:
            stored   = uf_trained_models[q_name]
            cols     = stored['feature_cols']
            config   = stored['q_models_config'][candidate]

            # Take the features of the common valid samples and transform with the fitted imputer/scaler
            X_te_raw = _X_test[cols].values[common_valid]
            X_te_imp = stored['imputer'].transform(X_te_raw)
            X_te_fin = stored['scaler'].transform(X_te_imp) if config['use_scaled'] else X_te_imp

            # Predict the test set with this (retrained) candidate
            q_preds[q_name] = stored['all_trained'][candidate].predict(X_te_fin)

        # Check adjacent quantiles for crossing (lower-quantile prediction > higher-quantile prediction)
        crossing = False
        for i in range(len(q_names_ordered) - 1):
            q_lo, q_hi = q_names_ordered[i], q_names_ordered[i + 1]
            n_cross = int(np.sum(q_preds[q_lo] > q_preds[q_hi]))
            if n_cross > 0:
                crossing = True
                print(f'  {candidate}: {q_lo} > {q_hi} crossing in {n_cross} rows → skip')
                break  # candidate excluded; break and test the next one

        if not crossing:
            # Found the first non-crossing candidate with the lowest Pinball
            final_best_name = candidate
            print(f'  {candidate}: no crossing ✓')
            break

    # ── 6-4. Safeguard: if every candidate crosses, fall back to the one with the lowest Pinball ──
    if final_best_name is None:
        final_best_name = ranked[0][0]
        print(f'  Warning: all candidates cross, fallback → {final_best_name}')

    print(f'\nBest common model: {final_best_name}  (total Pinball={total_pinball[final_best_name]:.4f})')

    # ════════════════════════════════════════════════════════════════════
    # Step 7: update the results of each quantile with the common best model
    #   - update best_name / best_model (pointing to the final common model)
    #   - re-predict on each quantile's own valid test samples and compute the final metrics
    # ════════════════════════════════════════════════════════════════════
    print('\n--- Common model test results ---')
    for q_name in q_names_ordered:
        stored = uf_trained_models[q_name]
        alpha  = stored['alpha']
        cols   = stored['feature_cols']
        config = stored['q_models_config'][final_best_name]

        # Use each quantile's own valid-test mask, which may differ from common_valid
        valid_test    = stored['valid_test_mask']
        y_te_arr      = stored['y_te_true']

        # Preprocessing: use the imputer/scaler fitted during the full train
        X_te_raw      = _X_test[cols].values[valid_test]
        X_te_imp      = stored['imputer'].transform(X_te_raw)
        X_te_fin      = stored['scaler'].transform(X_te_imp) if config['use_scaled'] else X_te_imp

        # Predict the test set with the common best model
        y_te_pred_new = stored['all_trained'][final_best_name].predict(X_te_fin)

        # Test-set Pinball loss
        errors_te  = y_te_arr - y_te_pred_new
        pinball_te = np.mean(np.where(errors_te >= 0,
                                      alpha * errors_te,
                                      (alpha - 1) * errors_te))

        print(f'\n  [{q_name}] alpha={alpha}')
        print(f'    MAE={mean_absolute_error(y_te_arr, y_te_pred_new):.1f}  '
              f'RMSE={np.sqrt(mean_squared_error(y_te_arr, y_te_pred_new)):.1f}  '
              f'Pinball={pinball_te:.3f}  '
              f'Coverage={float(np.mean(y_te_arr <= y_te_pred_new)):.3f}  (target={alpha})')

        # Write the final results back to uf_trained_models
        stored['best_name']  = final_best_name           # common model name
        stored['best_model'] = stored['all_trained'][final_best_name]  # model object
        stored['y_te_pred']  = y_te_pred_new             # final test-set predictions

    # Flag the final selected best model in the global summary
    for row in cv_summary_rows:
        row['is_best'] = (row['model'] == final_best_name)

    return uf_trained_models


# ════════════════════════════════════════════════════════════════════════════
# UF prediction-interval check
# ════════════════════════════════════════════════════════════════════════════
def uf_interval_coverage(models_dict, data_dict, quantile_configs,
                         n_boot=2000, random_state=42, sessions='single'):
    """Proportion of observed UF within the predicted Q10–Q90 interval on test sessions with a single recorded UF value.

    For sessions recorded as a range, avg_UF is the midpoint of the bounds, and Q10/Q90 are trained to predict those bounds,
    so evaluating the interval on them is optimistic; single-value sessions have no bounds and were never Q10/Q90 targets,
    so their avg_UF is an independent observation.

    data_dict : {label: (X_test_df, y_UF_test_df, groups_test)}; index must align with the models' test set
    Returns {label: dict(n, n_patients, inside, inside_ci, cov_q10, cov_q90, n_cross)}
    """
    q_names = sorted(quantile_configs.keys(), key=lambda q: quantile_configs[q]['alpha'])
    q_lo, q_mid, q_hi = q_names
    rng = np.random.RandomState(random_state)
    out = {}
    for label, m in models_dict.items():
        X_te, y_te, grp = data_dict[label]
        # sessions='single': single UF value only; sessions='all': all sessions with an average UF (midpoint for range records)
        if sessions == 'single':
            single = (y_te['avg_UF'].notna() & y_te['lower_UF'].isna() & y_te['upper_UF'].isna()).values
        else:
            single = y_te['avg_UF'].notna().values
        y = y_te['avg_UF'].values[single].astype(float)
        g = np.asarray(grp)[single]
        preds = {}
        for q in (q_lo, q_mid, q_hi):
            st = m[q]
            cols = st['feature_cols']
            cfg = st['q_models_config'][st['best_name']]
            X_imp = st['imputer'].transform(X_te[cols].values[single])
            X_fin = st['scaler'].transform(X_imp) if cfg['use_scaled'] else X_imp
            preds[q] = st['best_model'].predict(X_fin)
        lo, mid, hi = preds[q_lo], preds[q_mid], preds[q_hi]
        inside_vec = (y >= lo) & (y <= hi)

        # Patient-level cluster bootstrap 95% CI
        pts = np.unique(g)
        idx_by_pt = {p: np.where(g == p)[0] for p in pts}
        boots = []
        for _ in range(n_boot):
            samp = rng.choice(pts, len(pts), replace=True)
            ii = np.concatenate([idx_by_pt[p] for p in samp])
            boots.append(inside_vec[ii].mean())
        res = dict(n=int(single.sum()), n_patients=int(len(pts)),
                   inside=float(inside_vec.mean()),
                   inside_ci=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
                   cov_q10=float(np.mean(y <= lo)), cov_q90=float(np.mean(y <= hi)),
                   n_cross=int(np.sum((lo > mid) | (mid > hi))))
        out[label] = res

    for k, r in out.items():
        print(f"[UF interval check: {sessions}] {PD_TYPE} | {k} | n={r['n']} patients={r['n_patients']} | "
              f"within [Q10,Q90]={r['inside']*100:.1f}% (95% CI {r['inside_ci'][0]*100:.1f}–{r['inside_ci'][1]*100:.1f}) | "
              f"cov_Q10={r['cov_q10']*100:.1f}% cov_Q90={r['cov_q90']*100:.1f}% | crossings={r['n_cross']}")
    return out

