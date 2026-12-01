"""
Final Kt/V and UF models and the test-set results reported in the manuscript.

Kt/V (CAPD / APD x without / with prior data)
  * Predictors: 7 body-size / patient variables + 5 re-parameterised prescription
    variables (total_vol_per_TBW, icodextrin_vol_share, glucose_conc_wmean,
    total_staytime, icodextrin_staytime). The with-prior models add the same 5 variables
    for the previous prescription (previous volume divided by the current TBW).
  * Monotone constraints: total_vol_per_TBW and glucose_conc_wmean non-decreasing.
  * Candidate algorithms (all support monotone constraints): Ridge / Lasso / ElasticNet
    (sign-constrained), XGBoost, LightGBM, CatBoost, HistGradientBoosting and
    RandomForest (monotonic_cst, 500 trees, other settings default).
  * Patient-grouped 5-fold CV; the algorithm with the lowest CV MAE is selected.
    Linear winner -> alpha tuned by CV. All available predictors are used (no predictor reduction).
UF (quantile regression, q10 / q50 / q90)
  * run_uf_quantile_cv in nb_shared.py, without and with prior data.

Patient-level train/test split: GroupShuffleSplit, test 30 %, seed 142.

    python article_final.py [--skip-uf] [--skip-ktv]
Outputs: model/article_final/, log/article_final/
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import catboost
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

import nb_shared as nb
from export_model_metrics import predict_ktv
from features import BoundedRidge, SignConstrainedLinear, build_constraints, to_spec
from modeling import Prep, make_model as make_tree
from data import ROOT, add_data_argument, load_and_prepare, use_records

sys.stdout.reconfigure(encoding="utf-8")
# Feature specification: current and previous prescriptions both use the 5 re-parameterised variables
SPEC = "reparam_prev"
SEED = 142
SPLIT_SEED = 142   # patient-level train/test split (GroupShuffleSplit, test 30 %)
OUT_MODEL = ROOT / "model" / "article_final"
OUT_LOG = ROOT / "log" / "article_final"
for _d in (OUT_MODEL, OUT_LOG):
    _d.mkdir(parents=True, exist_ok=True)

LINEAR = ("Ridge", "Lasso", "ElasticNet")
TREES = ("XGBoost", "LightGBM", "CatBoost", "HistGB", "RandomForest")
GARDEN = LINEAR + TREES
ALPHA_GRID = {"Ridge": [0.001, 0.01, 0.1, 1, 5, 10, 50, 100, 500, 1000],
              "Lasso": [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1],
              "ElasticNet": [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]}
COHORT_LABEL = {"without": "without prior data", "with": "with prior data"}


def make_model(name, cst, alpha=None):
    if name == "Ridge":
        return BoundedRidge(alpha=1.0 if alpha is None else alpha, cst=cst)
    if name == "Lasso":
        return SignConstrainedLinear("lasso", 0.01 if alpha is None else alpha, cst=cst)
    if name == "ElasticNet":
        return SignConstrainedLinear("enet", 0.01 if alpha is None else alpha, 0.5, cst=cst)
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1, monotonic_cst=list(cst))
    return make_tree(name, cst)


def log(msg=""):
    print(msg, flush=True)
    with open(OUT_LOG / "run.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ════════════════════════════════════════════════════════════════════════════
# Kt/V
# ════════════════════════════════════════════════════════════════════════════
def cv_garden(X, y_log, groups, cols, cst, names, alpha=None):
    """Return {name: {metric_mean, metric_sd}}; metrics computed on the original scale (exp)."""
    gkf = GroupKFold(n_splits=5)
    A = X[cols].to_numpy(float)
    y = np.asarray(y_log).ravel()
    per = {n: [] for n in names}
    for tr, va in gkf.split(A, y, groups=np.asarray(groups)):
        cache = {}
        for n in names:
            s = (n in LINEAR) if alpha is None else True
            if s not in cache:
                p = Prep(s).fit(A[tr])
                cache[s] = (p.transform(A[tr]), p.transform(A[va]))
            a, b = cache[s]
            m = make_model(n if alpha is None else alpha[0], cst,
                           None if alpha is None else n).fit(a, y[tr])
            met = nb.calc_metrics(np.exp(y[va]), np.exp(m.predict(b)))
            per[n].append(met)
    out = {}
    for n, folds in per.items():
        r = {}
        for k in ("MAE", "RMSE", "R2"):
            v = [f[k] for f in folds]
            r[f"{k}_mean"], r[f"{k}_sd"] = float(np.mean(v)), float(np.std(v))
        out[n] = r
    return out


def fit_final_ktv(pd_type, cohort, Xtr, ytr, gtr):
    cols = [c for c in Xtr.columns if Xtr[c].notna().any()]
    cst, _ = build_constraints(cols, pd_type, SPEC, True, verbose=False)
    cv = cv_garden(Xtr, ytr, gtr, cols, cst, GARDEN)
    best = min(cv, key=lambda n: cv[n]["MAE_mean"])
    info = {"cv": cv, "best": best}
    y = np.asarray(ytr).ravel()
    if best in LINEAR:
        keep = cols
        cst, hit = build_constraints(keep, pd_type, SPEC, True, tag=f"{pd_type} {cohort}")
        cv_a = cv_garden(Xtr, y, gtr, keep, cst, ALPHA_GRID[best], alpha=(best,))
        alpha = min(cv_a, key=lambda a: cv_a[a]["MAE_mean"])
        prep = Prep(True).fit(Xtr[keep].to_numpy(float))
        m = make_model(best, cst, alpha).fit(prep.transform(Xtr[keep].to_numpy(float)), y)
        info.update(alpha=alpha,
                    at_bound=[keep[j] for j in m.at_bound_])
        model, feats, name = m.to_sklearn(), keep, f"{best} (alpha={alpha:g})"
    else:
        cst, hit = build_constraints(cols, pd_type, SPEC, True, tag=f"{pd_type} {cohort}")
        prep = Prep(False).fit(Xtr[cols].to_numpy(float))
        model = make_model(best, cst).fit(prep.transform(Xtr[cols].to_numpy(float)), y)
        feats, name = cols, best
        info.update(at_bound=[])
    bundle = {
        "model": model, "imputer": prep.imp, "scaler": prep.sc,
        "use_scaled": prep.scaled, "feature_cols": feats, "features": feats,
        "feature_names": feats, "model_name": name, "feature_spec": SPEC,
        "prev_per_tbw": True,
        "monotone_constraints": {"increasing": hit, "at_bound": info["at_bound"]},
        "n_constrained": len(hit), "target": "log_KT/V_urea",
        "version": f"article_final_{cohort}_prior", "n_train": int(len(Xtr)),
        "split_seed": SPLIT_SEED,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "package_versions": {"sklearn": sklearn.__version__, "xgboost": xgb.__version__,
                             "lightgbm": lgb.__version__, "catboost": catboost.__version__},
        "note": "re-parameterised prescription features + monotone constraints; apply np.exp()",
    }
    n_in = getattr(model, "n_features_in_", None) or model.feature_count_
    assert n_in == len(feats) == prep.imp.n_features_in_
    return bundle, info, prep


def shap_importance(model, prep, Xtr, Xte, feats, linear):
    """Mean |SHAP| on the test set and the direction (correlation of value with SHAP) per predictor."""
    A_tr = prep.transform(Xtr[feats].to_numpy(float))
    A_te = prep.transform(Xte[feats].to_numpy(float))
    ex = shap.LinearExplainer(model, A_tr) if linear else shap.TreeExplainer(model)
    sv = ex.shap_values(A_te)
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    direction = pd.Series([np.corrcoef(A_te[:, i], sv[:, i])[0, 1] if A_te[:, i].std() > 0 else np.nan
                           for i in range(len(feats))], index=feats)
    return pd.DataFrame({"mean_abs_shap": imp, "corr_value_shap": direction.reindex(imp.index)})


def load_data(pd_type, **kw):
    return load_and_prepare(pd_type, prev_per_tbw=True, **kw)


def run_ktv():
    cv_rows, test_rows, shap_tabs = [], [], []
    for pd_type in ("CAPD", "APD"):
        nb.PD_TYPE = pd_type
        D = load_data(pd_type)
        sets = {"without": (D["X_train_raw"], D["y_train_log"], D["groups_train"],
                            D["X_test_raw"], D["y_test"]),
                "with": (D["X_train_prior"], D["y_train_prior_log"], D["groups_train_prior"], D["X_test_prior"], D["y_test_prior"])}


        for cohort, (Xtr0, ytr, gtr, Xte0, yte) in sets.items():
            t0 = time.time()
            Xtr, Xte = to_spec(Xtr0, pd_type, SPEC), to_spec(Xte0, pd_type, SPEC)
            bundle, info, prep = fit_final_ktv(pd_type, cohort, Xtr, ytr, gtr)
            feats = bundle["feature_cols"]
            for n, r in info["cv"].items():
                cv_rows.append({"pd_type": pd_type, "cohort": cohort, "model": n,
                                "n_train": len(Xtr), "n_features": Xtr.shape[1],
                                "selected": n == info["best"], **r})
            path = OUT_MODEL / f"{pd_type}_ktv_{cohort}_prior.pkl"
            joblib.dump(bundle, path)
            assert np.allclose(predict_ktv(bundle, Xtr.iloc[:20]),
                               predict_ktv(joblib.load(path), Xtr.iloc[:20]))

            y = np.asarray(yte).ravel()
            pred = predict_ktv(bundle, Xte)
            groups_te = D["patient_id"].loc[Xte0.index].to_numpy()
            ci = nb.bootstrap_metrics_ci(y, pred, metrics=["MAE", "RMSE", "R2", "Pearson_r"],
                                         groups=groups_te, random_state=SEED)
            row = {"pd_type": pd_type, "cohort": cohort, "model": bundle["model_name"],
                   "n_features": len(feats), "n_test": len(y),
                   "n_patients": int(len(np.unique(groups_te)))}
            for k, d in ci.items():
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = d["point"], d["lo"], d["hi"]
            diff = pred - y
            row.update(bias=float(diff.mean()), loa_lo=float(diff.mean() - 1.96 * diff.std()),
                       loa_hi=float(diff.mean() + 1.96 * diff.std()),
                       constrained=";".join(bundle["monotone_constraints"]["increasing"]),
                       alpha=info.get("alpha"))
            test_rows.append(row)

            # SHAP importance
            linear = info["best"] in LINEAR
            st = shap_importance(bundle["model"], prep, Xtr, Xte, feats, linear)
            st.insert(0, "cohort", cohort)
            st.insert(0, "pd_type", pd_type)
            shap_tabs.append(st.reset_index().rename(columns={"index": "feature"}))
            log(f"[Kt/V] {pd_type} {cohort}: CV best={info['best']} → {bundle['model_name']}  "
                f"test MAE={row['MAE']:.4f} R2={row['R2']:.4f}  ({time.time() - t0:.0f}s)")

    pd.DataFrame(cv_rows).to_csv(OUT_LOG / "ktv_cv.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_rows).to_csv(OUT_LOG / "ktv_test.csv", index=False, encoding="utf-8-sig")
    pd.concat(shap_tabs).to_csv(OUT_LOG / "ktv_shap_importance.csv", index=False, encoding="utf-8-sig")


# ════════════════════════════════════════════════════════════════════════════
# UF
# ════════════════════════════════════════════════════════════════════════════
def uf_tables(res, pd_type, cohort, X_te, y_te, groups_te):
    cv_rows, test_rows = [], []
    q_order = ("q10", "q50", "q90")
    best = res["q50"]["best_name"]
    total = {m: sum(np.mean([f["Pinball"] for f in res[q]["cv_results"][m]]) for q in q_order)
             for m in res["q50"]["cv_results"]}
    for q in q_order:
        st = res[q]
        for m, folds in st["cv_results"].items():
            r = {"pd_type": pd_type, "cohort": cohort, "model": m, "quantile": q,
                 "alpha": st["alpha"], "total_pinball": total[m], "selected": m == best,
                 "n_features": len(st["feature_cols"])}
            for k in ("MAE", "RMSE", "Pinball", "Coverage"):
                v = [f[k] for f in folds]
                r[f"{k}_mean"], r[f"{k}_sd"] = float(np.mean(v)), float(np.std(v))
            cv_rows.append(r)
        g = np.asarray(groups_te)[st["valid_test_mask"]]
        ci = nb.bootstrap_metrics_ci(st["y_te_true"], st["y_te_pred"],
                                     metrics=["MAE", "RMSE", "Pinball", "Coverage"], groups=g,
                                     random_state=SEED, pinball_alpha=st["alpha"])
        row = {"pd_type": pd_type, "cohort": cohort, "quantile": q, "model": best,
               "n_features": len(st["feature_cols"]), "n_test": int(len(st["y_te_true"]))}
        for k, d in ci.items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = d["point"], d["lo"], d["hi"]
        test_rows.append(row)
    return cv_rows, test_rows


def uf_shap_importance(res, X_te):
    """Mean |SHAP| of the Q50 UF model on the test set."""
    st = res["q50"]
    cols = st["feature_cols"]
    A_te = st["imputer"].transform(X_te[cols].values[st["valid_test_mask"]])
    sv = shap.TreeExplainer(st["best_model"]).shap_values(A_te)
    return pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)


def run_uf():
    cv_all, test_all, inside_all, shap_rows = [], [], [], []
    for pd_type in ("CAPD", "APD"):
        nb.PD_TYPE = pd_type
        D = load_data(pd_type, return_df=True)
        df = D["df"]
        ycols = ["upper_UF", "lower_UF", "avg_UF"]
        sets = {
            "without": (D["X_train_raw"], D["X_test_raw"], D["groups_train"]),
            "with": (D["X_train_prior"], D["X_test_prior"], D["groups_train_prior"]),
        }
        models, data = {}, {}
        for cohort, (Xtr, Xte, gtr) in sets.items():
            t0 = time.time()
            ytr, yte = df.loc[Xtr.index, ycols], df.loc[Xte.index, ycols]
            gte = df.loc[Xte.index, "patient_id"]
            res = nb.run_uf_quantile_cv(X_train=Xtr, X_test=Xte, y_train=ytr, y_test_=yte,
                                        groups=gtr)
            models[COHORT_LABEL[cohort].capitalize()] = res
            data[COHORT_LABEL[cohort].capitalize()] = (Xte, yte, gte)
            c, t = uf_tables(res, pd_type, cohort, Xte, yte, gte)
            cv_all += c
            test_all += t
            bundle = {q: {"model": s["best_model"], "imputer": s["imputer"], "scaler": s["scaler"],
                          "model_name": s["best_name"], "feature_cols": s["feature_cols"],
                          "alpha": s["alpha"], "target_col": s["target_col"],
                          "use_scaled": s["q_models_config"][s["best_name"]]["use_scaled"],
                          "prev_per_tbw": True}
                      for q, s in res.items()}
            joblib.dump(bundle, OUT_MODEL / f"{pd_type}_uf_{cohort}_prior.pkl")
            imp = uf_shap_importance(res, Xte)
            for f, v in imp.items():
                shap_rows.append({"pd_type": pd_type, "cohort": cohort, "feature": f, "mean_abs_shap": v})
            log(f"[UF] {pd_type} {cohort}: {res['q50']['best_name']}  "
                f"Q50 MAE={[r['MAE'] for r in t if r['quantile'] == 'q50'][0]:.1f}  ({time.time() - t0:.0f}s)")
        out = nb.uf_interval_coverage(models, data, nb.quantile_configs, sessions="all")
        for k, r in out.items():
            inside_all.append({"pd_type": pd_type, "cohort": k, "n": r["n"], "n_patients": r["n_patients"],
                               "inside": r["inside"], "inside_lo": r["inside_ci"][0],
                               "inside_hi": r["inside_ci"][1], "n_cross": r["n_cross"]})
    pd.DataFrame(cv_all).to_csv(OUT_LOG / "uf_cv.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_all).to_csv(OUT_LOG / "uf_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inside_all).to_csv(OUT_LOG / "uf_interval.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(shap_rows).to_csv(OUT_LOG / "uf_shap_importance.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ktv", action="store_true")
    ap.add_argument("--skip-uf", action="store_true")
    add_data_argument(ap)
    a = ap.parse_args()
    use_records(a.data)
    log(f"\n===== article_final.py  {datetime.now():%Y-%m-%d %H:%M} =====")
    if not a.skip_ktv:
        run_ktv()
    if not a.skip_uf:
        run_uf()
    log("Done")


if __name__ == "__main__":
    main()
