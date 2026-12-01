"""
Input data and patient-level train/test split.

The analysis expects one table, data/records.csv, with one row per Kt/V measurement
(the patient data are not public). Columns:

  patient_id                      patient identifier (records of a patient are kept together)
  modality                        "CAPD" or "APD"
  sex, age, height, weight        sex: 1 = male, 0 = female; age in years, height in cm, weight in kg
  BSA, TBW                        body surface area (m2, Mosteller) and total body water (L, Watson)
  PET_encoded                     peritoneal transport category, 0 = low ... 3 = high (missing allowed)
  ktv                             measured weekly peritoneal Kt/V (outcome)
  avg_UF, lower_UF, upper_UF      daily UF in mL: single recorded value (avg_UF) or recorded
                                  range (lower_UF / upper_UF, avg_UF = midpoint)
  <m>_<c>_vol, <m>_<c>_staytime   current prescription: daily volume (mL) and total daily dwell (h)
                                  of each solution, m = capd / apd, c = 1.5 / 2.5 / 4.25 (glucose %)
                                  or 7.5 (icodextrin); 0 or missing = not used
  prev_<m>_<c>_vol, prev_<m>_<c>_staytime
                                  the same for the previous prescription (0 or missing = none)

Only for the AREP PD Calculator comparison (arep_comparison.py), the exchange schedule:
  capd_bag<i>_fill_ml, capd_bag<i>_dwell_h   i = 1..10, each CAPD exchange
  apd_fill_ml, apd_cycles, apd_dwell_h, apd_dwell_min, apd_total_therapy_h, apd_last_fill_ml
  dry_night, dry_day              1 if the abdomen is left empty at night / during the day

  * load_records      reads the table (use_records / --data select another file, e.g. the
                      synthetic data/sample_records.csv written by make_sample_data.py)
  * load_and_prepare  builds the predictors of one modality and splits patients into
                      train / test (GroupShuffleSplit, test 30 %, seed 142)
  * metrics           MAE / RMSE / R2
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

RANDOM_SEED = 142
ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "data" / "records.csv"


def load_records(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or RECORDS, encoding="utf-8-sig")


def add_data_argument(ap) -> None:
    """Adds --data to a script's argument parser (default: data/records.csv)."""
    ap.add_argument("--data", type=Path, default=None,
                    help="records table to use (default data/records.csv), e.g. data/sample_records.csv")


def use_records(path: Path | None) -> None:
    """Use another records table, e.g. the synthetic sample from make_sample_data.py."""
    global RECORDS
    if path is not None:
        RECORDS = Path(path)


def load_and_prepare(pd_type: str, prev_per_tbw: bool = True, return_df: bool = False):
    """Build the predictors of one modality (CAPD / APD) and split patients into train / test.

    prev_per_tbw=True: previous prescription volumes are divided by the current TBW
    (prev_*_vol -> prev_*_vol_per_TBW), as for the current prescription.

    Returned keys: X_train_raw / X_test_raw / y_train_log / y_test / groups_train (all
    records), X_train_prior / X_test_prior / y_train_prior_log / y_test_prior /
    groups_train_prior (records with a previous prescription, i.e. the with-prior cohort),
    and patient_id (indexed like X). return_df=True also returns the full table as df."""
    df = load_records()

    # missing dwell time = solution not used -> 0
    staytime_cols = [c for c in df.columns if "staytime" in c]
    df[staytime_cols] = df[staytime_cols].fillna(0)

    background_col = ["patient_id", "sex", "age", "PET_encoded", "weight", "height", "BSA", "TBW"]
    uf_col = ["upper_UF", "lower_UF", "avg_UF"]
    pref = pd_type.lower()
    cols = [c for c in df.columns if c.startswith(f"{pref}_") and c.endswith(("_vol", "_staytime"))
            and "_bag" not in c] + background_col + ["ktv"] + uf_col
    sub = df[df["modality"] == pd_type][cols].copy()

    prev_cols = [c for c in df.columns if c.startswith(f"prev_{pref}_")]
    df[prev_cols] = df[prev_cols].fillna(0)

    # volume / TBW normalisation
    vol_cols = [c for c in sub.columns if c.startswith(pref) and c.endswith("_vol")]
    tbw = sub["TBW"]
    for col in vol_cols:
        sub[f"{col}_per_TBW"] = sub[col].fillna(0) / tbw
    sub.drop(columns=vol_cols, inplace=True)

    X = sub.drop(columns=["ktv"] + uf_col)
    y_ktv = sub[["ktv"]]

    # drop records without a Kt/V measurement
    ok = y_ktv["ktv"].notna()
    X, y_ktv = X[ok], y_ktv[ok]

    # patient-level split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_SEED)
    groups = X["patient_id"]
    tr_idx, te_idx = next(gss.split(X, y_ktv, groups=groups))

    X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
    y_train, y_test = y_ktv.iloc[tr_idx].copy(), y_ktv.iloc[te_idx].copy()
    y_train_log = np.log(y_train)
    groups_train = X_train["patient_id"]

    X_train_raw = X_train.drop(columns=["patient_id"])
    X_test_raw = X_test.drop(columns=["patient_id"])

    # previous-prescription features for the with-prior cohort
    prev_df = df.loc[sub.index, prev_cols].copy()
    prev_vol_cols = [c for c in prev_cols if c.endswith("_vol")]
    # has_prev: any previous-prescription volume > 0 (raw volume, before dividing by TBW)
    has_prev = (prev_df[prev_vol_cols] > 0).any(axis=1).astype(int).rename("has_prev")
    if prev_per_tbw:
        # as for the current prescription: volume / current TBW; dwell times unchanged; column order kept
        tbw_now = sub["TBW"]
        for c in prev_vol_cols:
            prev_df[c] = prev_df[c] / tbw_now
        prev_df = prev_df.rename(columns={c: f"{c}_per_TBW" for c in prev_vol_cols})
        prev_cols = list(prev_df.columns)
    prev_with_flag = prev_df.join(has_prev)

    X_tr_wp = X_train_raw.join(prev_with_flag)
    X_te_wp = X_test_raw.join(prev_with_flag)
    m_tr_wp = X_tr_wp["has_prev"] == 1
    m_te_wp = X_te_wp["has_prev"] == 1
    X_tr_wp = X_tr_wp[m_tr_wp].drop(columns=["has_prev"])
    X_te_wp = X_te_wp[m_te_wp].drop(columns=["has_prev"])
    y_tr_wp = y_train_log[m_tr_wp]
    y_te_wp = y_test[m_te_wp]
    groups_wp = groups_train[m_tr_wp]

    return dict(
        X_train_raw=X_train_raw, X_test_raw=X_test_raw,
        y_train_log=y_train_log, y_test=y_test, groups_train=groups_train,
        # with-prior cohort: all records with a previous prescription
        X_train_prior=X_tr_wp, X_test_prior=X_te_wp,
        y_train_prior_log=y_tr_wp, y_test_prior=y_te_wp,
        groups_train_prior=groups_wp,
        prev_cols=prev_cols,
        patient_id=X["patient_id"],
        **({"df": df} if return_df else {}),
    )


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }
