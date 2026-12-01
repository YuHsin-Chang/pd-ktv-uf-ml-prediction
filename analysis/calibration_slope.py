"""Calibration slope of the final Kt/V models on the held-out test set.

The calibration slope is the slope of observed Kt/V regressed on predicted Kt/V (ideal value 1).
The 95% CI comes from 2,000 patient-level bootstrap resamples.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from data import ROOT, add_data_argument, load_and_prepare, use_records
from export_model_metrics import predict_ktv
from features import to_spec

SPEC, RUN = "reparam_prev", "article_final"
N_BOOT, SEED = 2000, 142


def calibration_ci(y, p, g):
    rng = np.random.RandomState(SEED)
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        ii = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        out[b] = stats.linregress(p[ii], y[ii]).slope
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    add_data_argument(ap)
    use_records(ap.parse_args().data)
    rows = []
    for pd_type in ("CAPD", "APD"):
        D = load_and_prepare(pd_type, prev_per_tbw=True)
        for cohort, xk, yk in (("without", "X_test_raw", "y_test"), ("with", "X_test_prior", "y_test_prior")):
            b = joblib.load(ROOT / "model" / RUN / f"{pd_type}_ktv_{cohort}_prior.pkl")
            y = np.asarray(D[yk]).ravel()
            p = predict_ktv(b, to_spec(D[xk], pd_type, SPEC))
            g = D["patient_id"].loc[D[xk].index].to_numpy()
            fit = stats.linregress(p, y)
            lo, hi = calibration_ci(y, p, g)
            rows.append({"pd_type": pd_type, "cohort": cohort, "model": b["model_name"], "n": len(y),
                         "calib_slope": fit.slope, "calib_lo": lo, "calib_hi": hi,
                         "calib_intercept": fit.intercept})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "log" / RUN / "calibration_slope.csv", index=False, encoding="utf-8-sig")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
