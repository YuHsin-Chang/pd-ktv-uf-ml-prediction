"""Weekly peritoneal Kt/V of the held-out test set predicted by the AREP PD Calculator formulas
(arep_formula.py) compared with the machine learning model developed without prior PD prescription.

* Each exchange of the prescription is computed separately.
  CAPD: the exchange with the longest dwell is the night-time (supine) exchange and the others are daytime
  (ambulatory); with a dry night or a single exchange, all exchanges are daytime.
  APD: the cycler cycles are night-time (supine); the last fill is the daytime exchange, with
  dwell = 24 - total therapy time (none with a dry day).
* Transport status = the PET category used by the models; residual renal function = 0.
* The calculator is given the observed average daily UF (information not available when prescribing).
* Excluded: no PET category, no observed UF, incomplete exchange schedule, or values outside the
  calculator's accepted inputs (age 22-120 years, height 141-196 cm, weight 38-160 kg).
* Repeated records of a patient: patient-level bootstrap (2,000 resamples) for 95% CIs.
"""
from __future__ import annotations

import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from arep_formula import arep_ktv, in_limits
from data import ROOT, add_data_argument, load_and_prepare, load_records, use_records
from export_model_metrics import predict_ktv
from features import to_spec

sys.stdout.reconfigure(encoding="utf-8")
SPEC, SEED, N_BOOT = "reparam_prev", 142, 2000
OUT = ROOT / "log" / "arep_comparison"
OUT.mkdir(parents=True, exist_ok=True)
PET = {0: "Low", 1: "Low Average", 2: "High Average", 3: "High"}   # PET_encoded: L / LA / HA / H


def num(x):
    return pd.to_numeric(x, errors="coerce")


# ════════════════════════════════════════════════════════════════════════
# Prescription -> list of exchanges
# ════════════════════════════════════════════════════════════════════════
def capd_exchanges(r):
    ex = []
    for i in range(1, 11):
        v, t = num(r.get(f"capd_bag{i}_fill_ml")), num(r.get(f"capd_bag{i}_dwell_h"))
        if pd.notna(v) and v > 0:
            if pd.isna(t) or t <= 0:
                return None
            ex.append((float(v) / 1000, float(t)))
    if not ex:
        return None
    dry_night = r["dry_night"] == 1
    if dry_night or len(ex) == 1:
        night, day = [], ex
    else:
        j = int(np.argmax([t for _, t in ex]))
        night, day = [ex[j]], ex[:j] + ex[j + 1:]
    return [(v, t, 1, False) for v, t in day] + [(v, t, 1, True) for v, t in night]


def apd_exchanges(r):
    fill, cyc = num(r["apd_fill_ml"]), num(r["apd_cycles"])
    h, m = num(r["apd_dwell_h"]), num(r["apd_dwell_min"])
    total_t, last = num(r["apd_total_therapy_h"]), num(r["apd_last_fill_ml"])
    if pd.isna(fill) or pd.isna(cyc) or pd.isna(h) or fill <= 0 or cyc <= 0:
        return None
    dwell = h + (m if pd.notna(m) else 0) / 60
    if dwell <= 0:
        return None
    out = [(fill / 1000, dwell, int(cyc), True)]
    dry_day = r["dry_day"] == 1
    if not dry_day and pd.notna(last) and last > 0:
        if pd.isna(total_t) or not 0 < 24 - total_t <= 24:     # daytime dwell cannot be derived
            return None
        out.append((last / 1000, 24 - total_t, 1, False))
    return out


# ════════════════════════════════════════════════════════════════════════
# Statistics
# ════════════════════════════════════════════════════════════════════════
def cluster_ci(vals, groups, rng):
    codes, uniq = pd.factorize(groups)
    idx = [np.flatnonzero(codes == g) for g in range(len(uniq))]
    bs = [np.mean(vals[np.concatenate([idx[g] for g in rng.randint(0, len(uniq), len(uniq))])])
          for _ in range(N_BOOT)]
    return np.percentile(bs, [2.5, 97.5])


def metrics(y, p, g, rng):
    e = p - y
    lo, hi = cluster_ci(np.abs(e), g, rng)
    blo, bhi = cluster_ci(e, g, rng)
    return {"n": len(y), "patients": len(set(g)), "MAE": np.abs(e).mean(), "MAE_lo": lo, "MAE_hi": hi,
            "bias": e.mean(), "bias_lo": blo, "bias_hi": bhi,
            "LoA_low": e.mean() - 1.96 * e.std(ddof=1), "LoA_high": e.mean() + 1.96 * e.std(ddof=1),
            "RMSE": np.sqrt(np.mean(e ** 2)), "r": stats.pearsonr(y, p)[0],
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "within_0.2": np.mean(np.abs(e) <= 0.2)}


def main():
    ap = argparse.ArgumentParser()
    add_data_argument(ap)
    use_records(ap.parse_args().data)
    raw = load_records()
    recs, flow = [], []
    for pd_type in ("CAPD", "APD"):
        D = load_and_prepare(pd_type, prev_per_tbw=True)
        Xte, y = D["X_test_raw"], np.asarray(D["y_test"]).ravel()
        kb = joblib.load(ROOT / "model" / "article_final" / f"{pd_type}_ktv_without_prior.pkl")
        ml = predict_ktv(kb, to_spec(Xte, pd_type, SPEC))
        r_ = raw.loc[Xte.index]
        obs_uf = num(r_["avg_UF"]).to_numpy()
        conv = capd_exchanges if pd_type == "CAPD" else apd_exchanges
        n0 = len(Xte)
        f = {"modality": pd_type, "test_set": n0}
        df = pd.DataFrame({"y": y, "ml": ml, "uf_obs_L": obs_uf / 1000,
                           "pet": Xte["PET_encoded"].to_numpy(), "patient": r_["patient_id"].to_numpy(),
                           "age": r_["age"].to_numpy(), "height": r_["height"].to_numpy(),
                           "weight": r_["weight"].to_numpy(), "male": (r_["sex"] == 1).to_numpy()},
                          index=Xte.index)
        df = df[df.pet.notna()]; f["no_PET"] = n0 - len(df)
        n1 = len(df); df = df[df.uf_obs_L.notna()]; f["no_observed_UF"] = n1 - len(df)
        ex = {i: conv(raw.loc[i]) for i in df.index}
        n2 = len(df); df = df[[ex[i] is not None for i in df.index]]; f["incomplete_prescription"] = n2 - len(df)
        n3 = len(df)
        df = df[[in_limits(r.age, r.height, r.weight, 0) for r in df.itertuples()]]
        f["outside_AREP_limits"] = n3 - len(df)
        f["analysed"] = len(df); f["patients"] = df.patient.nunique()
        flow.append(f)
        for i, r in df.iterrows():
            tr = PET[int(r.pet)]
            uo = float(np.clip(r.uf_obs_L, 0, 5))
            recs.append({"modality": pd_type, "patient": r.patient, "transport": tr, "obs": r.y, "ml": r.ml,
                         "arep": arep_ktv(r.male, r.height, r.weight, tr, ex[i], uo)})
    flow = pd.DataFrame(flow)
    d = pd.DataFrame(recs)
    print(flow.to_string(index=False))

    rows, paired = [], []
    for mod in ("CAPD", "APD"):
        g = d[d.modality == mod]
        y, grp = g.obs.to_numpy(), g.patient.to_numpy()
        for name, col in (("ML", "ml"), ("AREP", "arep")):
            rows.append({"modality": mod, "method": name, **metrics(y, g[col].to_numpy(), grp,
                                                                     np.random.RandomState(SEED))})
        diff = np.abs(g.ml - y).to_numpy() - np.abs(g.arep - y).to_numpy()
        lo, hi = cluster_ci(diff, grp, np.random.RandomState(SEED))
        paired.append({"modality": mod, "comparison": "ML − AREP", "n": len(diff), "patients": len(set(grp)),
                       "dMAE": diff.mean(), "CI_low": lo, "CI_high": hi,
                       "ML_better": int((diff < 0).sum()), "AREP_better": int((diff > 0).sum())})
    summ, pair = pd.DataFrame(rows), pd.DataFrame(paired)
    d["eA"], d["eM"] = d.arep - d.obs, d.ml - d.obs
    sub = d.groupby(["modality", "transport"]).agg(
        n=("obs", "size"), patients=("patient", "nunique"), obs=("obs", "mean"), ML=("ml", "mean"),
        AREP=("arep", "mean"), bias_ML=("eM", "mean"), bias_AREP=("eA", "mean"),
        MAE_ML=("eM", lambda e: e.abs().mean()), MAE_AREP=("eA", lambda e: e.abs().mean())).reset_index()

    flow.to_csv(OUT / "flow.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pair.to_csv(OUT / "paired.csv", index=False, encoding="utf-8-sig")
    sub.to_csv(OUT / "subgroups_transport.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False)); print()
    print(pair.round(3).to_string(index=False)); print()
    print(sub.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
