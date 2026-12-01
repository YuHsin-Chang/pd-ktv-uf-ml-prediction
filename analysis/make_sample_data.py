"""Writes data/sample_records.csv: a small SYNTHETIC data set in the format described in data.py.

The values are generated from fixed, plausible ranges and simple made-up formulas. No patient
data were used to create them, and they do not resemble the study data in any particular
respect. They exist only so that the analysis scripts can be run end to end; results obtained
with them are meaningless.

    python analysis/make_sample_data.py
    python analysis/article_final.py      --data data/sample_records.csv
    python analysis/calibration_slope.py  --data data/sample_records.csv
    python analysis/arep_comparison.py    --data data/sample_records.csv
    python analysis/export_model_metrics.py --data data/sample_records.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import ROOT

SEED = 2024
N_PATIENTS = {"CAPD": 70, "APD": 40}
VISITS = 3                                  # records per patient
CONCS = ("1.5", "2.5", "4.25", "7.5")
PET_FACTOR = {0: 0.85, 1: 0.95, 2: 1.05, 3: 1.15}
OUT = ROOT / "data" / "sample_records.csv"


def body(rng):
    male = int(rng.random() < 0.55)
    age = float(rng.integers(30, 86))
    height = float(np.round(rng.normal(168 if male else 156, 6)))
    weight = float(np.round(rng.normal(68 if male else 57, 10), 1))
    weight = min(max(weight, 38.0), 110.0)
    bsa = np.sqrt(height * weight / 3600)
    tbw = (2.447 - 0.09516 * age + 0.1074 * height + 0.3362 * weight) if male \
        else (-2.097 + 0.1069 * height + 0.2466 * weight)
    pet = int(rng.integers(0, 4)) if rng.random() > 0.05 else np.nan
    return dict(sex=male, age=age, height=height, weight=weight, BSA=round(bsa, 3), TBW=round(tbw, 2),
                PET_encoded=pet)


def capd_prescription(rng):
    """3-5 exchanges of 1.5/2.5 % glucose, sometimes one 4.25 % bag and one long 7.5 % bag."""
    n_bags = int(rng.integers(3, 6))
    fill = float(rng.choice([1500, 2000, 2500]))
    bags = []
    for _ in range(n_bags):
        conc = rng.choice(["1.5", "2.5", "4.25"], p=[0.45, 0.45, 0.10])
        bags.append((conc, fill, float(rng.choice([3.5, 4.0, 4.5, 5.0]))))
    if rng.random() < 0.4:                                  # icodextrin as the long (night) dwell
        bags[-1] = ("7.5", 2000.0, float(rng.choice([8.0, 9.0, 10.0])))
    else:
        c, f, _ = bags[-1]
        bags[-1] = (c, f, float(rng.choice([8.0, 9.0, 10.0])))
    return bags


def apd_prescription(rng):
    cycles = int(rng.integers(4, 7))
    fill = float(rng.choice([1500, 2000]))
    dwell_h, dwell_min = int(rng.integers(1, 3)), int(rng.choice([0, 15, 30]))
    therapy_h = float(cycles * (dwell_h + dwell_min / 60) + 1.0)
    conc = rng.choice(["1.5", "2.5"])
    last = float(rng.choice([0, 1500, 2000], p=[0.2, 0.4, 0.4]))
    last_conc = rng.choice(["2.5", "7.5"])
    return dict(cycles=cycles, fill=fill, dwell_h=dwell_h, dwell_min=dwell_min, therapy_h=therapy_h,
                conc=conc, last=last, last_conc=last_conc)


def prescription_columns(modality, rx):
    p = modality.lower()
    vol = {c: 0.0 for c in CONCS}
    stay = {c: 0.0 for c in CONCS}
    sched = {}
    if modality == "CAPD":
        for i, (c, f, t) in enumerate(rx, 1):
            vol[c] += f
            stay[c] += t
            sched[f"capd_bag{i}_fill_ml"], sched[f"capd_bag{i}_dwell_h"] = f, t
        sched["dry_night"], sched["dry_day"] = 0, 0
    else:
        d = rx["dwell_h"] + rx["dwell_min"] / 60
        vol[rx["conc"]] += rx["cycles"] * rx["fill"]
        stay[rx["conc"]] += rx["cycles"] * d
        if rx["last"] > 0:
            vol[rx["last_conc"]] += rx["last"]
            stay[rx["last_conc"]] += 24 - rx["therapy_h"]
        sched.update(apd_fill_ml=rx["fill"], apd_cycles=rx["cycles"], apd_dwell_h=rx["dwell_h"],
                     apd_dwell_min=rx["dwell_min"], apd_total_therapy_h=rx["therapy_h"],
                     apd_last_fill_ml=rx["last"], dry_night=0, dry_day=int(rx["last"] == 0))
    cur = {}
    for c in CONCS:
        cur[f"{p}_{c}_vol"] = vol[c] if vol[c] > 0 else np.nan
        cur[f"{p}_{c}_staytime"] = stay[c] if stay[c] > 0 else np.nan
    return cur, vol, stay, sched


def outcomes(rng, b, vol, stay):
    total = sum(vol.values())
    pet = 1 if np.isnan(b["PET_encoded"]) else int(b["PET_encoded"])
    glucose = sum(float(c) * vol[c] for c in ("1.5", "2.5", "4.25")) / max(1.0, sum(vol[c] for c in ("1.5", "2.5", "4.25")))
    ktv = 0.0072 * total / b["TBW"] * PET_FACTOR[pet] * (0.95 + 0.04 * glucose) * np.exp(rng.normal(0, 0.15))
    uf = 250 + 0.06 * total * (glucose - 1.0) + 400 * (vol["7.5"] > 0) - 120 * (pet - 1.5) + rng.normal(0, 250)
    if rng.random() < 0.5:                                   # UF recorded as a range
        lo, hi = uf - rng.uniform(100, 300), uf + rng.uniform(100, 300)
        return round(ktv, 2), round((lo + hi) / 2), round(lo), round(hi)
    return round(ktv, 2), round(uf), np.nan, np.nan


def main():
    rng = np.random.default_rng(SEED)
    rows, pid = [], 0
    for modality, n in N_PATIENTS.items():
        p = modality.lower()
        for _ in range(n):
            pid += 1
            b = body(rng)
            prev = None
            for _ in range(VISITS):
                rx = capd_prescription(rng) if modality == "CAPD" else apd_prescription(rng)
                cur, vol, stay, sched = prescription_columns(modality, rx)
                ktv, uf, lo, hi = outcomes(rng, b, vol, stay)
                row = {"patient_id": pid, "modality": modality, **b, "ktv": ktv,
                       "avg_UF": uf, "lower_UF": lo, "upper_UF": hi, **cur}
                for c in CONCS:
                    row[f"prev_{p}_{c}_vol"] = prev[0][c] if prev else 0.0
                    row[f"prev_{p}_{c}_staytime"] = prev[1][c] if prev else 0.0
                row.update(sched)
                rows.append(row)
                prev = (vol, stay)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(df)} synthetic records ({df.patient_id.nunique()} patients) -> {OUT}")


if __name__ == "__main__":
    main()
