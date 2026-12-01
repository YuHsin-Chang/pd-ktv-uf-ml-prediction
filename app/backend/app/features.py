"""Patient-derived features (BSA, TBW) and prescription reparameterisation."""
from __future__ import annotations

import numpy as np


def bsa_mosteller(height_cm: float, weight_kg: float) -> float:
    """Mosteller BSA (consistent with the BSA column of the training data). height in cm, weight in kg, output m^2."""
    return float(np.sqrt(height_cm * weight_kg / 3600.0))


def tbw_watson(sex: int, age: float, height_cm: float, weight_kg: float) -> float:
    """Watson TBW. sex: 1=male, 0=female. Output liters."""
    if sex == 1:
        return 2.447 - 0.09516 * age + 0.1074 * height_cm + 0.3362 * weight_kg
    return -2.097 + 0.1069 * height_cm + 0.2466 * weight_kg


# ── Prescription reparameterisation (identical to reparam_block in analysis/features.py) ──
CONCS = ("1.5", "2.5", "4.25", "7.5")
GLUCOSE_CONCS = ("1.5", "2.5", "4.25")   # 7.5% icodextrin works by a different mechanism and is excluded from the weighted concentration
ICO = "7.5"


def reparam_block(vpt: dict[str, np.ndarray], st: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """vpt: {conc: vol/TBW}; st: {conc: staytime(hr)} → 5 reparameterized columns.

    Edge cases: total volume 0 → icodextrin share 0; glucose volume 0 (icodextrin only) → weighted concentration 0.
    """
    total = sum(np.asarray(vpt[c], float) for c in CONCS)
    gl = sum(np.asarray(vpt[c], float) for c in GLUCOSE_CONCS)
    gl_w = sum(float(c) * np.asarray(vpt[c], float) for c in GLUCOSE_CONCS)
    ico = np.asarray(vpt[ICO], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ico_share = np.where(total > 0, ico / np.where(total > 0, total, 1.0), 0.0)
        wmean = np.where(gl > 0, gl_w / np.where(gl > 0, gl, 1.0), 0.0)
    return {
        "total_vol_per_TBW": total,
        "icodextrin_vol_share": ico_share,
        "glucose_conc_wmean": wmean,
        "total_staytime": sum(np.asarray(st[c], float) for c in CONCS),
        "icodextrin_staytime": np.asarray(st[ICO], float),
    }
