"""Explainability for a single prescription: what-if scenarios + grouped SHAP.

Both apply to the Kt/V model only (UF is a quantile model with wide intervals, so explanations
add little value; this is intentionally omitted).

1. What-if: modify the prescription slightly (total volume ±500 mL, switch concentration,
   add/remove icodextrin, dwell ±2 h) and re-predict with the same model. The model has
   monotone constraints on "total volume/TBW" and "glucose-weighted concentration", so the
   direction of these two kinds of adjustments is guaranteed. If an adjusted prescription falls
   outside the training-data range (p1–p99 for total volume/TBW, min–max for the others), it is
   flagged as "extrapolated".

2. Grouped SHAP: CatBoost's built-in ShapValues (exact TreeSHAP). The model target is log(Kt/V),
   and SHAP is additive in log space: log_pred = E + Σφ_i. To present it in Kt/V units:
     base = exp(E), pred = exp(E + S), S = Σφ_i
     group contribution c_g = φ_g × base × (e^S − 1) / S       (limit φ_g × base as S→0)
   Thus Σc_g equals pred − base exactly, and (e^S−1)/S is smooth and does not blow up when
   positive and negative contributions cancel.
   This describes how the model arrives at the number, not a causal relationship.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any

import numpy as np

from .config import CONCS, MAX_TIME_TOTAL, MAX_VOL_TOTAL, MODEL_DIR
from .features import reparam_block
from .models import _apply_transform, _infer_use_scaled, load_ktv_model
from .recommend import _build_feature_frame, _pick_versions

log = logging.getLogger(__name__)

# ── Feature groups (clinical terms) ─────────────────────────────────────────
GROUPS: list[tuple[str, str, str, list[str]]] = [
    ("patient", "病患特徵（性別、年齡、體型）", "Patient (sex, age, body size)",
     ["sex", "age", "weight", "height", "BSA", "TBW"]),
    ("pet", "腹膜特性（PET）", "Peritoneal transport (PET)", ["PET_encoded"]),
    ("volume", "透析液總量（÷TBW）", "Total volume (per TBW)", ["total_vol_per_TBW"]),
    ("glucose", "葡萄糖濃度", "Glucose concentration", ["glucose_conc_wmean"]),
    ("dwell", "總停留時間", "Total dwell time", ["total_staytime"]),
    ("ico", "Icodextrin（用量占比與停留）", "Icodextrin (share and dwell)",
     ["icodextrin_vol_share", "icodextrin_staytime"]),
    ("prev", "前次處方", "Prior prescription", []),   # all prev_* columns
]

# Columns used to flag extrapolation in what-if scenarios, with plain-language names
RANGE_LABELS = {
    "total_vol_per_TBW": ("總量/TBW", "volume/TBW"),
    "glucose_conc_wmean": ("葡萄糖濃度", "glucose conc."),
    "total_staytime": ("總停留", "total dwell"),
    "icodextrin_vol_share": ("icodextrin 占比", "icodextrin share"),
    "icodextrin_staytime": ("icodextrin 停留", "icodextrin dwell"),
}


@lru_cache(maxsize=4)
def _ranges(pd_type: str) -> dict[str, Any]:
    p = MODEL_DIR / f"feature_ranges_{pd_type}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _group_of(col: str) -> str:
    if col.startswith("prev_"):
        return "prev"
    for key, _zh, _en, cols in GROUPS:
        if col in cols:
            return key
    return "other"


# ── What-if scenarios ────────────────────────────────────────────────────────
def _scenarios(vols: np.ndarray, times: np.ndarray,
               fills: np.ndarray | None = None,
               nex: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Return [{key, zh, en, vols, times}]. Only adjustments meaningful for this prescription are generated.

    fills / nex: fill volume per bag and number of exchanges per concentration. When available,
    the icodextrin adjustment becomes a one-for-one bag swap (clinically, icodextrin replaces the
    overnight long-dwell glucose bag), so total dwell does not exceed the system cap; otherwise it
    falls back to simply adding / removing icodextrin.
    """
    out: list[dict[str, Any]] = []
    # Main glucose concentration (whichever of 1.5% / 2.5% has more volume); otherwise 4.25%
    g = int(np.argmax(vols[:2])) if vols[:2].max() > 0 else (2 if vols[2] > 0 else None)

    def add(key, zh, en, v, t):
        out.append({"key": key, "zh": zh, "en": en, "vols": v, "times": t})

    if g is not None:
        c = CONCS[g]
        v = vols.copy(); v[g] += 500
        add("vol_up", f"總量 +500 mL（{c}%）", f"Volume +500 mL ({c}%)", v, times.copy())
        if vols[g] > 500:
            v = vols.copy(); v[g] -= 500
            add("vol_down", f"總量 −500 mL（{c}%）", f"Volume −500 mL ({c}%)", v, times.copy())
    if vols[0] > 0:
        v, t = vols.copy(), times.copy()
        v[1] += v[0]; t[1] += t[0]; v[0] = 0; t[0] = 0
        add("conc_up", "1.5% 全部換成 2.5%", "Switch 1.5% to 2.5%", v, t)
    if vols[1] > 0:
        v, t = vols.copy(), times.copy()
        v[0] += v[1]; t[0] += t[1]; v[1] = 0; t[1] = 0
        add("conc_down", "2.5% 全部換成 1.5%", "Switch 2.5% to 1.5%", v, t)
    have_bags = fills is not None and nex is not None and nex.sum() > 0
    if vols[3] == 0:
        # Replace one bag of the glucose concentration with the most exchanges; glucose solution must not drop to zero
        cand = [j for j in (0, 1, 2) if have_bags and nex[j] >= 1 and vols[j] > 0]
        cand = [j for j in cand if nex[j] >= 2 or sum(vols[k] > 0 for k in (0, 1, 2)) >= 2]
        if cand:
            j = max(cand, key=lambda k: (nex[k], vols[k]))
            dwell_j = times[j] / nex[j]
            v, t = vols.copy(), times.copy()
            v[j] -= fills[j]; t[j] -= dwell_j
            # Icodextrin dwell is at least 8 h (system rule); within the daily total-dwell cap, reuse the replaced bag's dwell where possible
            room = MAX_TIME_TOTAL - t.sum()
            ico_dwell = max(8.0, min(dwell_j, room))
            # Day already full: make up the shortfall by shortening the remaining glucose bags (at least 3 h per bag, system rule)
            deficit = ico_dwell - room
            shortened = max(0.0, deficit)
            if deficit > 1e-9:
                for k in sorted((0, 1, 2), key=lambda k: -t[k]):
                    bags = nex[k] - (1 if k == j else 0)
                    if bags <= 0 or t[k] <= 0:
                        continue
                    can = t[k] - 3.0 * bags
                    take = min(can, deficit)
                    if take > 0:
                        t[k] -= take; deficit -= take
                    if deficit <= 1e-9:
                        break
            v[3] = 2000; t[3] = ico_dwell
            c = CONCS[j]
            extra_zh = f"，其餘袋停留共縮短 {shortened:g} h" if shortened > 1e-9 else ""
            extra_en = f"; other dwells −{shortened:g} h in total" if shortened > 1e-9 else ""
            bag = f"{fills[j]:,.0f} mL · {dwell_j:g} h"
            add("ico_add", f"一袋 {c}%（{bag}）換成 icodextrin（2,000 mL · {ico_dwell:g} h{extra_zh}）",
                f"Replace one {c}% bag ({bag}) with icodextrin (2,000 mL · {ico_dwell:g} h{extra_en})", v, t)
        elif not have_bags:
            v, t = vols.copy(), times.copy()
            v[3] = 2000; t[3] = 8.0
            add("ico_add", "加一袋 icodextrin（2,000 mL · 8 h）", "Add icodextrin (2,000 mL · 8 h)", v, t)
    else:
        v, t = vols.copy(), times.copy()
        ico_dwell = t[3]
        v[3] = 0; t[3] = 0
        if have_bags and g is not None:
            # Replace icodextrin with one bag of the main glucose solution, keeping the dwell time
            fill_g = fills[g] if fills[g] > 0 else 2000
            v[g] += fill_g; t[g] += ico_dwell
            c = CONCS[g]
            add("ico_remove", f"icodextrin 換成一袋 {c}%（{fill_g:,.0f} mL · {ico_dwell:g} h）",
                f"Replace icodextrin with one {c}% bag ({fill_g:,.0f} mL · {ico_dwell:g} h)", v, t)
        else:
            add("ico_remove", "拿掉 icodextrin", "Remove icodextrin", v, t)
    if g is not None:
        c = CONCS[g]
        t = times.copy(); t[g] += 2
        add("dwell_up", f"停留 +2 h（{c}%）", f"Dwell +2 h ({c}%)", vols.copy(), t)
        if times[g] > 4:
            t = times.copy(); t[g] -= 2
            add("dwell_down", f"停留 −2 h（{c}%）", f"Dwell −2 h ({c}%)", vols.copy(), t)
    return out


def _flags(pd_type: str, vols: np.ndarray, times: np.ndarray, tbw: float) -> dict[str, Any]:
    """Extrapolation (outside the training-data p1–p99) and violations of the system prescription rules."""
    rng = _ranges(pd_type)
    vpt = {c: np.array([vols[i] / tbw]) for i, c in enumerate(CONCS)}
    st = {c: np.array([times[i]]) for i, c in enumerate(CONCS)}
    rb = reparam_block(vpt, st)
    extrap_zh, extrap_en = [], []
    for k, (zh, en) in RANGE_LABELS.items():
        r = rng.get(k)
        if not r:
            continue
        val = float(np.asarray(rb[k])[0])
        # Total volume/TBW is continuous with outliers (max 375 vs p99 343) → use p1–p99;
        # the others are step-like (concentration, share, dwell), where p1–p99 would flag common prescriptions as extrapolated → use min–max
        lo, hi = (r["p1"], r["p99"]) if k == "total_vol_per_TBW" else (r["min"], r["max"])
        if val < lo - 1e-9 or val > hi + 1e-9:
            extrap_zh.append(zh); extrap_en.append(en)
    total_v, total_t = float(vols.sum()), float(times.sum())
    return {
        "extrapolated": bool(extrap_zh),
        "extrapolated_zh": extrap_zh,
        "extrapolated_en": extrap_en,
        # Only checks whether daily total dwell exceeds the system cap (MAX_TIME_TOTAL, 22 hours); high total volume is flagged via "extrapolated"
        "breaks_rules": total_t > MAX_TIME_TOTAL,
        "total_vol_ml": total_v,
        "total_time_hr": total_t,
    }


# ── SHAP ─────────────────────────────────────────────────────────────────────
def _grouped_shap(bundle: dict[str, Any], X) -> dict[str, Any] | None:
    model = bundle["model"]
    if type(model).__name__ != "CatBoostRegressor":
        return None   # only CatBoost models provide an exact TreeSHAP decomposition
    from catboost import Pool

    part = {
        "feature_cols": bundle["feature_cols"],
        "imputer": bundle["imputer"],
        "scaler": bundle.get("scaler"),
        "use_scaled": _infer_use_scaled(model, bundle, "use_scaled"),
    }
    Xa = _apply_transform(part, X)
    sv = model.get_feature_importance(data=Pool(Xa), type="ShapValues")[0]
    phi, ev = sv[:-1], float(sv[-1])
    cols = list(bundle["feature_cols"])

    S = float(phi.sum())
    base = float(np.exp(ev))
    pred = float(np.exp(ev + S))
    scale = base * (np.expm1(S) / S if abs(S) > 1e-9 else 1.0)

    by_group: dict[str, float] = {}
    for c, p in zip(cols, phi):
        g = _group_of(c)
        by_group[g] = by_group.get(g, 0.0) + float(p)

    groups = []
    for key, zh, en, _ in GROUPS:
        if key not in by_group:
            continue
        groups.append({"key": key, "zh": zh, "en": en,
                       "contrib": round(by_group[key] * scale, 4)})
    if "other" in by_group:
        groups.append({"key": "other", "zh": "其他", "en": "Other",
                       "contrib": round(by_group["other"] * scale, 4)})
    return {
        "base": round(base, 4),
        "pred": round(pred, 4),
        "groups": groups,
        # For debugging / auditing: raw values in the model's log space
        "log_expected_value": round(ev, 6),
        "log_sum": round(S, 6),
    }


# ── Entry point ──────────────────────────────────────────────────────────────
def explain(req) -> dict[str, Any]:
    ktv_v, _ = _pick_versions(req)
    bundle = load_ktv_model(req.pd_type, ktv_v)

    vols = np.array([float(req.vols.get(c, 0) or 0) for c in CONCS])
    times = np.array([float(req.times.get(c, 0) or 0) for c in CONCS])

    fills = np.array([float(req.fills.get(c, 0) or 0) for c in CONCS]) if req.fills else None
    nex = np.array([int(req.exchanges.get(c, 0) or 0) for c in CONCS]) if req.exchanges else None
    scen = _scenarios(vols, times, fills, nex)
    V = np.vstack([vols] + [s["vols"] for s in scen])
    T = np.vstack([times] + [s["times"] for s in scen])
    X = _build_feature_frame(req, V, T)
    tbw = float(X["TBW"].iloc[0])

    from .models import predict_ktv
    ktv = predict_ktv(bundle, X)
    cur = float(ktv[0])

    # Whether the prescription itself is already outside the training-data range. Scenarios only flag
    # variables that newly go out of range; otherwise, when the prescription itself is extrapolated,
    # every scenario row would be flagged too and appear to be caused by the adjustment.
    base_f = _flags(req.pd_type, vols, times, tbw)
    base_zh, base_en = set(base_f["extrapolated_zh"]), set(base_f["extrapolated_en"])

    whatif = []
    for s, k in zip(scen, ktv[1:]):
        f = _flags(req.pd_type, s["vols"], s["times"], tbw)
        new_zh = [x for x in f["extrapolated_zh"] if x not in base_zh]
        new_en = [x for x in f["extrapolated_en"] if x not in base_en]
        f.update(extrapolated=bool(new_zh), extrapolated_zh=new_zh, extrapolated_en=new_en)
        whatif.append({
            "key": s["key"], "zh": s["zh"], "en": s["en"],
            "ktv": round(float(k), 3),
            "delta": round(float(k) - cur, 3),
            **f,
        })

    shap = _grouped_shap(bundle, X.iloc[[0]])
    return {
        "ktv_model_version": ktv_v,
        "ktv": round(cur, 3),
        "base_extrapolated": base_f["extrapolated"],
        "base_extrapolated_zh": base_f["extrapolated_zh"],
        "base_extrapolated_en": base_f["extrapolated_en"],
        "whatif": whatif,
        "shap": shap,
    }
