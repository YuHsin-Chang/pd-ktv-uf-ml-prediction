"""Monte Carlo sampling + ranking for PD prescriptions."""
from __future__ import annotations

import json
import logging
import time
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    MODEL_DIR,
    COMBO_OPTIONS,
    COMBO_WEIGHTS,
    CONC_VOL_MAX,
    CONCS,
    EXCHANGE_WEIGHTS_425,
    EXCHANGE_WEIGHTS_LOW,
    EXCHANGES_PER_CONC_MAX,
    FEASIBLE_GRID_STEP,
    FEASIBLE_SPARSE_N,
    FILL_OPTIONS_75,
    FILL_OPTIONS_425,
    FILL_OPTIONS_LOW,
    FILL_WEIGHTS_75,
    FILL_WEIGHTS_425,
    FILL_WEIGHTS_LOW,
    HIGH_CONC_STRICT_TIME,
    ICO_MUST_BE_LONGEST_DWELL,
    KTV_TOLERANCE,
    LONG_DWELL_MIN_HR,
    MAX_DWELL_PER_EXCHANGE,
    MAX_PER_COMBO,
    MAX_TIME_TOTAL,
    MAX_TOTAL_EXCHANGES,
    MAX_VOL_TOTAL,
    MIN_DWELL_PER_EXCHANGE,
    MIN_TIME_TOTAL,
    LOW_TARGET_KTV,
    MIN_TIME_TOTAL_LOW_TARGET,
    OVERSHOOT_BIN,
    TYPICAL_TIME_TOTAL,
    TYPICAL_TIME_TOTAL_LOW_TARGET,
    MIN_TOTAL_EXCHANGES,
    MIN_VOL_GAP_ML,
    MIN_VOL_TOTAL,
    P_SAME_FILL_AS_LOW,
    TARGET_KTV_HARD_MAX,
    TARGET_KTV_HARD_MIN,
    TIME_MAX,
    TIME_MIN,
    TIME_STEP,
)
from .features import bsa_mosteller, reparam_block, tbw_watson


# ── Total volume / TBW must fall within the training-data range ─────────────
# The daily cap of 12,500 mL may be too much for small patients: when "total volume ÷ TBW" exceeds
# the 99th percentile of the training data, the model has not seen it and predictions are unreliable.
# The range is read from model/feature_ranges_{pd}.json (the same source as the "extrapolation"
# flag in the explanation panel).
@lru_cache(maxsize=4)
def _vpt_bounds(pd_type: str) -> tuple[float, float] | None:
    p = MODEL_DIR / f"feature_ranges_{pd_type}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8")).get("total_vol_per_TBW")
    return (float(r["p1"]), float(r["p99"])) if r else None


def _patient_tbw(req) -> float:
    p = req.patient
    return p.tbw if p.tbw is not None else tbw_watson(p.sex, p.age, p.height, p.weight)


def _vpt_mask(req, vols: np.ndarray) -> np.ndarray:
    """True = this prescription's total volume / TBW lies within the training-data p1–p99."""
    b = _vpt_bounds(req.pd_type)
    if b is None:
        return np.ones(vols.shape[0], dtype=bool)
    vpt = vols.sum(axis=1) / _patient_tbw(req)
    return (vpt >= b[0] - 1e-9) & (vpt <= b[1] + 1e-9)


def _max_vol_for_patient(req) -> int:
    """Effective daily total-volume cap for this patient (min of system cap and p99×TBW, floored to 100 mL)."""
    b = _vpt_bounds(req.pd_type)
    cap = MAX_VOL_TOTAL if b is None else min(MAX_VOL_TOTAL, b[1] * _patient_tbw(req))
    return int(cap // 100 * 100)
from .models import (
    ktv_version,
    load_ktv_model,
    load_uf_model,
    predict_ktv,
    predict_uf,
    uf_version,
)
from .schemas import (
    FeasibleLimits,
    FeasiblePoint,
    FeasibleRangeRequest,
    FeasibleRangeResponse,
    KtvAchievable,
    PrescriptionItem,
    Recommendation,
    RecommendRequest,
    RecommendResponse,
)

log = logging.getLogger(__name__)


def _pick_versions(req) -> tuple[str, str]:
    """Choose the two model versions for this request: with / without prior, based on has_prev only."""
    ktv_v, uf_v = ktv_version(req.has_prev), uf_version(req.has_prev)
    log.info("model %s has_prev=%s → ktv=%s uf=%s", req.pd_type, req.has_prev, ktv_v, uf_v)
    return ktv_v, uf_v


TIME_GRID = np.arange(TIME_MIN, TIME_MAX + TIME_STEP, TIME_STEP, dtype=np.float32)


def _norm(w) -> np.ndarray:
    a = np.asarray(w, dtype=np.float64)
    return a / a.sum()


# Pre-built arrays for combo-based sampling
_FILL_LOW = np.asarray(FILL_OPTIONS_LOW, dtype=np.int32)
_FILL_425 = np.asarray(FILL_OPTIONS_425, dtype=np.int32)
_FILL_75 = np.asarray(FILL_OPTIONS_75, dtype=np.int32)
_P_FILL_LOW = _norm(FILL_WEIGHTS_LOW)
_P_FILL_425 = _norm(FILL_WEIGHTS_425)
_P_FILL_75 = _norm(FILL_WEIGHTS_75)
_COMBO_PROB = _norm(COMBO_WEIGHTS)

# Exchange-count candidates and weights (per concentration index)
_EXCH_LOW = np.arange(1, EXCHANGES_PER_CONC_MAX[0] + 1, dtype=np.int32)
_P_EXCH_LOW = _norm(EXCHANGE_WEIGHTS_LOW)
_EXCH_425 = np.arange(1, EXCHANGES_PER_CONC_MAX[2] + 1, dtype=np.int32)
_P_EXCH_425 = _norm(EXCHANGE_WEIGHTS_425)

# Fill-volume group of each concentration (low concentrations 0/1 share one fill volume; high ones are independent)
_LOW_IDX = [0, 1]
_HIGH_IDX = [2, 3]

# Clinical prevalence order of combinations (= COMBO_WEIGHTS descending), used for round-robin slot
# allocation so that rare but valid combinations such as (2.5,4.25,7.5) also get a slot.
_COMBO_RANK: dict[tuple[int, ...], int] = {
    tuple(sorted(combo)): rank
    for rank, (combo, _) in enumerate(
        sorted(zip(COMBO_OPTIONS, COMBO_WEIGHTS), key=lambda kv: -kv[1])
    )
}


def _min_time_total(target: float) -> float:
    """Minimum total dwell: relaxed when the target peritoneal Kt/V is below LOW_TARGET_KTV (see config)."""
    return MIN_TIME_TOTAL_LOW_TARGET if target < LOW_TARGET_KTV - 1e-9 else MIN_TIME_TOTAL


def _sample_candidates(
    n: int, rng: np.random.Generator, min_time_total: float = MIN_TIME_TOTAL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample n raw candidates.

    Returns (vols, times, fills, n_exch), each of shape [n, 4]:
      vols   = daily total volume of the concentration  = fills * n_exch
      times  = daily total dwell of the concentration   = dwell per exchange * n_exch
      fills  = fill volume per exchange (mL)
      n_exch = number of exchanges

    The sampling unit is "fill volume per bag × exchanges" rather than total volume, so the
    recommended total always splits into equal portions and every exchange has the same
    volume and dwell time.
    """
    # 1) Draw a concentration combination according to COMBO_WEIGHTS
    combo_idx = rng.choice(len(COMBO_OPTIONS), size=n, p=_COMBO_PROB)

    # 2) Fill volume: 1.5%/2.5% share one value (so every bag has the same volume); 4.25% and 7.5%
    #    have their own bag sizes but usually reuse the daytime volume (real data: 92% / 80%).
    #    Weights come from real per-bag records, not uniform sampling, which would produce many
    #    rare partial-bag prescriptions.
    fills = np.zeros((n, 4), dtype=np.int32)
    fill_low = rng.choice(_FILL_LOW, size=n, p=_P_FILL_LOW)
    for j in _LOW_IDX:
        fills[:, j] = fill_low

    def _high_fill(opts: np.ndarray, probs: np.ndarray, p_same: float) -> np.ndarray:
        own = rng.choice(opts, size=n, p=probs)
        # If the daytime fill volume is also available for this concentration, reuse it with probability p_same
        share = (rng.random(n) < p_same) & np.isin(fill_low, opts)
        return np.where(share, fill_low, own).astype(np.int32)

    fills[:, 2] = _high_fill(_FILL_425, _P_FILL_425, P_SAME_FILL_AS_LOW[2])
    fills[:, 3] = _high_fill(_FILL_75, _P_FILL_75, P_SAME_FILL_AS_LOW[3])

    # 3) Exchanges per concentration (weighted; cap follows real use of that concentration)
    n_exch_all = np.empty((n, 4), dtype=np.int32)
    for j in _LOW_IDX:
        n_exch_all[:, j] = rng.choice(_EXCH_LOW, size=n, p=_P_EXCH_LOW)
    n_exch_all[:, 2] = rng.choice(_EXCH_425, size=n, p=_P_EXCH_425)
    n_exch_all[:, 3] = EXCHANGES_PER_CONC_MAX[3]   # 7.5% once daily (real data: 99.3%)

    # 4) Keep only the selected concentrations; zero out the rest
    active = np.zeros((n, 4), dtype=bool)
    for ci, combo in enumerate(COMBO_OPTIONS):
        mask = combo_idx == ci
        for j in combo:
            active[mask, j] = True

    n_exch = np.where(active, n_exch_all, 0).astype(np.int32)
    fills = np.where(active, fills, 0).astype(np.int32)
    vols = (fills * n_exch).astype(np.int32)

    # Per-concentration total-volume cap
    valid = np.ones(n, dtype=bool)
    for j, cap in CONC_VOL_MAX.items():
        valid &= vols[:, j] <= cap

    total_vol = vols.sum(axis=1)
    valid &= (total_vol >= MIN_VOL_TOTAL) & (total_vol <= MAX_VOL_TOTAL)

    # Total daily exchanges must be clinically feasible (real median 4, p95 5)
    total_exch = n_exch.sum(axis=1)
    valid &= (total_exch >= MIN_TOTAL_EXCHANGES) & (total_exch <= MAX_TOTAL_EXCHANGES)

    # 5) Dwell per exchange: identical for every exchange of a concentration; total dwell = dwell per exchange * exchanges
    dwell_per = rng.choice(TIME_GRID, size=(n, 4)).astype(np.float32)
    long_grid = TIME_GRID[TIME_GRID >= LONG_DWELL_MIN_HR]
    if long_grid.size == 0:
        long_grid = TIME_GRID[-1:]
    dwell_per[:, 3] = rng.choice(long_grid, size=n)   # 7.5% always uses a long dwell

    # Bounds on dwell per exchange (from real per-exchange records: lower p5, upper max)
    for j, min_d in MIN_DWELL_PER_EXCHANGE.items():
        valid &= ~active[:, j] | (dwell_per[:, j] >= min_d)
    for j, max_d in MAX_DWELL_PER_EXCHANGE.items():
        valid &= ~active[:, j] | (dwell_per[:, j] <= max_d)

    # 7.5% (icodextrin) must be the longest dwell of the day (99.2% of real prescriptions comply).
    # Note the comparison uses dwell per exchange, not total dwell: 7.5% is a single bag, so its total dwell is naturally short.
    if ICO_MUST_BE_LONGEST_DWELL:
        oth_idx = [0, 1, 2]
        oth_act = active[:, oth_idx]
        oth_max = np.where(oth_act, dwell_per[:, oth_idx], -1.0).max(axis=1)
        valid &= ~(active[:, 3] & oth_act.any(axis=1)) | (dwell_per[:, 3] >= oth_max)

    dwell_per = np.where(active, dwell_per, 0.0).astype(np.float32)
    times = (dwell_per * n_exch).astype(np.float32)

    total_time = times.sum(axis=1)
    # CAPD is "continuous" PD, so the peritoneum should hold dialysate almost all day; real prescriptions med=22h, p25=20h.
    valid &= (total_time >= min_time_total) & (total_time <= MAX_TIME_TOTAL)

    # Rule: within a prescription, the vol of 4.25% / 7.5% (high concentrations) must be strictly
    # smaller than the vol of 1.5% / 2.5% (low concentrations); with HIGH_CONC_STRICT_TIME=True the
    # staytime must also be smaller. Applies only when both high and low concentrations are present.
    hv, ht = vols[:, _HIGH_IDX], times[:, _HIGH_IDX]
    lv, lt = vols[:, _LOW_IDX],  times[:, _LOW_IDX]
    ha, la = hv > 0, lv > 0
    has_high = ha.any(axis=1)
    has_low  = la.any(axis=1)
    SENT_HIGH = -1
    SENT_LOW  = 10 ** 9
    hv_max = np.where(ha, hv, SENT_HIGH).max(axis=1)
    ht_max = np.where(ha, ht, SENT_HIGH).max(axis=1)
    lv_min = np.where(la, lv, SENT_LOW).min(axis=1)
    lt_min = np.where(la, lt, SENT_LOW).min(axis=1)
    mixed  = has_high & has_low
    ok_mixed = hv_max < lv_min
    if HIGH_CONC_STRICT_TIME:
        ok_mixed = ok_mixed & (ht_max < lt_min)
    valid &= ~mixed | ok_mixed

    vols, times = vols[valid], times[valid]
    fills, n_exch = fills[valid], n_exch[valid]

    if len(vols) == 0:
        return vols, times, fills, n_exch

    # dedup on (vols, times) rows
    combined = np.concatenate([vols.astype(np.float64), times.astype(np.float64)], axis=1)
    _, uniq_idx = np.unique(combined, axis=0, return_index=True)
    uniq_idx.sort()
    return vols[uniq_idx], times[uniq_idx], fills[uniq_idx], n_exch[uniq_idx]


def _build_feature_frame(
    req: RecommendRequest,
    vols: np.ndarray,
    times: np.ndarray,
) -> pd.DataFrame:
    """Build DataFrame containing every column any model in this branch needs.

    Model features:
      * Kt/V: body + PET + 5 reparameterized prescription variables (total_vol_per_TBW,
        icodextrin_vol_share, glucose_conc_wmean, total_staytime, icodextrin_staytime);
        with a prior prescription, the same 5 variables prefixed with prev_ are added
      * UF: body + PET + per-concentration vol_per_TBW / staytime; with a prior prescription,
        prev_{pd}_{c}_vol_per_TBW / prev_{pd}_{c}_staytime are added
      * Prior volumes are divided by the current TBW, the same as current volumes
      * Residual renal function is not included
    Both formats go into one table; each model takes the columns listed in its own feature_cols.
    """
    p = req.patient
    bsa = bsa_mosteller(p.height, p.weight)   # the training data's BSA column uses Mosteller
    tbw = p.tbw if p.tbw is not None else tbw_watson(p.sex, p.age, p.height, p.weight)

    n = vols.shape[0]
    pd_lower = req.pd_type.lower()  # "capd" or "apd"

    data: dict[str, np.ndarray | float | int] = {
        "sex": np.full(n, p.sex, dtype=np.int8),
        "age": np.full(n, p.age, dtype=np.float64),
        "weight": np.full(n, p.weight, dtype=np.float64),
        "height": np.full(n, p.height, dtype=np.float64),
        "PET_encoded": np.full(n, p.pet_encoded, dtype=np.int8),
        "BSA": np.full(n, bsa, dtype=np.float64),
        "TBW": np.full(n, tbw, dtype=np.float64),
    }

    vpt = {c: vols[:, i].astype(np.float64) / tbw for i, c in enumerate(CONCS)}
    st = {c: times[:, i].astype(np.float64) for i, c in enumerate(CONCS)}
    for c in CONCS:
        data[f"{pd_lower}_{c}_vol_per_TBW"] = vpt[c]
        data[f"{pd_lower}_{c}_staytime"] = st[c]
    data.update(reparam_block(vpt, st))

    if req.has_prev and req.prev is not None:
        prev = req.prev
        prev_vols = {
            "1.5": prev.vol_1_5, "2.5": prev.vol_2_5,
            "4.25": prev.vol_4_25, "7.5": prev.vol_7_5,
        }
        prev_times = {
            "1.5": prev.time_1_5, "2.5": prev.time_2_5,
            "4.25": prev.time_4_25, "7.5": prev.time_7_5,
        }
        pvpt = {c: np.full(n, prev_vols[c] / tbw, dtype=np.float64) for c in CONCS}
        pst = {c: np.full(n, prev_times[c], dtype=np.float64) for c in CONCS}
        for c in CONCS:
            data[f"prev_{pd_lower}_{c}_vol_per_TBW"] = pvpt[c]
            data[f"prev_{pd_lower}_{c}_staytime"] = pst[c]
        for k, v in reparam_block(pvpt, pst).items():
            data[f"prev_{k}"] = v

    return pd.DataFrame(data)


_SORT_KEYS = ["n_types", "high_conc", "overshoot", "total_time"]
# Order used to choose which prescriptions to keep: for equal number of types and high concentrations,
#   1) total dwell within the typical range first (outside it, by distance in 1-hour units)
#   2) overshoot bin (OVERSHOOT_BIN); no finer comparison within a bin
#   3) random (using the request seed, so fixed mode remains reproducible)
# Comparing raw overshoot without binning pushes dwell all the way to the lower bound, because
# shorter dwell gives lower predicted Kt/V and thus smaller overshoot.
# The final display order still uses _SORT_KEYS.
_SELECT_KEYS = ["n_types", "high_conc", "_dwell_gap", "_ov_bin", "_rand"]


def _rank_and_pick(
    df: pd.DataFrame, num_rec: int,
    rng: np.random.Generator | None = None,
    typical_time: tuple[float, float] = TYPICAL_TIME_TOTAL,
) -> pd.DataFrame:
    """Select the num_rec prescriptions to display.

    1) Deduplicate on identical per-concentration volumes, keeping the first row in _SELECT_KEYS order
       (fewest types and high concentrations, dwell closest to the typical range, overshoot bin, then random).
    2) Near-duplicate removal: within the same concentration combination and total exchange count,
       total volumes differing by < MIN_VOL_GAP_ML are treated as minor variants of one prescription
       and only one is kept, so that 1.5%+2.5% redistributed between the two concentrations does
       not take several slots.
    3) Round-robin slot allocation: each concentration combination with candidates gets one slot,
       then a second, ... Combinations are ordered by clinical prevalence (COMBO_WEIGHTS) rather
       than "fewest types first", so rare combinations (e.g. 2.5+4.25+7.5) are not always excluded.
    4) Finally sort by (number of types, high-concentration count, overshoot, total dwell) so rank is meaningful.
    """
    vol_cols = [f"vol_{c}" for c in CONCS]
    nex_cols = [f"nex_{c}" for c in CONCS]

    df = df.copy()
    lo, hi = typical_time
    tt = df["total_time"]
    df["_dwell_gap"] = np.where(tt < lo, lo - tt, np.where(tt > hi, tt - hi, 0.0)).round()
    df["_ov_bin"] = np.floor(df["overshoot"] / OVERSHOOT_BIN)
    df["_rand"] = (rng if rng is not None else np.random.default_rng()).random(len(df))
    df = (
        df.sort_values(_SELECT_KEYS)
          .drop_duplicates(subset=vol_cols)
          .copy()
    )
    if df.empty:
        return df.drop(columns=["_dwell_gap", "_ov_bin", "_rand"]).reset_index(drop=True)

    # combo signature = tuple of active conc indices (sorted ascending)
    nz = (df[vol_cols].values > 0)
    df["_combo"] = [tuple(np.where(row)[0]) for row in nz]
    df["_total_ex"] = df[nex_cols].sum(axis=1).astype(int)

    # ── 2) Near-duplicate removal (greedy: scan rows in sorted order; keep only if far enough from those kept) ──
    keep: list = []
    for _, grp in df.groupby(["_combo", "_total_ex"], sort=False):
        taken: list[float] = []
        for idx, tv in grp["total_vol"].items():
            if all(abs(tv - v) >= MIN_VOL_GAP_ML for v in taken):
                taken.append(float(tv))
                keep.append(idx)
    df = df.loc[keep].sort_values(_SELECT_KEYS)

    # ── 3) Round-robin slot allocation ─────────────────────────────────────
    buckets = [
        grp for _, grp in sorted(
            df.groupby("_combo", sort=False),
            # Known combinations use clinical prevalence order; those not in COMBO_OPTIONS go last
            key=lambda kv: _COMBO_RANK.get(kv[0], len(_COMBO_RANK)),
        )
    ]
    # When there are few candidate combinations (e.g. only one or two are feasible at a high target),
    # relax the per-combination cap; otherwise num_rec cannot be filled.
    per_combo_cap = max(
        MAX_PER_COMBO,
        -(-num_rec // max(1, len(buckets))),   # ceil division
    )

    picked: list = []
    for pos in range(per_combo_cap):
        for b in buckets:
            if pos < len(b):
                picked.append(b.index[pos])
                if len(picked) >= num_rec:
                    break
        if len(picked) >= num_rec:
            break

    out = df.loc[picked].drop(columns=["_combo", "_total_ex", "_dwell_gap", "_ov_bin", "_rand"])
    return (
        out.sort_values(_SORT_KEYS)
           .head(num_rec)
           .reset_index(drop=True)
    )


def _achievable(ktv: np.ndarray) -> KtvAchievable:
    """Range of predicted Kt/V achievable for this patient under the current rules."""
    q = np.percentile(ktv, [5, 25, 50, 75, 95])
    return KtvAchievable(
        n=int(ktv.size),
        min=float(ktv.min()), p5=float(q[0]), p25=float(q[1]),
        p50=float(q[2]), p75=float(q[3]), p95=float(q[4]),
        max=float(ktv.max()),
    )


def _prescription_signature(vols: np.ndarray, n_exch: np.ndarray) -> np.ndarray:
    """Assign each candidate an ID that distinguishes prescriptions a user would see as different.

    Matches the near-duplicate criterion of step 2 in _rank_and_pick: concentration combination +
    total exchanges + total volume (binned by MIN_VOL_GAP_ML). Used to estimate roughly how many
    prescriptions can be offered at a given target.
    """
    combo_key = (vols > 0).astype(np.int32) @ np.array([1, 2, 4, 8], dtype=np.int32)
    total_ex = n_exch.sum(axis=1).astype(np.int32)
    vol_bin = np.rint(vols.sum(axis=1) / MIN_VOL_GAP_ML).astype(np.int32)
    sig = np.stack([combo_key, total_ex, vol_bin], axis=1)
    _, sig_id = np.unique(sig, axis=0, return_inverse=True)
    return sig_id


def feasible_range(req: FeasibleRangeRequest) -> FeasibleRangeResponse:
    """Lightweight pre-submission estimate: number of feasible prescriptions for this patient at each target Kt/V.

    Only the Kt/V model runs, not the UF model, so it is much cheaper than a full recommendation.
    The frontend uses the result to grey out unreachable segments of the slider, so users see it
    while dragging rather than getting an empty page after clicking "compute recommendations".
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(req.seed)
    ktv_v, _ = _pick_versions(req)
    bundle = load_ktv_model(req.pd_type, ktv_v)

    # Sample once with the loosest lower bound; each target grid point then applies its own bound (see loop below)
    vols, times, _fills, n_exch = _sample_candidates(
        req.num_samples, rng, min(MIN_TIME_TOTAL, MIN_TIME_TOTAL_LOW_TARGET))
    m = _vpt_mask(req, vols)
    vols, times, n_exch = vols[m], times[m], n_exch[m]
    grid = np.round(
        np.arange(TARGET_KTV_HARD_MIN, TARGET_KTV_HARD_MAX + 1e-9, FEASIBLE_GRID_STEP),
        2,
    )
    limits = FeasibleLimits(
        max_vol_total_ml=_max_vol_for_patient(req),
        max_total_exchanges=MAX_TOTAL_EXCHANGES,
        max_time_total_hr=MAX_TIME_TOTAL,
    )
    if vols.shape[0] == 0:
        return FeasibleRangeResponse(
            ktv_model_version=ktv_v,
            n_candidates=0,
            tolerance=req.ktv_tolerance,
            sparse_n=FEASIBLE_SPARSE_N,
            limits=limits,
            achievable=None,
            points=[FeasiblePoint(ktv=float(t), n_candidates=0, n_distinct=0, n_combos=0)
                    for t in grid],
        )

    X = _build_feature_frame(req, vols, times)
    ktv = predict_ktv(bundle, X)
    sig_id = _prescription_signature(vols, n_exch)
    combo_key = (vols > 0).astype(np.int32) @ np.array([1, 2, 4, 8], dtype=np.int32)

    points: list[FeasiblePoint] = []
    total_t = times.sum(axis=1)
    for t in grid:
        m = (ktv >= t) & (ktv <= t + req.ktv_tolerance) & (total_t >= _min_time_total(t))
        if not m.any():
            points.append(FeasiblePoint(ktv=float(t), n_candidates=0,
                                        n_distinct=0, n_combos=0))
            continue
        points.append(FeasiblePoint(
            ktv=float(t),
            n_candidates=int(m.sum()),
            n_distinct=int(np.unique(sig_id[m]).size),
            n_combos=int(np.unique(combo_key[m]).size),
        ))

    log.info("feasible-range: candidates=%d elapsed=%.2fs",
             vols.shape[0], time.perf_counter() - t0)
    return FeasibleRangeResponse(
        ktv_model_version=ktv_v,
        n_candidates=int(vols.shape[0]),
        tolerance=req.ktv_tolerance,
        sparse_n=FEASIBLE_SPARSE_N,
        limits=limits,
        achievable=_achievable(ktv),
        points=points,
    )


def recommend(req: RecommendRequest) -> RecommendResponse:
    t0 = time.perf_counter()
    rng = np.random.default_rng(req.seed)

    ktv_v, uf_v = _pick_versions(req)
    ktv_bundle = load_ktv_model(req.pd_type, ktv_v)
    uf_bundle = load_uf_model(req.pd_type, uf_v)

    vols, times, fills, n_exch = _sample_candidates(req.num_samples, rng, _min_time_total(req.target_ktv))
    m = _vpt_mask(req, vols)
    vols, times, fills, n_exch = vols[m], times[m], fills[m], n_exch[m]
    n_sampled = int(vols.shape[0])
    if n_sampled == 0:
        return RecommendResponse(
            request_summary=req.model_dump(),
            ktv_model_version=ktv_v,
            uf_model_version=uf_v,
            n_sampled=0,
            n_in_target=0,
            recommendations=[],
        )

    X = _build_feature_frame(req, vols, times)
    ktv_pred = predict_ktv(ktv_bundle, X)
    # Always report the Kt/V range achievable for this patient under the current rules, whether or not
    # prescriptions are found, so the frontend can explain an empty result instead of just saying "none found".
    achievable = _achievable(ktv_pred)

    lo = req.target_ktv
    hi = req.target_ktv + req.ktv_tolerance
    in_target = (ktv_pred >= lo) & (ktv_pred <= hi)
    if not in_target.any():
        return RecommendResponse(
            request_summary=req.model_dump(),
            ktv_model_version=ktv_v,
            uf_model_version=uf_v,
            n_sampled=n_sampled,
            n_in_target=0,
            ktv_achievable=achievable,
            recommendations=[],
        )

    X_t = X[in_target].reset_index(drop=True)
    vols_t = vols[in_target]
    times_t = times[in_target]
    fills_t = fills[in_target]
    nex_t = n_exch[in_target]
    ktv_t = ktv_pred[in_target]

    uf_pred = predict_uf(uf_bundle, X_t)

    df = pd.DataFrame({
        "predicted_ktv": ktv_t,
        "overshoot": ktv_t - req.target_ktv,
        "uf_q10": uf_pred["q10"],
        "uf_q50": uf_pred["q50"],
        "uf_q90": uf_pred["q90"],
    })
    for i, c in enumerate(CONCS):
        df[f"vol_{c}"] = vols_t[:, i]
        df[f"time_{c}"] = times_t[:, i]
        df[f"fill_{c}"] = fills_t[:, i]
        df[f"nex_{c}"] = nex_t[:, i]
    nz = vols_t > 0
    df["n_types"] = nz.sum(axis=1)
    df["high_conc"] = nz[:, 2].astype(int) + nz[:, 3].astype(int)
    df["total_vol"] = vols_t.sum(axis=1)
    df["total_time"] = times_t.sum(axis=1)

    low = req.target_ktv < LOW_TARGET_KTV - 1e-9
    df = _rank_and_pick(df, req.num_rec, rng,
                        TYPICAL_TIME_TOTAL_LOW_TARGET if low else TYPICAL_TIME_TOTAL)

    recs: list[Recommendation] = []
    for rank, (_, row) in enumerate(df.iterrows(), start=1):
        items = [
            PrescriptionItem(
                conc=c,
                vol_ml=float(row[f"vol_{c}"]),
                staytime_hr=float(row[f"time_{c}"]),
                fill_ml=float(row[f"fill_{c}"]),
                exchanges=int(row[f"nex_{c}"]),
                dwell_hr=(
                    float(row[f"time_{c}"]) / int(row[f"nex_{c}"])
                    if int(row[f"nex_{c}"]) > 0 else 0.0
                ),
            )
            for c in CONCS
            if row[f"vol_{c}"] > 0
        ]
        recs.append(Recommendation(
            rank=rank,
            predicted_ktv=float(row["predicted_ktv"]),
            overshoot=float(row["overshoot"]),
            n_types=int(row["n_types"]),
            high_conc_count=int(row["high_conc"]),
            total_vol_ml=float(row["total_vol"]),
            total_time_hr=float(row["total_time"]),
            uf_q10_ml=float(row["uf_q10"]),
            uf_q50_ml=float(row["uf_q50"]),
            uf_q90_ml=float(row["uf_q90"]),
            items=items,
        ))

    log.info("recommend done: sampled=%d in_target=%d returned=%d elapsed=%.2fs",
             n_sampled, int(in_target.sum()), len(recs), time.perf_counter() - t0)
    return RecommendResponse(
        request_summary=req.model_dump(),
        ktv_model_version=ktv_v,
        uf_model_version=uf_v,
        n_sampled=n_sampled,
        n_in_target=int(in_target.sum()),
        ktv_achievable=achievable,
        recommendations=recs,
    )
