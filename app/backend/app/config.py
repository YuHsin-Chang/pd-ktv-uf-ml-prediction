"""Constants for PD recommendation engine."""
from __future__ import annotations

import os
from pathlib import Path

MODEL_DIR = Path(os.environ.get("PD_MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))

CONCS: tuple[str, ...] = ("1.5", "2.5", "4.25", "7.5")

# ── Total-volume limits: calibrated on the distribution of CAPD prescriptions in the training data ──
#   Daily total volume: p5=3900, median=7500, p95=10000, p99=12500
MAX_VOL_TOTAL = 12500      # ~p99; also exactly 5 bags × 2500 mL, consistent with the exchange-count cap
MIN_VOL_TOTAL = 3000       # p5=3900, slightly relaxed
#
# MAX_VOL_TOTAL is not relaxed for body size: prescriptions of large patients also fall within this cap.
# When no prescription is found for a large patient at a high target, the system tells the user
# what this patient can achieve (see /api/feasible-range) instead of relaxing the cap to produce
# clinically uncommon prescriptions.

# === Sampling distribution: concentration combinations + discrete volume candidates per concentration ===
# CONCS order = ("1.5", "2.5", "4.25", "7.5") → index 0,1,2,3
# Combinations and weights (empirical clinical distribution); weights are normalized
COMBO_OPTIONS: tuple[tuple[int, ...], ...] = (
    (0, 1),        # 1.5% + 2.5%
    (1, 3),        # 2.5% + 7.5%
    (0, 1, 3),     # 1.5% + 2.5% + 7.5%
    (0,),          # 1.5%
    (1,),          # 2.5%
    (1, 2, 3),     # 2.5% + 4.25% + 7.5%
    (0, 3),        # 1.5% + 7.5%
)
COMBO_WEIGHTS: tuple[float, ...] = (0.35, 0.21, 0.20, 0.13, 0.06, 0.03, 0.01)
# Share of each concentration combination among training-data prescriptions (for reference; matches the weights above):
#   (1.5,2.5) 36.0% | (2.5,7.5) 20.7% | (1.5,2.5,7.5) 20.5% | (1.5,) 12.2%
#   (2.5,) 5.9% | (2.5,4.25,7.5) 3.4% | (1.5,7.5) 0.8%
# This order is also the combination priority when slots are allocated round-robin (see recommend._rank_and_pick).

# ── Fill volume per bag × number of exchanges ──────────────────────────────────
# Total volume is not sampled directly; fill volume per bag and number of exchanges are sampled,
# and total = fill volume × exchanges. Each exchange then uses the same volume instead of varying
# bag by bag, and the total always divides into equal portions.
#
# Bag sizes: 1.5% / 2.5% come in 2000 and 2500 mL; 4.25% / 7.5% only in 2000 mL.
# Fills smaller than a full bag are allowed (common in practice, e.g. small patients filling only
# 1500 mL per exchange), but are **weighted**; uniform sampling would produce many partial-bag
# prescriptions that are rare in reality.
#
# Weights come from per-bag records in the training data (actual volumes snapped to the nearest grid point):
#              1000    1500    2000    2500
#   1.5%        9.8%   33.3%   47.7%    9.1%
#   2.5%        7.4%   26.8%   56.4%    9.4%
#   4.25%      14.1%   49.3%   36.6%    0.0%   ← never 2500 (only 2000 mL bags)
#   7.5%        5.9%   27.5%   65.8%    0.8%   ← mostly full 2000 mL bags
FILL_OPTIONS_LOW: tuple[int, ...] = (1000, 1500, 2000, 2500)   # 1.5% / 2.5%
FILL_WEIGHTS_LOW: tuple[float, ...] = (0.085, 0.295, 0.525, 0.095)
FILL_OPTIONS_425: tuple[int, ...] = (1000, 1500, 2000)
FILL_WEIGHTS_425: tuple[float, ...] = (0.14, 0.49, 0.37)
# 7.5% (icodextrin) allows only 1500 / 2000: the full 2000 mL bag is the norm (65.8%),
# 1000 mL is only 5.9%; prescribing half a bag wastes most of the bag, so it is not offered.
FILL_OPTIONS_75: tuple[int, ...] = (1500, 2000)
FILL_WEIGHTS_75: tuple[float, ...] = (0.29, 0.71)

# A prescription is easiest to perform when every bag has the same volume. Among real prescriptions
# with >=2 bags, 87.2% have all bags at the same volume and 99.7% have max-min difference <=500 mL.
# Looking at high-concentration vs daytime bags separately: 4.25% 92.2% same, 7.5% 80.5% same.
# Hence the high-concentration fill volume reuses the daytime fill volume with this probability
# (only when the daytime volume is in that concentration's allowed list; otherwise it uses its own
# weighted sampling).
P_SAME_FILL_AS_LOW: dict[int, float] = {2: 0.92, 3: 0.80}

# ── Number of exchanges ─────────────────────────────────────────────────────
# Per-concentration exchange cap + weights, taken from the real distribution of
# "how many bags are used when this concentration is used":
#   1.5%   1x 31.4% | 2x 32.0% | 3x 24.9% | 4x 10.5% | 5x 0.9% | 6x 0.2%
#   2.5%   1x 24.1% | 2x 35.0% | 3x 27.5% | 4x 11.8% | 5x 1.3%
#   4.25%  1x 92.3% | 2x  6.2% | 3x 1.5%
#   7.5%   1x 99.3% | 2x  0.7%   ← once daily is the standard use of icodextrin
EXCHANGES_PER_CONC_MAX: dict[int, int] = {0: 4, 1: 4, 2: 2, 3: 1}
EXCHANGE_WEIGHTS_LOW: tuple[float, ...] = (0.28, 0.34, 0.27, 0.11)   # 1,2,3,4 exchanges
EXCHANGE_WEIGHTS_425: tuple[float, ...] = (0.94, 0.06)               # 1,2 exchanges

# Total exchanges per prescription. Real distribution:
#   1x 0.4% | 2x 2.6% | 3x 9.9% | 4x 69.2% | 5x 17.3% | 6x 0.5% | 8x 0.1%
# <=5 exchanges covers 99.3%; six exchanges a day is too burdensome for patients, so the cap is 5.
# 5 bags × 2500 = 12500 = MAX_VOL_TOTAL, consistent with each other.
MIN_TOTAL_EXCHANGES = 3
MAX_TOTAL_EXCHANGES = 5

# Daily total-volume cap per concentration. Real per-concentration daily total distribution:
#   1.5%  med 3800 p95 7395 p99 10000 max 10000
#   2.5%  med 4000 p95 8000 p99 10000 max 12500
#   4.25% med 1700 p95 3320 p99  4396 max  5100
#   7.5%  med 2000 p95 2000 p99  2300 max  3000
# 7.5% is capped at 1 bag, so its maximum is 2000 (the real p95 is also 2000).
CONC_VOL_MAX: dict[int, int] = {0: 10000, 1: 10000, 2: 4000, 3: 2000}

TIME_MIN = 2.0     # minimum dwell of 2 hours per bag
TIME_MAX = 24.0
TIME_STEP = 0.5
# ── Total dwell time: CAPD is "continuous" PD, so the peritoneum should hold dialysate almost all day ──
#   Real total_time: p5=12, p25=20, med=22, p75=24, p95=24
MAX_TIME_TOTAL = 22.0     # daily total-dwell cap for recommended prescriptions: 22 hours
MIN_TIME_TOTAL = 18.0     # avoid recommending prescriptions with too short a total dwell
# Relaxed when the target peritoneal Kt/V is low (incremental PD: PD need not fill the whole day).
# Decided by the target rather than residual renal Kt/V, because users may not fill in residual renal fields.
# In the training data, prescriptions with lower peritoneal Kt/V also have clearly shorter total dwell.
LOW_TARGET_KTV = 1.5
MIN_TIME_TOTAL_LOW_TARGET = 12.0
# "Typical total-dwell range" used when picking prescriptions (roughly real p25–max). Within the range
# all values are treated as equally good and ties are broken randomly; outside it, preference decays with distance.
# Why not a single preferred value: ranking only by "smallest overshoot" concentrates recommendations at
# the lower bound (shorter dwell gives lower predicted Kt/V); preferring a single value makes all
# recommendations identical. A range + randomness keeps the dwell distribution close to real prescriptions.
TYPICAL_TIME_TOTAL: tuple[float, float] = (20.0, 22.0)             # target ≥ 1.5: p25 20–21
TYPICAL_TIME_TOTAL_LOW_TARGET: tuple[float, float] = (18.0, 22.0)  # target < 1.5: p25 19
# Overshoot is binned by this width; within a bin overshoot is not compared further, so dwell time can vary
OVERSHOOT_BIN = 0.05

# Minimum single-dwell time for icodextrin (7.5%).
# In the training data, 7.5% single dwells: p10=8.0, median=9.0; >=8h covers about 90% of real use.
# Icodextrin is a high-molecular-weight glucose polymer; its UF and clearance only develop with a
# long dwell, so a 6.5-hour dwell wastes the bag.
LONG_DWELL_MIN_HR = 8.0

# ── Dwell time per exchange ─────────────────────────────────────────────────
# Every exchange of the same concentration has the same dwell (total dwell = dwell per exchange × exchanges),
# so the patient's schedule is regular.
# Thresholds taken from per-exchange records in the training data:
#            1.5%   2.5%   4.25%   7.5%
#   p1        2.0    2.0    2.7     5.4
#   p5        3.0    3.0    3.0     7.0
#   median    4.0    4.0    4.0     9.0
# p5 rather than p1: p1 would let the system recommend "four exchanges a day, 2 hours each",
# which is hard for patients to follow.
# 7.5% reuses LONG_DWELL_MIN_HR directly (see above).
MIN_DWELL_PER_EXCHANGE: dict[int, float] = {0: 3.0, 1: 3.0, 2: 3.0, 3: LONG_DWELL_MIN_HR}

# Maximum dwell per exchange (with long dwells, high-concentration glucose is absorbed and UF is lost).
# Taken from the maximum real single dwell:
#            1.5%   2.5%   4.25%   7.5%
#   p95       8.0   10.0    5.0    12.0
#   max      18.0   13.0    7.0    13.0
MAX_DWELL_PER_EXCHANGE: dict[int, float] = {0: 18.0, 1: 13.0, 2: 7.0, 3: 13.0}

# Constraint of high concentrations (4.25%/7.5%) relative to low concentrations (1.5%/2.5%).
#   True  = both vol and staytime must be smaller (only 75.5% of real prescriptions comply; too strict)
#   False = compare vol only (84.2% of real prescriptions comply)
HIGH_CONC_STRICT_TIME = False

# 7.5% (icodextrin) must be the bag with the "longest" dwell of the day.
# Icodextrin is a high-molecular-weight glucose polymer whose UF is sustained slowly by the osmotic
# gradient; clinically it is used specifically for the long dwell (usually the overnight bag).
# Among training-data prescriptions containing both 7.5% and other concentrations:
#   7.5% single dwell >  longest single dwell of other concentrations: 97.4%
#   7.5% single dwell >= longest single dwell of other concentrations: 99.2%
#   median difference +5.0h (p5 +2.0h), minimum -1.0h
ICO_MUST_BE_LONGEST_DWELL = True

# Maximum number of representatives kept per concentration combination (so one combo does not take too many slots).
# Slots are allocated round-robin: each combination with candidates first gets one, then a second, ...
# so this value is only a soft cap; it is relaxed automatically when there are too few combinations to fill num_rec.
MAX_PER_COMBO = 3

# Within the same combination and total exchange count, total volumes differing by less than this value
# are treated as "minor variants of the same prescription" and only one is kept, so that redistributing
# the same prescription between two concentrations does not take several slots.
MIN_VOL_GAP_ML = 1000

KTV_TOLERANCE = 0.2

# ── Bounds on the target Kt/V ───────────────────────────────────────────────
# The hard bounds are the "model's reliable range", which is a separate question from "clinical adequacy".
#   Outside the training-data range the model extrapolates, and the performance figures in
#   model_info.json no longer apply.
#   Upper bound 2.1: the search interval is [target, target+KTV_TOLERANCE], and the whole interval
#   should stay within the data range.
#   Below 1.3 the frontend locks "compute recommendations" (too few training samples, error grows
#   markedly; see ktv_error_curve in model_info.json), but the slider still goes down to 1.0 so users
#   can see how large the error is at low targets.
TARGET_KTV_HARD_MIN = 1.0
TARGET_KTV_HARD_MAX = 2.1

# Valid "fill volume × exchanges" combinations are sparse (50000 draws leave only ~570 valid candidates),
# but vectorized sampling is cheap (300000 draws take ~0.1 s), so the default is set high for good coverage.
DEFAULT_NUM_SAMPLES = 300000
MAX_NUM_SAMPLES = 1000000
MIN_NUM_SAMPLES = 1000

DEFAULT_NUM_REC = 20
MAX_NUM_REC = 100

# ── Feasible-range estimate (/api/feasible-range) ──────────────────────────
# Before submission, run one lightweight sampling pass to count, for this patient under the current
# rules, how many feasible prescriptions exist at each target Kt/V. Purpose: grey out unreachable
# segments directly on the slider so users see it while dragging, rather than only after submitting
# and getting an empty page.
# Only the Kt/V model runs, not the UF model, so it is much cheaper than a full recommendation.
#
# The sample count must equal DEFAULT_NUM_SAMPLES; otherwise the estimate "sees fewer" rare
# candidates than the actual recommendation and blocks targets that are in fact achievable.
FEASIBLE_NUM_SAMPLES = DEFAULT_NUM_SAMPLES
FEASIBLE_GRID_STEP = 0.05
# When a target has fewer feasible prescriptions than this, the frontend shows a "selectable but few options" notice
FEASIBLE_SPARSE_N = 3

DEFAULT_SEED = 42
