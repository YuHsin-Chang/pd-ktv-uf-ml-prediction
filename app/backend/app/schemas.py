"""Pydantic request / response models."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from .config import (
    CONCS,
    DEFAULT_NUM_REC,
    DEFAULT_NUM_SAMPLES,
    DEFAULT_SEED,
    FEASIBLE_NUM_SAMPLES,
    KTV_TOLERANCE,
    MAX_NUM_REC,
    MAX_NUM_SAMPLES,
    MIN_NUM_SAMPLES,
    TARGET_KTV_HARD_MAX,
    TARGET_KTV_HARD_MIN,
)

PDType = Literal["CAPD"]   # APD is not offered in this version (insufficient predictive performance of the APD model)


class PrevPrescription(BaseModel):
    """Prior prescription (used when has_prev=True). Times are in hours."""
    prev_residual_ktv: float = Field(..., ge=0, le=5)
    vol_1_5: float = Field(0, ge=0, le=15000, alias="1.5_vol")
    vol_2_5: float = Field(0, ge=0, le=15000, alias="2.5_vol")
    vol_4_25: float = Field(0, ge=0, le=15000, alias="4.25_vol")
    vol_7_5: float = Field(0, ge=0, le=15000, alias="7.5_vol")
    time_1_5: float = Field(0, ge=0, le=24, alias="1.5_staytime")
    time_2_5: float = Field(0, ge=0, le=24, alias="2.5_staytime")
    time_4_25: float = Field(0, ge=0, le=24, alias="4.25_staytime")
    time_7_5: float = Field(0, ge=0, le=24, alias="7.5_staytime")

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _check_plausible(self) -> "PrevPrescription":
        """Plausible ranges come from CAPD records with a prior prescription in the training data; the
        numbers match PREV_LIMITS in the frontend's utils/validate.js (the frontend highlights and
        explains invalid fields; this is the last line of defence)."""
        vol_max = {"1_5": 10000, "2_5": 12500, "4_25": 5100, "7_5": 3000}
        if self.prev_residual_ktv > 2:
            raise ValueError("Prior residual Kt/V must be between 0 and 2")
        used, tot_v, tot_t = 0, 0.0, 0.0
        for k, vmax in vol_max.items():
            v, t = getattr(self, f"vol_{k}"), getattr(self, f"time_{k}")
            if v == 0 and t == 0:
                continue
            c = k.replace("_", ".")
            if v == 0 or t == 0:
                raise ValueError(f"{c}%: volume and time must both be provided")
            if not (500 <= v <= vmax):
                raise ValueError(f"{c}%: volume must be between 500 and {vmax} mL")
            if t < 2:
                raise ValueError(f"{c}%: time must be between 2 and 24 hours")
            used += 1
            tot_v += v
            tot_t += t
        if used == 0:
            raise ValueError("Prior prescription must include volume and time for at least one concentration")
        if tot_v > 13000:
            raise ValueError("Prior prescription daily total volume exceeds 13,000 mL")
        if tot_t > 24:
            raise ValueError("Prior prescription total dwell exceeds 24 hours per day")
        return self


class Patient(BaseModel):
    sex: Literal[0, 1]
    age: int = Field(..., ge=18, le=100)
    height: float = Field(..., ge=140, le=200, description="cm")
    weight: float = Field(..., ge=30, le=150, description="kg")
    pet_encoded: int = Field(..., ge=0, le=3, description="0=H, 1=HA, 2=LA, 3=L")
    residual_ktv: float = Field(0.0, ge=0, le=5)
    tbw: Optional[float] = Field(
        None,
        ge=10, le=80,
        description="If None, estimated with the Watson formula (litres)",
    )


class RecommendRequest(BaseModel):
    pd_type: PDType = "CAPD"
    has_prev: bool = False

    patient: Patient

    # Hard bounds = the model's reliable range (covered by the training data); see config.TARGET_KTV_HARD_*.
    # This is not a clinical adequacy threshold; adequacy depends on total (peritoneal + residual renal) Kt/V.
    target_ktv: float = Field(1.7, ge=TARGET_KTV_HARD_MIN, le=TARGET_KTV_HARD_MAX)
    ktv_tolerance: float = Field(KTV_TOLERANCE, ge=0.0, le=1.0)

    num_samples: int = Field(DEFAULT_NUM_SAMPLES, ge=MIN_NUM_SAMPLES, le=MAX_NUM_SAMPLES)
    num_rec: int = Field(DEFAULT_NUM_REC, ge=1, le=MAX_NUM_REC)
    seed: Optional[int] = DEFAULT_SEED

    prev: Optional[PrevPrescription] = None

    @model_validator(mode="after")
    def _check_prev(self) -> "RecommendRequest":
        if self.has_prev and self.prev is None:
            raise ValueError("has_prev=true but the prev object is missing")
        return self


class PrescriptionItem(BaseModel):
    conc: str
    vol_ml: float          # daily total volume = fill_ml * exchanges
    staytime_hr: float     # daily total dwell = dwell_hr * exchanges
    fill_ml: float = 0     # fill volume per exchange
    exchanges: int = 0     # number of exchanges
    dwell_hr: float = 0    # dwell hours per exchange


class Recommendation(BaseModel):
    rank: int
    predicted_ktv: float
    overshoot: float
    n_types: int
    high_conc_count: int
    total_vol_ml: float
    total_time_hr: float
    uf_q10_ml: float
    uf_q50_ml: float
    uf_q90_ml: float
    items: list[PrescriptionItem]


class KtvAchievable(BaseModel):
    """Distribution of model-predicted Kt/V achievable for this patient under the current prescription rules.

    Purpose: let a "no prescription found" result be explained, i.e. whether the target is too high
    to reach or falls in a very sparse region. n is the number of candidate prescriptions that pass
    all rules.
    """
    n: int
    min: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float
    max: float


class RecommendResponse(BaseModel):
    request_summary: dict
    ktv_model_version: str
    uf_model_version: str
    n_sampled: int
    n_in_target: int
    ktv_achievable: Optional[KtvAchievable] = None
    recommendations: list[Recommendation]


class FeasibleRangeRequest(BaseModel):
    """Input for /api/feasible-range: only the fields needed to compute features; target_ktv is not required."""
    pd_type: PDType = "CAPD"
    has_prev: bool = False

    patient: Patient

    ktv_tolerance: float = Field(KTV_TOLERANCE, ge=0.0, le=1.0)
    num_samples: int = Field(FEASIBLE_NUM_SAMPLES, ge=MIN_NUM_SAMPLES, le=MAX_NUM_SAMPLES)
    seed: Optional[int] = DEFAULT_SEED

    prev: Optional[PrevPrescription] = None

    @model_validator(mode="after")
    def _check_prev(self) -> "FeasibleRangeRequest":
        if self.has_prev and self.prev is None:
            raise ValueError("has_prev=true but the prev object is missing")
        return self


class ExplainRequest(BaseModel):
    """Input for /api/explain: patient + one prescription (daily total volume in mL and total dwell in h per concentration)."""
    pd_type: PDType = "CAPD"
    has_prev: bool = False

    patient: Patient
    prev: Optional[PrevPrescription] = None

    vols: dict[str, float]    # {"1.5": 6000, "2.5": 4000, ...}
    times: dict[str, float]   # {"1.5": 12.0, ...}
    # Fill volume per bag and number of exchanges (optional). If given, the icodextrin what-if is a one-for-one bag swap
    fills: dict[str, float] = {}
    exchanges: dict[str, int] = {}

    @model_validator(mode="after")
    def _check(self) -> "ExplainRequest":
        if self.has_prev and self.prev is None:
            raise ValueError("has_prev=true but the prev object is missing")
        if sum(float(v or 0) for v in self.vols.values()) <= 0:
            raise ValueError("Prescription total volume is 0")
        return self


class FeasiblePoint(BaseModel):
    """Feasibility at one target Kt/V."""
    ktv: float
    n_candidates: int   # candidate prescriptions within [ktv, ktv+tolerance] (including near-duplicates)
    n_distinct: int     # count after removing near-duplicates = how many can actually be shown to the user
    n_combos: int       # number of distinct feasible concentration combinations


class FeasibleLimits(BaseModel):
    """Prescription limits in effect when this feasible range was computed (used by the frontend to explain why a target is unreachable).

    Included in the response rather than hard-coded in the frontend, so the UI text follows changes to config.py.
    """
    max_vol_total_ml: int
    max_total_exchanges: int
    max_time_total_hr: float


class FeasibleRangeResponse(BaseModel):
    ktv_model_version: str
    n_candidates: int
    tolerance: float
    sparse_n: int           # n_distinct below this value counts as "few options"
    limits: FeasibleLimits
    achievable: Optional[KtvAchievable] = None
    points: list[FeasiblePoint]


class HealthResponse(BaseModel):
    status: str
    loaded_models: list[str]
