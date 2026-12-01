"""Lazy-load pickle models and provide predict helpers.

Model files (the final models of this study):
    Kt/V without prior → {PD}_ktv_without_prior.pkl   with prior → {PD}_ktv_with_prior.pkl
    UF   without prior → {PD}_uf_without_prior.pkl    with prior → {PD}_uf_with_prior.pkl

The Kt/V prescription features are 5 reparameterized variables (see recommend._build_feature_frame),
with monotone increasing constraints on total_vol_per_TBW / glucose_conc_wmean.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR

log = logging.getLogger(__name__)

VERSIONS: tuple[str, str] = ("without_prior", "with_prior")


def ktv_version(has_prev: bool) -> str:
    """The model version is determined solely by whether a prior prescription is available."""
    return "with_prior" if has_prev else "without_prior"


def uf_version(has_prev: bool) -> str:
    return "with_prior" if has_prev else "without_prior"


def _ktv_path(pd_type: str, version: str) -> str:
    return str(MODEL_DIR / f"{pd_type}_ktv_{version}.pkl")


def _uf_path(pd_type: str, version: str) -> str:
    return str(MODEL_DIR / f"{pd_type}_uf_{version}.pkl")


@lru_cache(maxsize=32)
def load_ktv_model(pd_type: str, version: str) -> dict[str, Any]:
    path = _ktv_path(pd_type, version)
    log.info("loading ktv model %s", path)
    return joblib.load(path)


@lru_cache(maxsize=32)
def load_uf_model(pd_type: str, version: str) -> dict[str, Any]:
    path = _uf_path(pd_type, version)
    log.info("loading uf model %s", path)
    return joblib.load(path)


# These tree models were trained on raw (not imputed/scaled) features.
TREE_RAW_MODELS = {"XGBRegressor", "LGBMRegressor", "CatBoostRegressor"}


def _infer_use_scaled(model: Any, bundle: dict[str, Any], key: str) -> bool:
    """Read the bundle's use_scaled flag; if absent, infer it from the model type."""
    if key in bundle:
        return bool(bundle[key])
    return type(model).__name__ not in TREE_RAW_MODELS


def _apply_transform(part: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """imputer -> (optional scaler) -> ndarray ready for predict."""
    cols = part["feature_cols"]
    X = X[cols].copy()
    Xa = part["imputer"].transform(X)
    scaler = part.get("scaler")
    use_scaled = part.get("use_scaled", True)
    if scaler is not None and use_scaled:
        Xa = scaler.transform(Xa)
    return Xa


def predict_ktv(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Return Kt/V predictions (already exp-restored). X has all needed cols."""
    part = {
        "feature_cols": bundle["feature_cols"],
        "imputer": bundle["imputer"],
        "scaler": bundle.get("scaler"),
        "use_scaled": _infer_use_scaled(bundle["model"], bundle, "use_scaled"),
    }
    return np.exp(bundle["model"].predict(_apply_transform(part, X)))


def predict_uf(bundle: dict[str, Any], X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return dict with keys q10/q50/q90 (ml)."""
    return {q: np.asarray(bundle[q]["model"].predict(_apply_transform(bundle[q], X)))
            for q in ("q10", "q50", "q90")}


def list_available_models() -> list[str]:
    return sorted(p.name for p in MODEL_DIR.glob("*.pkl"))
