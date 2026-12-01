"""
Model utilities used by article_final.py.

  * make_model            tree-based candidates (XGBoost, LightGBM, CatBoost,
                          HistGradientBoosting) with fixed hyper-parameters
                          (1000 iterations, depth 5, learning rate 0.01) and monotone constraints
  * Prep                  median imputation (+ standardisation for linear models)
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_EST = 1000


def make_model(name: str, cst: list[int]):
    """Tree-based candidate with fixed hyper-parameters and monotone constraints `cst`
    (1 = non-decreasing, 0 = unconstrained), in column order."""
    if name == "XGBoost":
        return xgb.XGBRegressor(n_estimators=N_EST, max_depth=5, learning_rate=0.01,
                                objective="reg:squarederror", subsample=0.8,
                                random_state=42, n_jobs=-1,
                                monotone_constraints=tuple(cst))
    if name == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=N_EST, max_depth=5, learning_rate=0.01,
                                 random_state=42, verbose=-1,
                                 monotone_constraints=list(cst),
                                 monotone_constraints_method="advanced")
    if name == "CatBoost":
        kw = {"monotone_constraints": list(cst)} if any(cst) else {}
        return CatBoostRegressor(iterations=N_EST, depth=5, learning_rate=0.01,
                                 loss_function="RMSE", random_seed=42, verbose=0,
                                 thread_count=-1, allow_writing_files=False, **kw)
    if name == "HistGB":
        return HistGradientBoostingRegressor(max_iter=N_EST, max_depth=5,
                                             learning_rate=0.01, random_state=42,
                                             early_stopping=False,
                                             monotonic_cst=list(cst))
    raise ValueError(name)


class Prep:
    """Median imputer always; StandardScaler applied only when scaled=True (linear models).
    Asserts the column count is unchanged so constraints stay aligned with columns."""

    def __init__(self, scaled: bool):
        self.scaled = scaled

    def fit(self, X: np.ndarray):
        self.imp = SimpleImputer(strategy="median").fit(X)
        Xi = self.imp.transform(X)
        assert Xi.shape[1] == X.shape[1], "imputer dropped an all-NaN column; constraints would be misaligned"
        self.sc = StandardScaler().fit(Xi)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xi = self.imp.transform(X)
        return self.sc.transform(Xi) if self.scaled else Xi
