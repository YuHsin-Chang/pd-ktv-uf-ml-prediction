"""
Predictor specification and monotone constraints.

  * to_spec  maps per-concentration prescription columns
    (volume / TBW and dwell time for 1.5 %, 2.5 %, 4.25 % glucose and 7.5 % icodextrin)
    to the 5 re-parameterised prescription variables
  * build_constraints  monotone-constraint vector built by column name
  * BoundedRidge, SignConstrainedLinear  linear models with sign constraints on
    selected coefficients (exported as plain sklearn LinearRegression)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.base import BaseEstimator, RegressorMixin

CONCS = ("1.5", "2.5", "4.25", "7.5")
GLUCOSE_CONCS = ("1.5", "2.5", "4.25")       # 7.5% icodextrin acts differently; not included in the weighted concentration
ICO = "7.5"

REPARAM_PRESC = ["total_vol_per_TBW", "icodextrin_vol_share", "glucose_conc_wmean",
                 "total_staytime", "icodextrin_staytime"]


def per_conc_presc(pd_type: str) -> list[str]:
    p = pd_type.lower()
    return ([f"{p}_{c}_staytime" for c in CONCS]
            + [f"{p}_{c}_vol_per_TBW" for c in CONCS])


def mono_increasing(pd_type: str, spec: str) -> list[str]:
    p = pd_type.lower()
    if spec == "per_conc":
        return [f"{p}_{c}_vol_per_TBW" for c in CONCS]
    return ["total_vol_per_TBW", "glucose_conc_wmean"]


# ════════════════════════════════════════════════════════════════════════════
# Feature transformation
# ════════════════════════════════════════════════════════════════════════════
def reparam_block(vpt: dict[str, np.ndarray], st: dict[str, np.ndarray]) -> pd.DataFrame:
    """vpt: {conc: vol/TBW}; st: {conc: staytime(hr)}. Returns the 5 re-parameterised columns.

    Ratio features can be computed from vol/TBW directly (TBW cancels in numerator and denominator).
    Edge cases:
      * total volume 0 -> already excluded in preprocessing; still set explicitly to 0 here so NaN does not propagate
      * total glucose volume 0 (icodextrin only) -> glucose_conc_wmean = 0.0
    """
    total = sum(np.asarray(vpt[c], float) for c in CONCS)
    gl = sum(np.asarray(vpt[c], float) for c in GLUCOSE_CONCS)
    gl_w = sum(float(c) * np.asarray(vpt[c], float) for c in GLUCOSE_CONCS)
    ico = np.asarray(vpt[ICO], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ico_share = np.where(total > 0, ico / np.where(total > 0, total, 1.0), 0.0)
        wmean = np.where(gl > 0, gl_w / np.where(gl > 0, gl, 1.0), 0.0)
    return pd.DataFrame({
        "total_vol_per_TBW": total,
        "icodextrin_vol_share": ico_share,
        "glucose_conc_wmean": wmean,
        "total_staytime": sum(np.asarray(st[c], float) for c in CONCS),
        "icodextrin_staytime": np.asarray(st[ICO], float),
    })


def to_spec(X: pd.DataFrame, pd_type: str, spec: str) -> pd.DataFrame:
    """Convert the per_conc feature table from load_and_prepare to the given spec.

    Non-prescription columns (body, PET_encoded, prev_*) are kept as is, in the same order;
    with reparam, the 8 prescription columns are replaced by 5 new columns (appended at the end).
    Pure within-row arithmetic, no statistics involved -> calling it on train / test separately cannot leak.
    """
    if spec == "per_conc":
        return X.copy()
    p = pd_type.lower()
    if spec not in ("reparam", "reparam_prev"):
        raise ValueError(spec)
    old = per_conc_presc(pd_type)
    vpt = {c: X[f"{p}_{c}_vol_per_TBW"].fillna(0).to_numpy() for c in CONCS}
    st = {c: X[f"{p}_{c}_staytime"].fillna(0).to_numpy() for c in CONCS}
    blk = reparam_block(vpt, st)
    blk.index = X.index
    out = pd.concat([X.drop(columns=old), blk], axis=1)
    if spec == "reparam_prev":
        # previous prescription expressed with the same 5 variables (prefix prev_); only when
        # previous-prescription columns are present (with-prior cohort)
        pv = {c: f"prev_{p}_{c}_vol_per_TBW" for c in CONCS}
        ps = {c: f"prev_{p}_{c}_staytime" for c in CONCS}
        if all(v in X.columns for v in pv.values()):
            pblk = reparam_block({c: X[pv[c]].fillna(0).to_numpy() for c in CONCS},
                                 {c: X[ps[c]].fillna(0).to_numpy() for c in CONCS})
            pblk.columns = [f"prev_{c}" for c in pblk.columns]
            pblk.index = X.index
            out = pd.concat([out.drop(columns=list(pv.values()) + list(ps.values())), pblk], axis=1)
    return out


def build_constraints(columns: list[str], pd_type: str, spec: str,
                      constrained: bool, tag: str = "", verbose: bool = True):
    """Return (cst list[int], hit list[str]); all 0 when constrained=False."""
    columns = list(columns)
    if not constrained:
        return [0] * len(columns), []
    want = mono_increasing(pd_type, spec)
    cst = [1 if c in want else 0 for c in columns]
    hit = [c for c in want if c in columns]
    if verbose:
        print(f"[monotone] {tag} spec={spec} actually constrained {len(hit)}/{len(want)}: {hit}")
    assert sum(cst) == len(hit)
    return cst, hit


# ════════════════════════════════════════════════════════════════════════════
# Linear models with per-coefficient lower bounds
# ════════════════════════════════════════════════════════════════════════════
class BoundedRidge(BaseEstimator, RegressorMixin):
    """min ||y - Xb - b0||² + alpha·||b||², subject to b_j >= 0 (where cst[j]==1).

    * The intercept is unpenalised and unbounded -> centre, solve, then restore the intercept (still exact for the bounded problem,
      because the optimal intercept equals mean(y) - mean(X)·b for any b).
    * L2 is added to lsq_linear via the augmented matrix [X; sqrt(alpha)·I].
    * cst all 0 -> bounds = ±inf (unconstrained least squares).
    """

    def __init__(self, alpha: float = 0.0, cst=None):
        self.alpha = alpha
        self.cst = cst

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        n, k = X.shape
        cst = np.zeros(k, int) if self.cst is None else np.asarray(self.cst, int)
        assert len(cst) == k, f"cst length {len(cst)} != number of features {k}"
        xm, ym = X.mean(0), y.mean()
        Xc, yc = X - xm, y - ym
        if self.alpha > 0:
            Xc = np.vstack([Xc, np.sqrt(self.alpha) * np.eye(k)])
            yc = np.concatenate([yc, np.zeros(k)])
        lo = np.where(cst == 1, 0.0, -np.inf)
        hi = np.full(k, np.inf)
        if np.isinf(lo).all():
            b = np.linalg.lstsq(Xc, yc, rcond=None)[0]
        else:
            b = lsq_linear(Xc, yc, bounds=(lo, hi), method="trf",
                           lsmr_tol="auto", max_iter=5000).x
        self.coef_ = b
        self.intercept_ = float(ym - xm @ b)
        self.n_features_in_ = k
        # constrained coefficients at the bound (exactly 0)
        self.at_bound_ = [int(j) for j in np.where((cst == 1) & (b <= 1e-12))[0]]
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def to_sklearn(self):
        return _as_linear_regression(self.coef_, self.intercept_)


class SignConstrainedLinear(BaseEstimator, RegressorMixin):
    """Lasso / ElasticNet with coefficients >= 0 where cst[j]==1 and unconstrained sign elsewhere.

    sklearn's positive=True can only make *all* coefficients non-negative, so each unconstrained feature is split into x and −x
    (two columns), everything is fitted with positive=True, and finally b = b⁺ − b⁻. At the optimum at most one of b⁺, b⁻ of a feature is
    non-zero (subtracting min(b⁺, b⁻) from both leaves the fit unchanged and only lowers the L1 / L2 penalty), so this is equivalent to the original problem.
    """

    def __init__(self, kind: str = "lasso", alpha: float = 0.01, l1_ratio: float = 0.5,
                 cst=None, max_iter: int = 10000):
        self.kind = kind
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.cst = cst
        self.max_iter = max_iter

    def fit(self, X, y):
        from sklearn.linear_model import ElasticNet, Lasso
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        k = X.shape[1]
        cst = np.zeros(k, int) if self.cst is None else np.asarray(self.cst, int)
        assert len(cst) == k, f"cst length {len(cst)} != number of features {k}"
        free = np.where(cst == 0)[0]
        Xa = np.hstack([X, -X[:, free]])
        if self.kind == "lasso":
            m = Lasso(alpha=self.alpha, positive=True, max_iter=self.max_iter)
        elif self.kind == "enet":
            m = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, positive=True,
                           max_iter=self.max_iter)
        else:
            raise ValueError(self.kind)
        m.fit(Xa, y)
        b = m.coef_[:k].copy()
        b[free] -= m.coef_[k:]
        self.coef_ = b
        self.intercept_ = float(m.intercept_)
        self.n_features_in_ = k
        self.at_bound_ = [int(j) for j in np.where((cst == 1) & (b <= 1e-12))[0]]
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def to_sklearn(self):
        return _as_linear_regression(self.coef_, self.intercept_)


def _as_linear_regression(coef, intercept):
    """Convert to a plain sklearn LinearRegression so the pkl does not depend on this module (the web tool can load it directly)."""
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression()
    lr.coef_ = np.asarray(coef, float)
    lr.intercept_ = float(intercept)
    lr.n_features_in_ = len(lr.coef_)
    return lr
