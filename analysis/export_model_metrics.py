"""
Evaluate the final models (model/article_final/) and write model_info.json, the
performance summary shown in the web tool.

Contents
--------
* Kt/V: MAE / RMSE / R2 on the held-out test set, for each modality and cohort
* Kt/V error curve (sliding window over predicted Kt/V, bootstrap CI)
* UF: coverage of the q10-q90 interval (share of observed avg_UF inside it) and interval width
* Dataset / split / generation time and caveats (Chinese and English)

    python export_model_metrics.py               # writes model/article_final/model_info.json
    python export_model_metrics.py --also-web    # also copies it to app/backend/model/
"""
from __future__ import annotations

import argparse
import json
import shutil
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import to_spec
from data import ROOT, add_data_argument, load_and_prepare, load_records, metrics, use_records

warnings.filterwarnings("ignore")

WEB_MODEL_DIR = Path(__file__).resolve().parent.parent / "app" / "backend" / "model"

# ── Model sets: version -> (X test-set key, y test-set key) ─────────────────
EXPERIMENTS = {
    "article_final": {
        "model_dir": ROOT / "model" / "article_final",
        "ktv_sets": {
            "without_prior": ("X_test_raw", "y_test"),
            "with_prior":    ("X_test_prior",    "y_test_prior"),
        },
        "uf_sets": {"without_prior": "X_test_raw", "with_prior": "X_test_prior"},
        # previous-prescription volumes divided by TBW (features prev_*_vol_per_TBW)
        "uf_prev_per_tbw": True,
    },
}

# Labels shown on the web tool's model card
VERSION_LABEL_EN = {
    "without_prior": "Without prior prescription",
    "with_prior": "With prior prescription",
}
VERSION_LABEL = {
    "without_prior": "無前次處方",
    "with_prior": "有前次處方",
}


def predict_ktv(b: dict, X: pd.DataFrame) -> np.ndarray:
    """Kt/V prediction from a saved bundle (same logic as the web tool; follows use_scaled)."""
    tree_raw = {"XGBRegressor", "LGBMRegressor", "CatBoostRegressor"}

    def scaled(model, bundle, key):
        if key in bundle and bundle[key] is not None:
            return bool(bundle[key])
        return type(model).__name__ not in tree_raw

    Xa = b["imputer"].transform(X[list(b["feature_cols"])])
    if b.get("scaler") is not None and scaled(b["model"], b, "use_scaled"):
        Xa = b["scaler"].transform(Xa)
    return np.exp(b["model"].predict(Xa))


def predict_uf(b: dict, X: pd.DataFrame) -> dict[str, np.ndarray]:
    """q10 / q50 / q90 UF predictions from a saved UF bundle."""
    out = {}
    for q in ("q10", "q50", "q90"):
        st = b[q]
        Xa = st["imputer"].transform(X[list(st["feature_cols"])])
        if st.get("scaler") is not None and st.get("use_scaled", True):
            Xa = st["scaler"].transform(Xa)
        out[q] = np.asarray(st["model"].predict(Xa))
    return out


def error_curve(y_true: np.ndarray, y_pred: np.ndarray,
                lo: float = 0.8, hi: float = 2.2, step: float = 0.05,
                half_window: float = 0.15, n_boot: int = 2000) -> list[dict]:
    """Sliding-window prediction error curve (by predicted Kt/V) for the target-Kt/V slider.

    A sliding window with bootstrap CIs is used instead of fixed bins because fixed bins
    with few records can be dominated by a single large error; sparse regions then show
    up as wide confidence intervals.
    """
    ae = np.abs(np.asarray(y_true).ravel() - np.asarray(y_pred).ravel())
    pred = np.asarray(y_pred).ravel()
    rng = np.random.default_rng(0)
    out = []
    for x in np.arange(lo, hi + 1e-9, step):
        m = (pred >= x - half_window) & (pred <= x + half_window)
        n = int(m.sum())
        if n == 0:
            out.append({"ktv": round(float(x), 2), "n": 0,
                        "mae": None, "ci": None, "median_ae": None})
            continue
        v = ae[m]
        if n >= 3:
            boot = [float(np.mean(rng.choice(v, n, replace=True))) for _ in range(n_boot)]
            ci = [round(float(np.percentile(boot, 2.5)), 3),
                  round(float(np.percentile(boot, 97.5)), 3)]
        else:
            ci = None
        out.append({
            "ktv": round(float(x), 2), "n": n,
            "mae": round(float(v.mean()), 3),
            "median_ae": round(float(np.median(v)), 3),
            "ci": ci,
        })
    return out


def algo_name(b: dict) -> str:
    return type(b["model"]).__name__


def load_uf_targets(pd_type: str) -> pd.Series:
    """avg_UF, indexed like the X returned by load_and_prepare."""
    df = load_records()
    return df.loc[df["modality"] == pd_type, "avg_UF"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--also-web", action="store_true", help="also copy to the web tool backend/model/")
    ap.add_argument("--exp", choices=sorted(EXPERIMENTS), default="article_final")
    add_data_argument(ap)
    args = ap.parse_args()
    if args.also_web and args.data is not None:
        ap.error("--also-web is only allowed with the study data (data/records.csv), not with sample data")
    use_records(args.data)
    exp = EXPERIMENTS[args.exp]
    model_dir = exp["model_dir"]

    ktv_rows, uf_rows = [], []
    curves: dict[str, list[dict]] = {}


    n_capd = None
    for pd_type in ("CAPD", "APD"):
        D = load_and_prepare(pd_type, prev_per_tbw=True)
        if pd_type == "CAPD":
            n_capd = len(D["X_train_raw"]) + len(D["X_test_raw"])

        sets = exp["ktv_sets"]
        for v, (xk, yk) in sets.items():
            p = model_dir / f"{pd_type}_ktv_{v}.pkl"
            if not p.exists():
                continue
            b = joblib.load(p)
            assert b.get("prev_per_tbw", False), p
            Xte, yte = D[xk], D[yk]
            pred = predict_ktv(b, to_spec(Xte, pd_type, b.get("feature_spec", "per_conc")))
            m = metrics(yte, pred)
            curves[f"{pd_type}_{v}"] = error_curve(np.asarray(yte).ravel(), pred)
            ktv_rows.append({
                "pd_type": pd_type, "version": v,
                "label": VERSION_LABEL.get(v, v),
                "label_en": VERSION_LABEL_EN.get(v, v),
                "algorithm": algo_name(b),
                "n_test": int(len(Xte)),
                "mae": round(m["MAE"], 4),
                "rmse": round(m["RMSE"], 4),
                "r2": round(m["R2"], 4),
            })

        # ── UF: q10~q90 interval coverage ──────────────────────────────────────
        avg_uf_all = load_uf_targets(pd_type)
        for v, xk in exp["uf_sets"].items():
            p = model_dir / f"{pd_type}_uf_{v}.pkl"
            if not p.exists():
                continue
            ub = joblib.load(p)
            assert all(ub[q].get("prev_per_tbw", exp["uf_prev_per_tbw"]) for q in ("q10", "q50", "q90")), p
            Xte = D[xk]
            y = avg_uf_all.reindex(Xte.index)
            ok = y.notna()
            if ok.sum() == 0:
                continue
            Xv, yv = Xte[ok], y[ok].to_numpy()
            q = predict_uf(joblib.load(p), Xv)
            inside = (yv >= q["q10"]) & (yv <= q["q90"])
            uf_rows.append({
                "pd_type": pd_type, "version": v,
                "n_test": int(ok.sum()),
                "coverage_q10_q90": round(float(inside.mean()), 4),
                "median_interval_ml": round(float(np.median(q["q90"] - q["q10"])), 1),
                "median_abs_err_q50_ml": round(float(np.median(np.abs(yv - q["q50"]))), 1),
            })

    info = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "split": "Patient-level split (GroupShuffleSplit by patient), test_size=0.3, random_state=142",
        "notes_on_split": "同一位病人的所有紀錄只會出現在 train 或 test 其中一邊，不會洩漏",
        "ktv": ktv_rows,
        "ktv_error_curve": curves,
        "ktv_error_curve_note": (
            "滑動視窗 ±0.15、依『預測 Kt/V』分段的平均絕對誤差與 95% bootstrap CI。"
            "CI 很寬代表該區段訓練樣本稀疏、無法判定準確度。"
        ),
        "uf": uf_rows,
        "notes_on_split_en": "All records of a patient are in either train or test, never both (no leakage).",
        "caveats": build_caveats(ktv_rows, n_capd),
    }

    out = model_dir / "model_info.json"
    out.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    if args.also_web:
        WEB_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(out, WEB_MODEL_DIR / "model_info.json")
        print(f"copied to {WEB_MODEL_DIR / 'model_info.json'}")

    print()
    print(pd.DataFrame(ktv_rows).to_string(index=False))
    print()
    print(pd.DataFrame(uf_rows).to_string(index=False))



# ════════════════════════════════════════════════════════════════════════════
# Caveats shown in the web tool. Performance numbers are filled in from the metrics
# computed above, so they always match the evaluated models.
# ════════════════════════════════════════════════════════════════════════════
def _range_text(vals, fmt="{:.2f}"):
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"{lo}–{hi}"


def build_caveats(ktv_rows: list[dict], n_capd: int | None) -> dict:
    """Caveat texts (zh / en); performance numbers are taken from ktv_rows."""
    r = {(x["pd_type"], x["version"]): x for x in ktv_rows}
    capd = [r[k] for k in (("CAPD", "without_prior"), ("CAPD", "with_prior")) if k in r]
    apd = [r[k] for k in (("APD", "without_prior"), ("APD", "with_prior")) if k in r]
    algo = " / ".join(sorted({x["algorithm"].replace("Regressor", "") for x in capd}))

    perf_zh, perf_en = [], []
    for x in capd:
        without = x["version"] == "without_prior"
        perf_zh.append(f"{'無前次資料時' if without else '有前次資料時'} "
                       f"R² ≈ {x['r2']:.2f}、MAE ≈ {x['mae']:.2f}")
        perf_en.append(f"{'without prior data' if without else 'with prior data'} "
                       f"R² ≈ {x['r2']:.2f}, MAE ≈ {x['mae']:.2f}")
    r2_pct = _range_text([x["r2"] * 100 for x in capd], "{:.0f}") if capd else "?"
    err_pct = _range_text([x["mae"] / 1.7 * 100 for x in capd], "{:.0f}") if capd else "?"
    apd_r2 = _range_text([x["r2"] for x in apd]) if apd else "?"
    n_zh = f"（CAPD {n_capd:,} 筆處方）" if n_capd else ""
    n_en = f" ({n_capd:,} CAPD prescriptions)" if n_capd else ""

    return {
        "zh": [
            "本系統僅供研究使用（Research use only），非醫療器材，不可取代臨床判斷。所有處方建議都必須由醫師評估後才可使用。",
            f"使用本研究的模型（{algo}）：{'；'.join(perf_zh)}（CAPD held-out test set）。"
            f"模型約可解釋 {r2_pct}% 的 Kt/V 變異，典型誤差約為目標值 1.7 的 {err_pct}%。",
            "模型預測的是「腹膜 Kt/V」。畫面上的總 Kt/V 是目標腹膜 Kt/V 加上輸入的殘餘腎 Kt/V，用來對照充分性門檻。",
            "殘餘腎 Kt/V 不是模型的輸入特徵，只用來計算總 Kt/V，不影響推薦的處方。",
            "處方以 5 個變數輸入模型：總量/TBW、icodextrin（7.5%）體積占比、葡萄糖加權濃度、總停留時間、icodextrin 停留時間；有前次資料時前次處方也用同樣 5 個變數（體積同樣除以 TBW）。",
            f"模型對「總量/TBW」與「葡萄糖加權濃度」加了單調遞增約束：加大總量或提高葡萄糖濃度，預測 Kt/V 不會下降。但因為 Kt/V 主要由總量決定，總量相同的不同配方預測值本來就很接近，個別處方之間 0.0X 等級的差距不具意義。",
            "UF 顯示的是 q10~q90 預測區間，代表「約八成的實際值會落在此範圍」，不是保證範圍，也不是單點預測。",
            f"本版僅開放 CAPD。APD 模型預測力不足（test set R² ≈ {apd_r2}），暫不提供。",
            "推薦處方是以 Monte Carlo 隨機採樣產生，每次送出的結果可能略有不同；可用的體積與停留時間候選值受訓練資料分佈限制。",
            f"訓練資料為單中心回溯性資料{n_zh}，套用於其他醫療院所或族群時效能可能下降。",
            "推薦結果只保證符合系統內建的採樣規則與模型預測區間，不保證個別病患的臨床適用性與安全性（如腹膜炎風險、葡萄糖負荷、腹壓耐受度等皆未納入）。",
        ],
        "en": [
            "Research use only; not a medical device. It does not replace clinical judgement; every suggested prescription must be reviewed by a physician.",
            f"Uses the models from this study ({algo}): {'; '.join(perf_en)} (CAPD held-out test set). "
            f"The model explains roughly {r2_pct}% of the variance in Kt/V; typical error is about {err_pct}% of a 1.7 target.",
            "The models predict peritoneal Kt/V only. The total Kt/V shown is the target peritoneal Kt/V plus the residual renal Kt/V entered, for comparison with adequacy targets.",
            "Residual renal Kt/V is not a model input; it is used only to compute total Kt/V and does not affect the recommended prescriptions.",
            "Prescriptions enter the model as 5 variables: total volume/TBW, icodextrin (7.5%) volume share, volume-weighted glucose concentration, total dwell and icodextrin dwell. With prior data, the prior prescription is encoded the same way (volume also divided by TBW).",
            f"Total volume/TBW and weighted glucose concentration are constrained to be monotonically increasing: more volume or a higher glucose concentration never lowers predicted Kt/V. Because Kt/V is driven mainly by total volume, regimens with the same total volume still predict very similar Kt/V, so differences of a few hundredths between candidates are not meaningful.",
            "UF is shown as a q10–q90 prediction interval — roughly 80% of actual values fall inside it. It is neither a guarantee nor a point estimate.",
            f"This release covers CAPD only. APD models are withheld due to unsatisfactory predictive performance (test-set R² ≈ {apd_r2}).",
            "Recommendations come from Monte Carlo sampling, so repeated submissions may differ slightly. Candidate volumes and dwell times are bounded by the training distribution.",
            f"Training data is single-centre and retrospective{n_en}; performance may degrade in other centres or populations.",
            "Results satisfy the built-in sampling rules and the model's predicted range only. Clinical suitability and safety for an individual patient (peritonitis risk, glucose load, intra-abdominal pressure tolerance, etc.) are not modelled.",
        ],
    }


if __name__ == "__main__":
    main()
