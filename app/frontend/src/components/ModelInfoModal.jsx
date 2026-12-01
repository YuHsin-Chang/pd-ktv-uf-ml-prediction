import React, { useEffect } from "react";
import { CHANGELOG } from "../version";

/** Software Info: an explanation for users, not a paper.
 *
 *  The main view shows only what users need: what the tool does, how accurate it is, what to watch out for,
 *  and which data the model uses. The full performance table and SHAP plots are under "Advanced", collapsed by default.
 *  Research details such as monotonicity checks, UF calibration and data splits are not shown here (see model_info.json and the paper).
 */
function KtvTable({ rows, lang }) {
  const zh = lang === "zh";
  const label = (v) => ({
    without_prior: zh ? "無前次處方" : "Without prior prescription",
    with_prior: zh ? "有前次處方" : "With prior prescription",
  }[v] || v);
  return (
    <table className="mi-table">
      <thead>
        <tr>
          <th>{zh ? "情況" : "Case"}</th>
          <th className="right">{zh ? "平均誤差 (MAE)" : "Mean error (MAE)"}</th>
          <th className="right">R²</th>
          <th className="right">{zh ? "測試筆數" : "Test n"}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.version}>
            <td>{label(r.version)}</td>
            <td className="right mono">±{r.mae.toFixed(2)}</td>
            <td className="right mono">{r.r2.toFixed(2)}</td>
            <td className="right mono">{r.n_test}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function ModelInfoModal({ open, onClose, info, lang = "zh" }) {
  useEffect(() => {
    if (!open) return;
    const h = (e) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [open, onClose]);

  if (!open) return null;

  const zh = lang === "zh";
  const capd = (info?.ktv || []).filter((r) => r.pd_type === "CAPD");
  const mae = (v) => capd.find((r) => r.version === v)?.mae;
  const maeNo = mae("without_prior"), maePrev = mae("with_prior");
  const fmt = (x) => (x == null ? "—" : `±${x.toFixed(2)}`);

  const CAUTIONS = zh ? [
    "預測的是「腹膜 Kt/V」。指引的 1.7 是總 Kt/V（腹膜 + 殘餘腎），系統會幫你加總顯示。",
    "推薦處方之間 0.0X 的 Kt/V 差距沒有意義，請依臨床考量選擇。",
    "UF 顯示的是一個範圍（約八成的實際值會落在其中），不是保證值。",
    "目前只開放 CAPD；APD 的訓練資料較少、預測力不足，暫不提供。",
    "腹膜炎風險、葡萄糖負荷、腹壓耐受度等臨床因素沒有納入，請自行評估。",
  ] : [
    "It predicts peritoneal Kt/V. The guideline target of 1.7 is total Kt/V (peritoneal + residual); the system adds them up for you.",
    "Differences of a few hundredths in Kt/V between candidates are not meaningful; choose on clinical grounds.",
    "UF is shown as a range (about 80% of actual values fall inside), not a guaranteed value.",
    "Only CAPD is available; APD is withheld because of limited training data and unsatisfactory model fit.",
    "Peritonitis risk, glucose load, intra-abdominal pressure tolerance and other clinical factors are not modelled.",
  ];

  return (
    <div className="log-overlay" onClick={onClose}>
      <div className="log-modal mi-modal" onClick={(e) => e.stopPropagation()}>
        <div className="log-header">
          <span>{zh ? "軟體資訊" : "Software Info"}</span>
          <button type="button" className="log-close" onClick={onClose} aria-label="close">×</button>
        </div>

        <div className="mi-body">
          {/* Version info: current version + what changed in it; earlier versions are collapsed below */}
          <div className="mi-version">
            <div className="mi-version-head">
              <span className="mi-version-num">v{CHANGELOG[0].version}</span>
              <span className="mi-version-date">{CHANGELOG[0].date}</span>
              <span className={`mi-version-tag ${CHANGELOG[0].stage === "test" ? "test" : ""}`}>
                {CHANGELOG[0].stage === "test"
                  ? (zh ? "測試版" : "Test version")
                  : (zh ? "目前版本" : "Current version")}
              </span>
            </div>
            <div className="mi-version-label">
              {CHANGELOG[0].stage === "test" ? (zh ? "版本說明" : "About this version") : (zh ? "本版更新" : "What's new")}
            </div>
            <ul className="mi-list">
              {CHANGELOG[0][zh ? "zh" : "en"].map((x, i) => <li key={i}>{x}</li>)}
            </ul>
            {CHANGELOG.length > 1 && (
              <details className="mi-version-old">
                <summary>{zh ? "先前版本" : "Earlier versions"}</summary>
                {CHANGELOG.slice(1).map((v) => (
                  <div key={v.version}>
                    <div className="mi-version-label">v{v.version} · {v.date}</div>
                    <ul className="mi-list">
                      {v[zh ? "zh" : "en"].map((x, i) => <li key={i}>{x}</li>)}
                    </ul>
                  </div>
                ))}
              </details>
            )}
          </div>

          <div className="mi-warn">
            {zh
              ? "⚠ 本系統僅供研究使用（Research use only），非醫療器材，不可取代臨床判斷。所有建議處方都必須經醫師評估。"
              : "⚠ Research use only; not a medical device. It does not replace clinical judgement; every suggested prescription must be reviewed by a physician."}
          </div>

          <div className="mi-section-title">{zh ? "適用對象" : "Intended patients"}</div>
          <ul className="mi-list">
            <li>{zh ? "亞洲成年 CAPD 病患（訓練資料來自單一醫院）" : "Asian adult CAPD patients (training data from a single centre)"}</li>
            <li>{zh ? "年齡 18–90 歲、身高 140–185 cm、體重 30–115 kg" : "Age 18–90 years, height 140–185 cm, weight 30–115 kg"}</li>
            <li>{zh ? "目標腹膜 Kt/V 1.3–2.1" : "Target peritoneal Kt/V 1.3–2.1"}</li>
          </ul>
          <p className="mi-p mi-sub">
            {zh
              ? "以上是訓練資料涵蓋的範圍，輸入欄位也只能選這個範圍內的值。用在其他族群（例如非亞洲人）或兒童時，預測可能不準。"
              : "These are the ranges covered by the training data, and the input fields are limited to them. Predictions may be inaccurate for other populations (e.g. non-Asian patients) or children."}
          </p>

          <div className="mi-section-title">{zh ? "這個工具做什麼" : "What this tool does"}</div>
          <p className="mi-p">
            {zh
              ? "輸入病患資料與目標腹膜 Kt/V，系統會產生多張可行的 CAPD 處方，並預測每張處方的 Kt/V 與超過濾量（UF）範圍。"
              : "Enter the patient's details and a target peritoneal Kt/V. The system generates several feasible CAPD prescriptions and predicts the Kt/V and ultrafiltration (UF) range for each."}
          </p>

          <div className="mi-section-title">{zh ? "準確度" : "Accuracy"}</div>
          <p className="mi-p">
            {zh
              ? <>預測 Kt/V 的典型誤差約 <b>{fmt(maeNo)}</b>（沒有前次處方）、<b>{fmt(maePrev)}</b>（有前次處方）。目標低於 1.3 時訓練資料太少、誤差明顯變大，因此不開放。目前目標的誤差大小會顯示在左側圖表與「預測誤差」格子裡。</>
              : <>Typical error of the predicted Kt/V is about <b>{fmt(maeNo)}</b> without a prior prescription and <b>{fmt(maePrev)}</b> with one. Targets below 1.3 have too little training data and are not available. The error at your current target is shown in the chart and the “Prediction error” box on the left.</>}
          </p>

          <div className="mi-section-title">{zh ? "使用時請注意" : "Please note"}</div>
          <ul className="mi-list">
            {CAUTIONS.map((c, i) => <li key={i}>{c}</li>)}
          </ul>

          <div className="mi-section-title">{zh ? "模型看哪些資料" : "What the model looks at"}</div>
          <ul className="mi-list">
            <li>{zh ? "病患：性別、年齡、身高、體重、PET 分類" : "Patient: sex, age, height, weight, PET category"}</li>
            <li>{zh ? "處方：總量（依體型換算）、葡萄糖濃度、停留時間、icodextrin 的用量與停留"
                    : "Prescription: total volume (scaled to body size), glucose concentration, dwell time, icodextrin amount and dwell"}</li>
            <li>{zh ? "有前次處方時，也會參考前次處方" : "If available, the prior prescription"}</li>
            <li>{zh ? "殘餘腎 Kt/V 不會進入模型，只用來計算總 Kt/V" : "Residual renal Kt/V is not a model input; it is only used for total Kt/V"}</li>
          </ul>
          <p className="mi-p mi-sub">
            {zh
              ? "總量越多、葡萄糖濃度越高，預測 Kt/V 只會持平或上升，不會反常下降。想知道某張處方為什麼是這個數字，請按結果表格每一列的「解釋」。"
              : "More volume or a higher glucose concentration never lowers the predicted Kt/V. To see why a prescription got its number, press “Explain” on that row of the results."}
          </p>

          {/* Advanced: collapsed by default */}
          <details className="mi-advanced">
            <summary>{zh ? "進階資訊（效能表與 SHAP 圖）" : "Advanced (performance table and SHAP plots)"}</summary>
            {capd.length > 0 && (
              <>
                <div className="mi-section-title">{zh ? "CAPD 預測效能（獨立測試資料）" : "CAPD performance (held-out test set)"}</div>
                <KtvTable rows={capd} lang={lang} />
                <div className="mi-hint">
                  {zh
                    ? "MAE = 平均絕對誤差（Kt/V 單位）；R² = 模型解釋的變異比例，1 為完美、0 等同於直接猜平均值。"
                    : "MAE = mean absolute error (Kt/V units); R² = share of variance explained, 1 is perfect and 0 equals guessing the mean."}
                </div>
              </>
            )}
            <div className="mi-section-title">{zh ? "SHAP 摘要圖" : "SHAP summary"}</div>
            <div className="mi-figs">
              {[
                ["without_prior", zh ? "無前次處方" : "Without prior prescription"],
                ["with_prior", zh ? "有前次處方" : "With prior prescription"],
              ].map(([v, cap]) => (
                <figure key={v} className="mi-fig">
                  <img src={`/explain/CAPD_SHAP_ktv_${v}.png`} alt={`SHAP ${cap}`} loading="lazy" />
                  <figcaption>{cap}</figcaption>
                </figure>
              ))}
            </div>
            <div className="mi-hint">
              {zh
                ? "每個點是一張處方；越往右代表該變數讓預測 Kt/V 越高；紅色代表變數值高、藍色代表低。變數由上到下依影響大小排列。"
                : "Each dot is one prescription; further right means the variable pushes predicted Kt/V up; red is a high value, blue a low one. Variables are ordered by impact."}
            </div>
          </details>
        </div>
      </div>
    </div>
  );
}
