import React, { useEffect, useState } from "react";

/** User guide: shown on first visit (after checking "Don't show again today", it is not shown again that day).
 *  It can be reopened at any time from the "?" button at the top left.
 *  The flag is stored only in this computer's browser (localStorage); if reading or writing fails, it is treated as unchecked. */
const KEY = "pd_guide_hidden_on";

export function todayStr() {
  const d = new Date();
  return `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`;
}

export function guideHiddenToday() {
  try { return localStorage.getItem(KEY) === todayStr(); } catch { return false; }
}

const STEPS = {
  zh: [
    ["1", "填寫病患資料", "左側輸入性別、年齡、身高、體重與 PET 分類。年齡、身高、體重可以直接打字，也可以按 ▾ 從清單選，數值會自動對到訓練資料範圍內最接近的值。殘餘腎 Kt/V 可不填，只用來計算總 Kt/V。"],
    ["2", "設定目標腹膜 Kt/V", "拖動滑桿。下方圖表：藍線是模型在該目標的預測誤差（越低越準）；底色是這位病患做不做得到 —— 綠色可做到、橘色選擇很少、灰色無法提供。"],
    ["3", "看兩個格子", "「預測誤差」是目前目標的誤差大小；「總 Kt/V」是腹膜目標加上殘餘腎功能，低於指引的 1.7 會提醒。"],
    ["4", "選推薦數量", "Candidate No. 選 3、5 或 7 張處方。"],
    ["5", "有前次處方時", "最下方「前次資料」選「有」，填入前次處方的各濃度體積與時間。有缺漏或不合理的格子會框紅，修正前無法送出。"],
    ["6", "計算推薦", "按左下角藍色按鈕。右側會列出推薦處方，可用上方按鈕依「最簡單、超標、體積、時間」排序。"],
    ["7", "看解釋", "每一列最右邊的「解釋」：左邊是把處方改一點 Kt/V 會怎麼變，右邊是這個數字由哪些因素組成。"],
  ],
  en: [
    ["1", "Enter the patient", "Fill in sex, age, height, weight and PET category on the left. Age, height and weight can be typed or picked with ▾; values snap to the nearest one within the training data. Residual Kt/V is optional and only used for total Kt/V."],
    ["2", "Set the target peritoneal Kt/V", "Drag the slider. In the chart, the blue line is the model's prediction error at each target (lower is better); the background shows whether this patient can reach it — green feasible, orange few options, grey not available."],
    ["3", "Check the two boxes", "“Prediction error” is the error at the current target; “Total Kt/V” adds residual renal function and warns if it is below the guideline 1.7."],
    ["4", "Choose how many", "Candidate No.: 3, 5 or 7 prescriptions."],
    ["5", "If there is a prior prescription", "Set “Previous Rx” at the bottom to Yes and enter the volume and dwell for each concentration. Missing or implausible fields turn red and block submission."],
    ["6", "Recommend", "Press the blue button at the bottom left. Results appear on the right and can be sorted by Simplest, Overshoot, Volume or Time."],
    ["7", "Explain", "“Explain” on each row shows how Kt/V changes if you adjust the prescription (left) and which factors make up the number (right)."],
  ],
};

const BUTTONS = {
  zh: [
    ["ⓘ 軟體資訊", "這個工具做什麼、準確度、使用注意事項"],
    ["?", "再次打開這份使用說明"],
    ["中 / EN", "切換中文或英文"],
    ["☾ / ☀", "切換深色或淺色畫面"],
    ["結果重現：固定 / 隨機", "固定：同樣輸入每次得到相同結果；隨機：每次重算會找到不同組合"],
    ["側欄右邊緣", "拖曳可調整左側欄寬度，雙擊還原"],
  ],
  en: [
    ["ⓘ Software Info", "What the tool does, accuracy and cautions"],
    ["?", "Open this guide again"],
    ["中 / EN", "Switch language"],
    ["☾ / ☀", "Switch dark or light theme"],
    ["Reproducibility: Fixed / Random", "Fixed gives the same result for the same input; Random explores different combinations each time"],
    ["Sidebar edge", "Drag to resize the left panel; double-click to reset"],
  ],
};

export default function GuideModal({ open, onClose, lang = "zh", onLang }) {
  const zh = lang === "zh";
  const [hideToday, setHideToday] = useState(false);

  useEffect(() => { if (open) setHideToday(guideHiddenToday()); }, [open]);

  const close = () => {
    try {
      if (hideToday) localStorage.setItem(KEY, todayStr());
      else localStorage.removeItem(KEY);
    } catch { /* If it cannot be saved, ignore it; the guide simply shows again tomorrow */ }
    onClose();
  };

  useEffect(() => {
    if (!open) return;
    const h = (e) => { if (e.key === "Escape") close(); };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  if (!open) return null;

  return (
    <div className="log-overlay" onClick={close}>
      <div className="log-modal guide-modal" onClick={(e) => e.stopPropagation()}>
        <div className="log-header">
          <span>{zh ? "使用說明" : "How to use"}</span>
          <span className="guide-head-right">
            {/* Language can be switched from the guide too (switches the whole site) */}
            {onLang && (
              <span className="lang-toggle">
                <button type="button" className={`lang-btn ${zh ? "active" : ""}`} onClick={() => onLang("zh")}>中</button>
                <button type="button" className={`lang-btn ${!zh ? "active" : ""}`} onClick={() => onLang("en")}>EN</button>
              </span>
            )}
            <button type="button" className="log-close" onClick={close} aria-label="close">×</button>
          </span>
        </div>

        <div className="guide-body">
          <div className="mi-warn">
            {zh
              ? "⚠ 本系統僅供研究使用（Research use only），非醫療器材，不可取代臨床判斷。所有建議處方都必須經醫師評估。"
              : "⚠ Research use only; not a medical device. It does not replace clinical judgement; every suggested prescription must be reviewed by a physician."}
          </div>
          <div className="guide-audience">
            {zh
              ? "適用對象：亞洲成年 CAPD 病患，年齡 18–90 歲、身高 140–185 cm、體重 30–115 kg（訓練資料的範圍，來自單一醫院）。超出這些範圍，或其他族群，預測可能不準。"
              : "Intended for Asian adult CAPD patients aged 18–90 years, height 140–185 cm and weight 30–115 kg (the range of the single-centre training data). Predictions may be inaccurate outside these ranges or in other populations."}
          </div>

          <div className="mi-section-title">{zh ? "使用步驟" : "Steps"}</div>
          <ol className="guide-steps">
            {STEPS[zh ? "zh" : "en"].map(([n, title, body]) => (
              <li key={n}>
                <span className="guide-num">{n}</span>
                <div>
                  <div className="guide-step-title">{title}</div>
                  <div className="guide-step-body">{body}</div>
                </div>
              </li>
            ))}
          </ol>

          <div className="mi-section-title">{zh ? "按鈕功能" : "Buttons"}</div>
          <table className="guide-btns">
            <tbody>
              {BUTTONS[zh ? "zh" : "en"].map(([b, d]) => (
                <tr key={b}>
                  <td><span className="guide-key">{b}</span></td>
                  <td>{d}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="guide-footer">
          <label className="guide-hide">
            <input type="checkbox" checked={hideToday} onChange={(e) => setHideToday(e.target.checked)} />
            {zh ? "今天不再顯示" : "Don't show again today"}
          </label>
          <button type="button" className="guide-ok" onClick={close}>
            {zh ? "開始使用" : "Get started"}
          </button>
        </div>
      </div>
    </div>
  );
}
