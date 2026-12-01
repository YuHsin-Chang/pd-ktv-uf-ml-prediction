// Version info: the version shown at the top of Software Info and under the sidebar title is read from here.
//
// Version number MAJOR.MINOR.PATCH (semantic versioning):
//   MAJOR: major change; previous usage or results are no longer compatible (e.g. an entirely new model architecture)
//   MINOR: new features or model updates; previous usage still works (e.g. retraining on new data, adding features)
//   PATCH: bug fixes or minor tweaks with no functional change (e.g. text or display fixes)
// 1.0.0 is the first public release (published together with the paper).
//
// To release a new version: add an entry at the top of CHANGELOG; APP_VERSION automatically takes the first entry.
export const CHANGELOG = [
  {
    version: "1.0.0",
    stage: "release",
    date: "2026-11-30",
    zh: [
      "首次公開版本，與論文一同發布。",
      "使用文章最終版模型（CatBoost，加單調約束），以 CAPD 1,829 筆處方訓練；預測 Kt/V 典型誤差約 ±0.20（無前次處方）、±0.18（有前次處方）。",
      "依病患資料與目標腹膜 Kt/V 產生可行的 CAPD 處方，並預測每張處方的 Kt/V 與 UF 範圍；每張處方可按「解釋」查看調整模擬與因素拆解。",
      "僅開放 CAPD；APD 預測力不足，暫不提供。",
      "不保存任何使用者輸入。僅供研究使用，非醫療器材。",
    ],
    en: [
      "First public release, accompanying the manuscript.",
      "Uses the final manuscript models (CatBoost with monotone constraints) trained on 1,829 CAPD prescriptions; typical Kt/V error about ±0.20 without and ±0.18 with a prior prescription.",
      "Generates feasible CAPD prescriptions from the patient's details and a target peritoneal Kt/V, with predicted Kt/V and UF range; “Explain” on each prescription shows what-if adjustments and a factor breakdown.",
      "CAPD only; APD is withheld because of unsatisfactory predictive performance.",
      "No user input is stored. Research use only; not a medical device.",
    ],
  },
];

export const APP_VERSION = CHANGELOG[0].version;
export const APP_STAGE = CHANGELOG[0].stage;
