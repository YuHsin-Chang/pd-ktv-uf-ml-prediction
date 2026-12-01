import React, { useEffect, useState, useRef } from "react";
import Sidebar from "./components/Sidebar";
import ResultTable from "./components/ResultTable";
import ModelInfoModal from "./components/ModelInfoModal";
import GuideModal, { guideHiddenToday } from "./components/GuideModal";
import { LANGS } from "./i18n";
import {
  recommend as apiRecommend,
  fetchFeasibleRange,
  fetchModelInfo,
} from "./api";
import { computeTbw } from "./utils/derived";

// Random seed for fixed mode. When fixed, the same input yields exactly the same recommendations; use it to reproduce a result.
const FIXED_SEED = 42;

const DEFAULT_PATIENT = {
  sex: 1,
  age: 55,
  height: 165,
  weight: 65,
  pet_encoded: 1,
  residual_ktv: 0.0,
};

const DEFAULT_SETTINGS = {
  target_ktv: 1.7,
  num_rec: 5,
};

const DEFAULT_PREV = {
  prev_residual_ktv: 0.0,
  "1.5_vol": 0, "2.5_vol": 0, "4.25_vol": 0, "7.5_vol": 0,
  "1.5_staytime": 0, "2.5_staytime": 0, "4.25_staytime": 0, "7.5_staytime": 0,
};

const DEFAULT_CONFIG = {
  pd_type: "CAPD",
  has_prev: false,   // Backend picks the with / without prior model based on has_prev
};

const SIDEBAR_DEFAULT = 420;
const SIDEBAR_MIN = 392;   // Any narrower and the header row (Software Info, ?, language, dark mode) no longer fits on one line (English needs 390 px)
const SIDEBAR_MAX = 760;

/** Width actually needed to fit the header row on one line. Font widths vary across machines (a missing font
 *  falls back to a wider substitute), so a hard-coded SIDEBAR_MIN may not be enough; measure it in the browser. */
function headerNeed() {
  const h = document.querySelector(".sidebar-header");
  if (!h) return SIDEBAR_MIN;
  const cs = getComputedStyle(h);
  const kids = [...h.children].filter((el) => getComputedStyle(el).position !== "absolute");
  const content = kids.reduce((sum, el) => sum + el.scrollWidth, 0);
  const gaps = (parseFloat(cs.columnGap) || 0) * Math.max(0, kids.length - 1);
  return Math.ceil(content + gaps + parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight) + 2);
}
const minSidebar = () => Math.max(SIDEBAR_MIN, headerNeed());

export default function App() {
  const [theme, setTheme] = useState(
    // Always starts in light mode; the user's toggle applies only to this session
    () => "light"
  );
  const [lang, setLang] = useState(
    // Always starts in English; the user's toggle applies only to this session
    () => "en"
  );
  // "fixed" = fixed seed, same input same result; "random" = each run explores different combinations (not persisted)
  const [seedMode, setSeedMode] = useState("random");
  const t = LANGS[lang];

  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [patient, setPatient] = useState(DEFAULT_PATIENT);
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [prev, setPrev] = useState(DEFAULT_PREV);
  const [tbwFormula, setTbwFormula] = useState("watson");

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [sortKey, setSortKey] = useState("complexity");
  const [modelInfoOpen, setModelInfoOpen] = useState(false);
  // User guide: shown on load unless "Don't show again today" was checked today
  const [guideOpen, setGuideOpen] = useState(() => !guideHiddenToday());
  const [modelInfo, setModelInfo] = useState(null);
  const [feasible, setFeasible] = useState(null);
  const [feasibleLoading, setFeasibleLoading] = useState(false);
  const lastRequestRef = useRef(null);

  // The slider needs the error curve, so fetch model_info on page load (small static file)
  useEffect(() => {
    fetchModelInfo().then(setModelInfo).catch(() => {});
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  // Sidebar width: drag the right edge to adjust temporarily; not persisted, resets to the default on each visit
  const [sidebarW, setSidebarW] = useState(SIDEBAR_DEFAULT);
  // Measure on load, on language change, and after fonts load: widen automatically if the header row does not fit
  useEffect(() => {
    const fit = () => setSidebarW((w) => Math.max(w, Math.min(SIDEBAR_MAX, minSidebar())));
    const id = requestAnimationFrame(fit);
    try { document.fonts?.ready?.then(fit); } catch { /* Older browsers lack document.fonts */ }
    return () => cancelAnimationFrame(id);
  }, [lang]);

  function startSidebarResize(e) {
    e.preventDefault();
    const lo = Math.min(SIDEBAR_MAX, minSidebar());   // Measure once when dragging starts
    const onMove = (ev) =>
      setSidebarW(Math.round(Math.min(SIDEBAR_MAX, Math.max(lo, ev.clientX))));
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      document.body.classList.remove("resizing");
    };
    document.body.classList.add("resizing");
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  // ── Achievable-range estimate ─────────────────────────────────────────────────
  // Recompute whenever the patient or model settings change, so the slider can immediately grey out targets this patient cannot reach.
  // The backend takes ~0.05 s (Kt/V model only, no UF), but typing fires many requests,
  // so debounce by 300 ms; responses are checked against reqId so a stale response never overwrites a newer one.
  //
  // Note: target_ktv is not a dependency: one estimate covers every grid point from 1.0 to 2.1,
  // so moving the slider does not need another backend call.
  const feasReqRef = useRef(0);
  useEffect(() => {
    const { sex, age, height, weight, pet_encoded } = patient;
    if (!height || !weight || !age) return;
    const myId = ++feasReqRef.current;
    setFeasibleLoading(true);
    const timer = setTimeout(() => {
      const tbwValue = computeTbw(tbwFormula, sex, age, height, weight);
      fetchFeasibleRange({
        pd_type: config.pd_type,
        has_prev: config.has_prev,
        patient: { sex, age, height, weight, pet_encoded, tbw: tbwValue },
        prev: config.has_prev ? prev : null,
      })
        .then((data) => {
          if (myId === feasReqRef.current) setFeasible(data);
        })
        .catch(() => {
          // A failed estimate must not block the user: clear the result and the slider falls back to showing only the error curve
          if (myId === feasReqRef.current) setFeasible(null);
        })
        .finally(() => {
          if (myId === feasReqRef.current) setFeasibleLoading(false);
        });
    }, 300);
    return () => clearTimeout(timer);
  }, [
    patient.sex, patient.age, patient.height, patient.weight, patient.pet_encoded,
    config.pd_type, config.has_prev,
    tbwFormula, prev,
  ]);

  // The Kt/V model the backend will actually use with these settings (depends only on whether a prior prescription exists).
  const servedKtvVersion = config.has_prev ? "with_prior" : "without_prior";

  async function openModelInfo() {
    let data = modelInfo;
    if (!data) {
      data = await fetchModelInfo();
      setModelInfo(data);
    }
    setModelInfoOpen(true);
    return data;
  }

  async function onSubmit() {
    setError("");
    setLoading(true);
    try {
      const tbwValue = computeTbw(
        tbwFormula, patient.sex, patient.age, patient.height, patient.weight
      );
      const payload = {
        pd_type: config.pd_type,
        has_prev: config.has_prev,
        patient: { ...patient, tbw: tbwValue },
        target_ktv: settings.target_ktv,
        num_rec: settings.num_rec,
        // Fixed = same input same result; random = each run explores different combinations
        seed: seedMode === "fixed" ? FIXED_SEED : null,
        prev: config.has_prev ? prev : null,
      };
      lastRequestRef.current = payload;
      const data = await apiRecommend(payload);
      setResult(data);
    } catch (e) {
      setError(e.message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app" style={{ "--sidebar-w": `${sidebarW}px` }}>
      <Sidebar
        onResizeStart={startSidebarResize}
        onOpenInfo={openModelInfo}
        onOpenGuide={() => setGuideOpen(true)}
        onResizeReset={() => setSidebarW(SIDEBAR_DEFAULT)}
        t={t}
        lang={lang}
        onToggleLang={() => setLang(lang === "zh" ? "en" : "zh")}
        theme={theme}
        onToggleTheme={() => setTheme(theme === "dark" ? "light" : "dark")}
        config={config} setConfig={setConfig}
        patient={patient} setPatient={setPatient}
        settings={settings} setSettings={setSettings}
        prev={prev} setPrev={setPrev}
        tbwFormula={tbwFormula} setTbwFormula={setTbwFormula}
        // The error curve must match the model variant that will actually be used (with / without prior).
        ktvErrorCurve={
          modelInfo?.ktv_error_curve?.[`${config.pd_type}_${servedKtvVersion}`]
        }
        feasible={feasible}
        feasibleLoading={feasibleLoading}
        onSubmit={onSubmit}
        loading={loading}
      />
      <main className="main">
        <div className="main-header">
          <div className="main-header-text">
            <div className="main-title">{t.mainTitle}</div>
            <div className="main-sub">
              {result
                ? `${t.targetKtv} ${settings.target_ktv.toFixed(2)} · ${config.pd_type}`
                : t.mainSub}
            </div>
          </div>
          <div className="header-controls">
            {/* Reproducibility: fixed seed = same input same result;
                random = each run explores different prescription combinations. */}
            <div className="seed-toggle" title={
              seedMode === "fixed" ? t.seedFixedTitle : t.seedRandomTitle
            }>
              <span className="seed-toggle-label">{t.seedMode}</span>
              <button
                type="button"
                className={`seed-btn ${seedMode === "fixed" ? "active" : ""}`}
                onClick={() => setSeedMode("fixed")}
                title={t.seedFixedTitle}
              >{t.seedFixed}</button>
              <button
                type="button"
                className={`seed-btn ${seedMode === "random" ? "active" : ""}`}
                onClick={() => setSeedMode("random")}
                title={t.seedRandomTitle}
              >{t.seedRandom}</button>
            </div>
          </div>
        </div>

        <div className="ruo-banner" role="note">⚠ {t.ruoBanner}</div>

        {error && (
          <div className="error-banner">
            <span>⚠</span>
            <span>{t.apiError}: {error}</span>
          </div>
        )}

        {loading && (
          <div className="empty-state">
            <div className="spinner" />
            <div className="empty-title">{t.submitting}</div>
          </div>
        )}

        {!loading && (
          <ResultTable t={t} lang={lang} data={result} ctx={lastRequestRef.current}
                       sortKey={sortKey} onSortChange={setSortKey} />
        )}
      </main>

      <GuideModal open={guideOpen} onClose={() => setGuideOpen(false)} lang={lang} onLang={setLang} />
      <ModelInfoModal
        open={modelInfoOpen}
        onClose={() => setModelInfoOpen(false)}
        info={modelInfo}
        lang={lang}
      />
    </div>
  );
}
