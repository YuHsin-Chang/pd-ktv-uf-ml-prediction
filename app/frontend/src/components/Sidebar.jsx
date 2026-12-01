import React, { useEffect, useRef } from "react";
import ToggleRow from "./ToggleRow";
import PrevSection from "./PrevSection";
import TargetKtvSlider from "./TargetKtvSlider";
import { RANGES, OPTIONS, outOfRange, validateForSubmit, validatePrev, feasibleAt } from "../utils/validate";
import SnapSelect from "./SnapSelect";
import OptionSelect from "./OptionSelect";
import { APP_VERSION, APP_STAGE } from "../version";
import { bmi, bsa, computeTbw } from "../utils/derived";
import { PET_LABELS } from "../i18n";

const NUM_REC_OPTIONS = [3, 5, 7];

export default function Sidebar({
  t,
  lang, onToggleLang,
  theme, onToggleTheme,
  config, setConfig,
  patient, setPatient,
  settings, setSettings,
  prev, setPrev,
  tbwFormula, setTbwFormula,
  ktvErrorCurve,
  feasible, feasibleLoading,
  onSubmit,
  loading,
  onResizeStart,
  onResizeReset,
  onOpenInfo,
  onOpenGuide,
}) {
  const setP = (k, v) => setPatient({ ...patient, [k]: v });
  const setS = (k, v) => setSettings({ ...settings, [k]: v });
  const setC = (k, v) => setConfig({ ...config, [k]: v });

  // When "Prior data" is switched on, scroll the newly shown prior-prescription fields into view;
  // otherwise the user may not notice there is more to fill in. Scroll only on user toggle, not on page load.
  const prevRef = useRef(null);
  const prevWasOn = useRef(config.has_prev);
  useEffect(() => {
    if (config.has_prev && !prevWasOn.current && prevRef.current) {
      const fb = prevRef.current.closest(".form-body");
      if (fb) {
        fb.scrollTo({ top: fb.scrollHeight, behavior: "smooth" });
        // In some environments (reduced motion, background tabs) smooth scrolling does nothing; if not at the bottom after 0.5 s, jump there
        setTimeout(() => {
          if (fb.scrollTop + fb.clientHeight < fb.scrollHeight - 2) fb.scrollTop = fb.scrollHeight;
        }, 500);
      }
    }
    prevWasOn.current = config.has_prev;
  }, [config.has_prev]);

  // Number of feasible prescriptions for this patient at the current target (null = estimate not back yet; do not block submit)
  const nFeasible = feasibleAt(feasible, Number(settings.target_ktv));
  // When prior data is checked, the prior prescription must be filled in and valid before submitting
  const prevCheck = config.has_prev ? validatePrev(prev) : null;
  const formValid = validateForSubmit(patient, settings, nFeasible, prevCheck);
  const _bmi = bmi(Number(patient.height), Number(patient.weight));
  const _bsa = bsa(Number(patient.height), Number(patient.weight));
  const _tbw = computeTbw(
    tbwFormula,
    Number(patient.sex),
    Number(patient.age),
    Number(patient.height),
    Number(patient.weight),
  );

  return (
    <aside className="sidebar">
      {/* Drag the right edge to resize the sidebar; double-click to reset to default */}
      {onResizeStart && (
        <div
          className="sidebar-resizer"
          onMouseDown={onResizeStart}
          onDoubleClick={onResizeReset}
          title={lang === "zh" ? "拖曳調整寬度（雙擊還原）" : "Drag to resize (double-click to reset)"}
        />
      )}
      <header className="sidebar-header">
        <div className="logo">
          <div className="logo-mark">PD</div>
          <div>
            <div className="logo-text">{t.title}</div>
            <div className="logo-sub">v{APP_VERSION}{APP_STAGE === "test" ? (lang === "zh" ? " 測試版" : " (test)") : ""}</div>
          </div>
          {onOpenInfo && (
            <button type="button" className="info-btn" onClick={onOpenInfo} title={t.modelInfoTitle}>
              ⓘ {t.modelInfoBtn}
            </button>
          )}
          {onOpenGuide && (
            <button type="button" className="info-btn guide-btn" onClick={onOpenGuide} title={t.guideTitle}>
              ?
            </button>
          )}
        </div>
        <div className="header-toggles">
          <div className="lang-toggle">
            <button
              type="button"
              className={`lang-btn ${lang === "zh" ? "active" : ""}`}
              onClick={() => lang !== "zh" && onToggleLang()}
            >中</button>
            <button
              type="button"
              className={`lang-btn ${lang === "en" ? "active" : ""}`}
              onClick={() => lang !== "en" && onToggleLang()}
            >EN</button>
          </div>
          <button type="button" className="theme-btn" onClick={onToggleTheme} title="theme">
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      <div className="form-body">
        <div className="section">
          <div className="section-label">{t.pdType}</div>
          {/* The APD model lacks predictive power and is disabled in this version. The greyed-out button is kept so users know the mode exists;
              the reason is shown only when hovering over the APD button. */}
          <div className="field">
            <ToggleRow
              value={config.pd_type}
              options={[
                { value: "CAPD", label: "CAPD" },
                { value: "APD", label: "APD", disabled: true, tooltip: t.apdDisabledNote },
              ]}
              onChange={(v) => setC("pd_type", v)}
            />
          </div>
        </div>

        <div className="section">
          <div className="section-label">{t.patient}</div>
          {/* Two rows: sex / age / height / weight, and PET / residual renal / TBW formula */}
          <div className="field-row4">
            <div className="field">
              <label>{t.sex}</label>
              <ToggleRow
                value={patient.sex}
                options={[
                  { value: 1, label: t.male },
                  { value: 0, label: t.female },
                ]}
                onChange={(v) => setP("sex", v)}
              />
            </div>
            {/* Dropdowns list only values within the training data range; typed input snaps to the nearest option */}
            <SnapSelect label={t.age} value={patient.age} options={OPTIONS.age}
                        onChange={(v) => setP("age", v)} />
            <SnapSelect label={t.height} value={patient.height} options={OPTIONS.height}
                        onChange={(v) => setP("height", v)} />
            <SnapSelect label={t.weight} value={patient.weight} options={OPTIONS.weight} decimals={1}
                        onChange={(v) => setP("weight", v)} />
          </div>
          <div className="field-row4">
            <div className="field">
              <label>{t.pet}</label>
              <select
                value={patient.pet_encoded}
                onChange={(e) => setP("pet_encoded", Number(e.target.value))}
              >
                {PET_LABELS.map((l, i) => (
                  <option key={i} value={i}>{l}</option>
                ))}
              </select>
            </div>
            {/* Residual renal function is not a model input; it is used only to compute total Kt/V */}
            <SnapSelect
              label={t.residualKtv}
              value={patient.residual_ktv}
              options={OPTIONS.residualKtv}
              decimals={2}
              onChange={(v) => setP("residual_ktv", v)}
              hint={t.residualKtvNote}
            />
            <div className="field span2">
              <label>{t.tbwFormula}</label>
              {/* The model was trained with Watson TBW, so Hume is greyed out until a model trained with Hume TBW is available */}
              <OptionSelect
                value={tbwFormula}
                options={[
                  { value: "watson", label: "Watson" },
                  { value: "hume", label: "Hume", disabled: true, tooltip: t.humeDisabled },
                ]}
                onChange={setTbwFormula}
              />
            </div>
          </div>
          <div className="derived">
            <span>{t.bmi}: <b>{_bmi ? _bmi.toFixed(1) : "—"}</b></span>
            <span>{t.bsa}: <b>{_bsa ? _bsa.toFixed(2) : "—"}</b> m²</span>
            <span>{t.tbw}: <b>{_tbw > 0 ? _tbw.toFixed(1) : "—"}</b> L</span>
          </div>
        </div>

        <div className="target-box">
          {/* The model predicts peritoneal Kt/V, but the guideline threshold of 1.7 is total Kt/V = peritoneal + residual renal.
              Total Kt/V adds residual renal function to judge adequacy, shown in the box to the right of the prediction error. */}
          {(() => {
            const peri = Number(settings.target_ktv);
            const renal = Number(patient.residual_ktv) || 0;
            const valid = Number.isFinite(peri) && !outOfRange(peri, RANGES.targetKtv);
            const total = peri + renal;
            const ok = valid && total >= RANGES.targetKtvRecommended[0];
            const totalBox = (
              <div className={`stat-box total ${valid ? (ok ? "ok" : "low") : ""}`}>
                <div className="stat-label">{t.totalKtv}</div>
                <div className="stat-value">{valid ? total.toFixed(2) : "—"}</div>
                <div className="stat-sub">
                  {valid ? `${peri.toFixed(2)} + ${renal.toFixed(2)} (${t.totalKtvSub})` : ""}
                </div>
              </div>
            );
            return (
              <TargetKtvSlider
                t={t}
                lang={lang}
                value={settings.target_ktv}
                onChange={(v) => setS("target_ktv", v)}
                min={RANGES.targetKtv[0]}
                max={RANGES.targetKtv[1]}
                reliableMin={RANGES.targetKtvReliable[0]}
                step={0.05}
                curve={ktvErrorCurve}
                feasible={feasible}
                feasibleLoading={feasibleLoading}
                sideBox={totalBox}
                belowBoxes={valid && !ok ? <div className="field-warn">{t.totalKtvLow}</div> : null}
              />
            );
          })()}
          <div className="inline-field num-rec">
            <label>{t.numRec}</label>
            <ToggleRow
              value={settings.num_rec}
              options={NUM_REC_OPTIONS.map((n) => ({ value: n, label: String(n) }))}
              onChange={(v) => setS("num_rec", v)}
            />
          </div>
        </div>

        {/* Prior data goes at the bottom, directly above the prior-prescription fields */}
        <div className="section prev-toggle">
          <div className="inline-field">
            <label>{t.hasPrev}</label>
            <ToggleRow
              value={config.has_prev}
              options={[
                { value: false, label: t.noPrev },
                { value: true, label: t.withPrev },
              ]}
              onChange={(v) => setC("has_prev", v)}
            />
          </div>
        </div>
        {config.has_prev && (
          <div ref={prevRef}>
            <PrevSection t={t} prev={prev} onChange={setPrev} check={prevCheck} />
          </div>
        )}
      </div>

      <div className="submit-area">
        <button
          type="button"
          className="submit-btn"
          disabled={!formValid || loading}
          onClick={onSubmit}
        >
          {loading ? t.submitting : t.submit}
        </button>
      </div>
    </aside>
  );
}
