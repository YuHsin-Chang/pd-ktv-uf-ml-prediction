import React from "react";
import NumberField from "./NumberField";
import SnapSelect from "./SnapSelect";
import { OPTIONS, PREV_CONCS as CONCS } from "../utils/validate";

/** Prior prescription: concentrations as columns, volume / time as rows, packing four concentrations into two input rows.
 *  check = result of validatePrev(prev): invalid cells get a red border, with reasons listed below,
 *  and submission is blocked (Sidebar passes check to validateForSubmit). */
export default function PrevSection({ t, prev, onChange, check }) {
  const setField = (key, value) => onChange({ ...prev, [key]: value });
  const bad = check?.bad || {};
  const msgs = [...new Set((check?.errors || []).map((e) =>
    (t.prevErr?.[e.code] || e.code)
      .replace("{c}", e.c ?? "")
      .replace("{max}", e.max != null ? e.max.toLocaleString() : "")
  ))];

  return (
    <div className="section">
      <div className="section-label">{t.prevPresc}</div>

      <div className="inline-field">
        <label>{t.prevResidualKtv}</label>
        <SnapSelect
          value={prev.prev_residual_ktv}
          options={OPTIONS.residualKtv}
          decimals={2}
          onChange={(v) => setField("prev_residual_ktv", v)}
          error={!!bad.prev_residual_ktv}
          hint={t.prevResidualKtvNote}
        />
      </div>

      <div className="prev-grid">
        <span className="prev-grid-corner">{t.conc}</span>
        {CONCS.map((c) => <span key={c} className="prev-grid-head">{c}%</span>)}

        <span className="prev-grid-row">{t.vol}</span>
        {CONCS.map((c) => (
          <NumberField
            key={`v${c}`}
            compact
            value={prev[`${c}_vol`]}
            step={500}
            onChange={(v) => setField(`${c}_vol`, v)}
            error={!!bad[`${c}_vol`]}
          />
        ))}

        <span className="prev-grid-row">{t.time}</span>
        {CONCS.map((c) => (
          <NumberField
            key={`t${c}`}
            compact
            value={prev[`${c}_staytime`]}
            step={0.5}
            onChange={(v) => setField(`${c}_staytime`, v)}
            error={!!bad[`${c}_staytime`]}
          />
        ))}
      </div>
      {msgs.length > 0 && (
        <ul className="prev-errors">
          {msgs.map((m) => <li key={m}>{m}</li>)}
        </ul>
      )}
    </div>
  );
}
