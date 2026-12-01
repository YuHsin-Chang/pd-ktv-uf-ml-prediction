import React from "react";

export default function NumberField({ label, value, onChange, step = 1, compact = false, hint = null, error = false }) {
  const invalid = error;
  return (
    <div className={`field${compact ? " compact" : ""}${hint ? " has-hint" : ""}`}>
      {label && <label>{label}</label>}
      <input
        type="number"
        value={value === null || value === undefined ? "" : value}
        step={step}
        className={invalid ? "invalid" : ""}
        onChange={(e) => {
          const v = e.target.value;
          onChange(v === "" ? "" : Number(v));
        }}
      />
      {/* The hint appears only on hover or while typing, right next to the field, so it is clear which field it refers to */}
      {hint && <div className="hint-pop" role="tooltip">{hint}</div>}
    </div>
  );
}
