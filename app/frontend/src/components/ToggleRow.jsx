import React from "react";

/** opt.tooltip: hint shown only when hovering over that button (also works for disabled buttons:
 *  a disabled <button> does not fire mouse events, so the hover handler is on the outer span). */
export default function ToggleRow({ value, options, onChange }) {
  return (
    <div className="radio-group">
      {options.map((opt) => {
        const btn = (
          <button
            key={String(opt.value)}
            type="button"
            disabled={!!opt.disabled}
            title={opt.tooltip ? undefined : opt.title || undefined}
            className={`radio-btn ${value === opt.value ? "active" : ""}`}
            onClick={() => !opt.disabled && onChange(opt.value)}
          >
            {opt.label}
          </button>
        );
        return opt.tooltip ? (
          <span className="tip-wrap" key={String(opt.value)}>
            {btn}
            <span className="tip" role="tooltip">{opt.tooltip}</span>
          </span>
        ) : btn;
      })}
    </div>
  );
}
