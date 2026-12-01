import React, { useEffect, useRef, useState } from "react";

/** Dropdown that supports options which are greyed out and show a reason on hover.
 *  Disabled options in a native <select> cannot show a hint, hence this custom component.
 *  options: [{ value, label, disabled?, tooltip? }] */
export default function OptionSelect({ value, options, onChange }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  const cur = options.find((o) => o.value === value) || options[0];

  useEffect(() => {
    if (!open) return;
    const h = (e) => { if (!ref.current?.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [open]);

  return (
    <div className="opt-select" ref={ref}>
      <button type="button" className="opt-select-btn" onClick={() => setOpen((o) => !o)}
              aria-haspopup="listbox" aria-expanded={open}>
        <span>{cur.label}</span>
        <span className="opt-select-caret">▾</span>
      </button>
      {open && (
        <ul className="opt-select-list" role="listbox">
          {options.map((o) => (
            <li key={o.value}
                role="option"
                aria-selected={o.value === value}
                aria-disabled={!!o.disabled}
                className={`opt-select-item ${o.value === value ? "active" : ""} ${o.disabled ? "disabled" : ""}`}
                onClick={() => { if (!o.disabled) { onChange(o.value); setOpen(false); } }}>
              {o.label}
              {o.tooltip && <span className="opt-select-tip" role="tooltip">{o.tooltip}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
