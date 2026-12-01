import React, { useEffect, useRef, useState } from "react";

/** Dropdown + direct text input.
 *
 *  Options cover only the training data range (see OPTIONS in utils/validate.js), so users cannot pick
 *  values the model has never seen.
 *
 *  While typing, the list opens automatically and highlights the option matching the current input:
 *    - The typed number is already in range (e.g. height 163) -> jump to the nearest value
 *    - Not finished typing / not in range (e.g. height typed as 16) -> jump to the first value starting with 16 (160)
 *    - No match at all (e.g. age 120) -> jump to the nearest value (90)
 *  On Enter or blur, the highlighted option is applied, so the field always holds a valid value.
 */
export function snapTo(options, v) {
  if (!options.length || v === "" || v === null || !Number.isFinite(Number(v))) return null;
  const n = Number(v);
  return options.reduce((a, b) => (Math.abs(b - n) < Math.abs(a - n) ? b : a));
}

function matchOption(options, text, fmt) {
  const s = String(text).trim();
  if (s === "" || !Number.isFinite(Number(s))) return null;
  const n = Number(s);
  const lo = options[0], hi = options[options.length - 1];
  if (n >= lo && n <= hi) return snapTo(options, n);
  const pre = options.find((o) => fmt(o).startsWith(s));
  return pre ?? snapTo(options, n);
}

export default function SnapSelect({ label, value, options, onChange, decimals = 0, error = false, title, hint }) {
  const fmt = (v) => (v === "" || v == null ? "" : Number(v).toFixed(decimals));
  const [text, setText] = useState(fmt(value));
  const [open, setOpen] = useState(false);
  const [hi, setHi] = useState(null);           // Option currently highlighted in the list
  const wrapRef = useRef(null);
  const listRef = useRef(null);

  // Sync the display when the value changes externally (e.g. reset)
  useEffect(() => { setText(fmt(value)); }, [value, decimals]);

  // Close when clicking outside
  useEffect(() => {
    if (!open) return;
    const h = (e) => { if (!wrapRef.current?.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [open]);

  // When the list opens or the highlight changes, scroll the highlighted option to the middle of the list
  useEffect(() => {
    if (!open || !listRef.current) return;
    const el = listRef.current.querySelector(".snap-opt.hi") ||
               listRef.current.querySelector(".snap-opt.active");
    if (el) el.scrollIntoView({ block: "center" });
  }, [open, hi]);

  const pick = (o) => {
    setText(fmt(o));
    setHi(null);
    setOpen(false);
    if (o !== value) onChange(o);
  };

  const commit = () => {
    const m = hi ?? matchOption(options, text, fmt);
    if (m == null) { setText(fmt(value)); setHi(null); setOpen(false); return; }  // Not a number -> revert
    pick(m);
  };

  return (
    <div className={`field snap${hint ? " has-hint" : ""}`} ref={wrapRef}>
      {label && <label>{label}</label>}
      <div className={`snap-box ${error ? "invalid" : ""}`}>
        <input
          type="text"
          inputMode="decimal"
          value={text}
          title={title}
          onChange={(e) => {
            const s = e.target.value;
            setText(s);
            setHi(matchOption(options, s, fmt));
            setOpen(true);
          }}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") { commit(); e.currentTarget.blur(); }
            if (e.key === "Escape") { setText(fmt(value)); setHi(null); setOpen(false); }
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
              e.preventDefault();
              const cur = hi ?? snapTo(options, text) ?? options[0];
              const i = options.indexOf(cur) + (e.key === "ArrowDown" ? 1 : -1);
              const nv = options[Math.max(0, Math.min(options.length - 1, i))];
              setText(fmt(nv)); setHi(nv); setOpen(true);
            }
          }}
        />
        <button type="button" className="snap-caret" tabIndex={-1}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setOpen((o) => !o)} aria-label="options">▾</button>
      </div>
      {open && (
        <ul className="snap-list" ref={listRef} role="listbox">
          {options.map((o) => (
            <li key={o}
                className={`snap-opt ${o === value ? "active" : ""} ${o === hi ? "hi" : ""}`}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => pick(o)}>
              {fmt(o)}
            </li>
          ))}
        </ul>
      )}
      {hint && !open && <div className="hint-pop" role="tooltip">{hint}</div>}
    </div>
  );
}
