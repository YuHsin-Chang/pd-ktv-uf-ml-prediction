import React, { useMemo } from "react";

/**
 * Target Kt/V slider with two overlaid layers of information:
 *
 *  1. Prediction error curve (vertical axis), from ktv_error_curve in model_info.json
 (MAE in a sliding window of ±0.15 with 95% bootstrap CI). In sparse regions the CI is very wide,
 which is exactly the message: "too few samples here to judge accuracy", rather than pretending
 to know a precise error value. This curve is **independent of the patient**; it is a property of the model itself.
 *
 *  2. Achievability strip (horizontal), from /api/feasible-range: how many feasible prescriptions **this patient** has
 at each target under the current prescription rules. Unreachable ranges are greyed out.
 Without this layer, users would only discover that some targets are unreachable after pressing "Calculate".
 *
 * The two layers mean different things and should not be conflated: the error curve says how accurate the model is in this range,
 * the achievability strip says whether this patient can reach the target.
 */
// Combined chart: error curve + achievability background, drawn in real pixel coordinates (no stretching) so text is not distorted.
const W = 280;          // viewBox width
const H = 138;          // viewBox height
const PAD = { l: 42, r: 10, t: 20, b: 10 };
const PW = W - PAD.l - PAD.r;   // Plot area width
const PH = H - PAD.t - PAD.b;   // Plot area height
const STRIP_H = 6;              // Height of the achievability strip at the bottom of the plot area

export default function TargetKtvSlider({
  value, onChange, min, max, reliableMin, step = 0.05, curve,
  feasible, feasibleLoading, t, lang = "zh",
  sideBox = null,     // Box to the right of "Prediction error" (Sidebar passes in total Kt/V)
  belowBoxes = null,  // Warnings below the two boxes (e.g. insufficient total Kt/V)
}) {
  const zh = lang === "zh";
  const belowReliable = reliableMin != null && Number(value) < reliableMin;

  const pts = useMemo(
    () => (curve || []).filter((p) => p.ktv >= min && p.ktv <= max && p.mae != null),
    [curve, min, max]
  );

  // Round the y-axis maximum up to a multiple of 0.1 so tick labels are round numbers
  const maxMae = useMemo(() => {
    const raw = Math.max(0.3, ...pts.map((p) => (p.ci ? p.ci[1] : p.mae)));
    return Math.ceil(raw * 10 - 1e-9) / 10;
  }, [pts]);
  const yStep = maxMae > 0.5 ? 0.2 : 0.1;
  const yTicks = [];
  for (let v = 0; v <= maxMae + 1e-9; v += yStep) yTicks.push(+v.toFixed(2));

  const xSpan = max - min;
  const xStep = xSpan > 1.6 ? 0.5 : 0.25;
  const xTicks = [];
  for (let v = Math.ceil(min / xStep - 1e-9) * xStep; v <= max + 1e-9; v += xStep)
    xTicks.push(+v.toFixed(2));

  const x = (k) => PAD.l + ((k - min) / xSpan) * PW;
  const y = (m) => PAD.t + PH - (m / maxMae) * PH;

  // Grid point closest to the current value
  const here = useMemo(() => {
    if (!pts.length) return null;
    return pts.reduce((a, b) =>
      Math.abs(b.ktv - value) < Math.abs(a.ktv - value) ? b : a
    );
  }, [pts, value]);

  const areaPath = pts.length
    ? `M ${pts.map((p) => `${x(p.ktv).toFixed(1)},${y(p.ci ? p.ci[0] : p.mae).toFixed(1)}`).join(" L ")}
       L ${[...pts].reverse().map((p) => `${x(p.ktv).toFixed(1)},${y(p.ci ? p.ci[1] : p.mae).toFixed(1)}`).join(" L ")} Z`
    : "";
  const linePath = pts.length
    ? `M ${pts.map((p) => `${x(p.ktv).toFixed(1)},${y(p.mae).toFixed(1)}`).join(" L ")}`
    : "";

  // CI width > 0.25 is treated as "cannot be determined"
  const unreliable = here?.ci ? here.ci[1] - here.ci[0] > 0.25 : true;

  // ── Achievability ─────────────────────────────────────────────────────────────
  const feasPts = useMemo(
    () => (feasible?.points || []).filter((p) => p.ktv >= min && p.ktv <= max),
    [feasible, min, max]
  );
  const sparseN = feasible?.sparse_n ?? 3;

  // "Why it is unreachable" must state the limits currently in force. The numbers come from the backend (config.py is the single source);
  // do not hard-code a second copy in the front end, or this explanation becomes wrong when the rules change.
  const lim = feasible?.limits;
  const limitText = lim
    ? (zh
        ? `總量 ≤${lim.max_vol_total_ml.toLocaleString()} mL/天、`
          + `一天 ≤${lim.max_total_exchanges} 次交換`
        : `≤${lim.max_vol_total_ml.toLocaleString()} mL/day and `
          + `≤${lim.max_total_exchanges} exchanges/day`)
    : (zh ? "目前的處方規則" : "the current prescription rules");

  // Number of achievable prescriptions at the current target (nearest grid point)
  const feasHere = useMemo(() => {
    if (!feasPts.length) return null;
    return feasPts.reduce((a, b) =>
      Math.abs(b.ktv - value) < Math.abs(a.ktv - value) ? b : a
    );
  }, [feasPts, value]);

  // Ranges below the reliable minimum are always marked blocked, regardless of whether they are achievable.
  // Otherwise the UI would contradict itself: the strip would be green ("achievable") while the red box below says
  // "insufficient training data, no recommendation". When the model is unreliable, the feasible count is meaningless.
  const isBlocked = (k) => reliableMin != null && k < reliableMin - 1e-9;
  const stateOf = (p) =>
    isBlocked(p.ktv) ? "blocked"
    : p.n_distinct === 0 ? "none"
    : p.n_distinct < sparseN ? "sparse" : "ok";

  const feasState = belowReliable
    ? "blocked"
    : feasHere == null
    ? "unknown"
    : stateOf(feasHere);

  // Achievable ceiling = last grid point that still has prescriptions (open range only)
  const feasCeiling = useMemo(() => {
    const ok = feasPts.filter((p) => p.n_distinct > 0 && !isBlocked(p.ktv));
    return ok.length ? ok[ok.length - 1].ktv : null;
  }, [feasPts, reliableMin]);

  // Strip: merge adjacent grid points with the same state into one segment, saving dozens of <rect> elements
  const feasBands = useMemo(() => {
    // With no estimate yet (e.g. prior prescription not complete), still mark the grey region below the reliable minimum:
    // that range is independent of the patient; it is a limitation of the model itself.
    if (!feasPts.length) {
      if (reliableMin == null || reliableMin <= min) return [];
      return [{ state: "na", from: min, to: reliableMin,
                x0: PAD.l, x1: Math.min(PAD.l + PW, x(reliableMin)) }];
    }
    const bands = [];
    for (const p of feasPts) {
      // The chart uses only three colours: achievable / few options / unavailable (unreachable and insufficient data merged).
      // The two reasons for "unavailable" are explained separately in the message boxes below.
      const st = stateOf(p);
      const s = st === "blocked" || st === "none" ? "na" : st;
      const last = bands[bands.length - 1];
      if (last && last.state === s) last.to = p.ktv;
      else bands.push({ state: s, from: p.ktv, to: p.ktv });
    }
    // Pad each segment by half a step on both sides so adjacent segments meet exactly (otherwise a gap shows between them).
    // half must be computed in pixels: subtracting half a Kt/V step from the result of x() directly is wrong.
    const halfPx =
      feasPts.length > 1 ? (x(feasPts[1].ktv) - x(feasPts[0].ktv)) / 2 : 0;
    return bands.map((b) => ({
      ...b,
      x0: Math.max(PAD.l, x(b.from) - halfPx),
      x1: Math.min(PAD.l + PW, x(b.to) + halfPx),
    }));
  }, [feasPts, sparseN, min, max, reliableMin]);

  // Two different reasons for blocking submission, with different messages
  const blocked = belowReliable || feasState === "none";

  return (
    <div className={`ktv-slider ${blocked ? "blocked" : ""}`}>
      <div className="ktv-slider-head">
        <label>{t.targetKtv}</label>
        <span className="ktv-slider-value">{Number(value).toFixed(2)}</span>
      </div>

      {/* The slider is inset to match the plot area width below, so each position lines up with the same Kt/V on the chart */}
      <div style={{ paddingLeft: `${(PAD.l / W) * 100}%`, paddingRight: `${(PAD.r / W) * 100}%` }}>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </div>

      {/* Combined chart:
          - Background (three colours) = whether this patient can reach each target (green = achievable, orange = few options, grey = unavailable)
          - Blue line and band = the model's mean absolute error at that Kt/V with 95% CI (independent of the patient)
          - Orange vertical line = the currently selected target */}
      {(pts.length > 0 || feasBands.length > 0) && (
        <svg className="ktv-chart" viewBox={`0 0 ${W} ${H}`} role="img"
             aria-label={zh ? "預測誤差與可達範圍" : "Prediction error and achievable range"}>
          {/* Achievability background */}
          {feasBands.map((b, i) => (
            <g key={i} className={`feas-${b.state}`}>
              <rect x={b.x0} y={PAD.t} width={Math.max(0.5, b.x1 - b.x0)} height={PH}
                    className="feas-bg" />
              <rect x={b.x0} y={PAD.t + PH - STRIP_H} width={Math.max(0.5, b.x1 - b.x0)}
                    height={STRIP_H} className="feas-strip" />
            </g>
          ))}

          {/* Grid lines and y-axis ticks */}
          {yTicks.map((v) => (
            <g key={`y${v}`}>
              <line x1={PAD.l} x2={PAD.l + PW} y1={y(v)} y2={y(v)} className="ax-grid" />
              <text x={PAD.l - 4} y={y(v) + 3} className="ax-tick" textAnchor="end">
                {v.toFixed(1)}
              </text>
            </g>
          ))}
          {/* x-axis ticks along the top edge, aligned with the slider above */}
          {xTicks.map((v) => (
            <g key={`x${v}`}>
              <line x1={x(v)} x2={x(v)} y1={PAD.t - 3} y2={PAD.t} className="ax-line" />
              <text x={x(v)} y={PAD.t - 6} className="ax-tick" textAnchor="middle">
                {v.toFixed(xStep < 0.5 ? 2 : 1)}
              </text>
            </g>
          ))}
          <line x1={PAD.l} x2={PAD.l + PW} y1={PAD.t} y2={PAD.t} className="ax-line" />
          <line x1={PAD.l} x2={PAD.l + PW} y1={PAD.t + PH} y2={PAD.t + PH} className="ax-line" />
          <line x1={PAD.l} x2={PAD.l} y1={PAD.t} y2={PAD.t + PH} className="ax-line" />

          {/* Error curve */}
          {pts.length > 0 && <path d={areaPath} className="ktv-curve-ci" />}
          {pts.length > 0 && <path d={linePath} className="ktv-curve-line" />}

          {/* Current target */}
          <line x1={x(Number(value))} x2={x(Number(value))} y1={PAD.t} y2={PAD.t + PH}
                className="ktv-curve-marker" />
          {here && here.n > 0 && (
            <circle cx={x(here.ktv)} cy={y(here.mae)} r="3" className="ktv-curve-dot" />
          )}

          {/* y-axis title (no x-axis title: the slider above already labels it as target Kt/V) */}
          <text transform={`translate(11 ${PAD.t + PH / 2}) rotate(-90)`}
                className="ax-title" textAnchor="middle">
            {zh ? "預測誤差 ±Kt/V" : "Prediction error (±Kt/V)"}
          </text>
        </svg>
      )}

      {/* Prediction error | total Kt/V: two side-by-side boxes of fixed height. Long warnings always go below both boxes
          so the boxes never end up with different heights depending on content. */}
      <div className="stat-pair">
        <div className={`stat-box ${here && unreliable ? "warn" : ""}`}>
          <div className="stat-label">{t.predErr}</div>
          {!here || here.n === 0 ? (
            <div className="stat-sub">{zh ? "此區段無訓練樣本" : "No training data here"}</div>
          ) : (
            <>
              <div className="stat-value">±{here.mae.toFixed(2)}</div>
              <div className="stat-sub">
                {here.ci && `95% CI ${here.ci[0].toFixed(2)}–${here.ci[1].toFixed(2)}`}
              </div>
            </>
          )}
        </div>
        {sideBox}
      </div>
      {here && here.n > 0 && unreliable && (
        <div className="field-warn">{t.ktvErrUnreliable}</div>
      )}
      {belowBoxes}

      {/* Red warnings (insufficient data / unreachable) also go below, in the same place as the feasible-prescription note,
          so the layout does not jump when the target changes */}
      {/* Below the reliable minimum: block submission and explain that the cause is insufficient training data, not a user input error */}
      {belowReliable && (
        <div className="ktv-blocked">
          <div className="ktv-blocked-title">{t.ktvInsufficientTitle}</div>
          <div className="ktv-blocked-body">
            {zh
              ? `目前目標 ${Number(value).toFixed(2)} 低於可靠下限 ${reliableMin.toFixed(2)}，` +
                `模型在此區段的訓練樣本不足，無法準確預測，暫不提供推薦。`
              : `Target ${Number(value).toFixed(2)} is below the reliable minimum of ${reliableMin.toFixed(2)}. ` +
                `The model has too little training data in this range to predict accurately, so recommendations are not provided.`}
          </div>
        </div>
      )}

      {/* The next three sections appear only in the open range. Below the reliable minimum feasState is always
          "blocked", so they never appear together with the "insufficient training data" red box above;
          otherwise one message would say it is achievable while another says no recommendation can be given. */}

      {/* Unreachable for this patient: a completely different cause from model inaccuracy, so the messages are kept separate */}
      {feasState === "none" && (
        <div className="ktv-blocked">
          <div className="ktv-blocked-title">{t.ktvUnreachableTitle}</div>
          <div className="ktv-blocked-body">
            {zh
              ? `在${limitText}的限制內，找不到能讓這位病患達到 ` +
                `${Number(value).toFixed(2)} 的處方。` +
                (feasCeiling != null
                  ? `這位病患的可達上限約為 ${feasCeiling.toFixed(2)}。`
                  : "") +
                `請嘗試降低目標。`
              : `No prescription reaches ${Number(value).toFixed(2)} for this patient within ` +
                `${limitText}.` +
                (feasCeiling != null
                  ? ` The achievable ceiling for this patient is about ${feasCeiling.toFixed(2)}.`
                  : "") +
                ` Try lowering the target.`}
          </div>
        </div>
      )}

      {/* Feasible prescription count: at the very bottom, directly above the number of recommendations */}
      {/* Achievable but with few options */}
      {feasState === "sparse" && (
        <div className="ktv-feas-note warn">
          {zh
            ? `這位病患在這個目標只有約 ${feasHere.n_distinct} 張可行處方`
              + `（${feasHere.n_combos} 種濃度組合），可選的方案很少。`
            : `Only about ${feasHere.n_distinct} feasible prescription(s) `
              + `(${feasHere.n_combos} concentration combination(s)) for this patient at this target.`}
        </div>
      )}

      {/* Achievable with enough options */}
      {feasState === "ok" && (
        <div className="ktv-feas-note">
          {zh
            ? `這位病患在這個目標約有 ${feasHere.n_distinct} 張可行處方`
              + `、${feasHere.n_combos} 種濃度組合`
            : `About ${feasHere.n_distinct} feasible prescriptions `
              + `across ${feasHere.n_combos} concentration combinations`}
        </div>
      )}

      {feasibleLoading && feasState === "unknown" && (
        <div className="ktv-feas-note">{zh ? "正在試算可達範圍…" : "Estimating achievable range…"}</div>
      )}
      {!feasibleLoading && feasState === "unknown" && (
        <div className="ktv-feas-note">
          {zh
            ? "資料填寫完整後（含前次處方），才會顯示這位病患可達到的範圍。"
            : "The achievable range for this patient appears once all inputs (including the previous prescription) are complete."}
        </div>
      )}
    </div>
  );
}
