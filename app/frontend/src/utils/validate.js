// Dropdown options for patient fields: cover only the training data range, so users cannot pick values the model has never seen.
//   Age 18–90 years (step 1), height 140–185 cm (step 1 cm),
//   weight 30–115 kg (step 0.5 kg), residual renal Kt/V 0–2.0 (step 0.05)
const range = (lo, hi, step) => {
  const out = [];
  for (let v = lo; v <= hi + 1e-9; v += step) out.push(+v.toFixed(2));
  return out;
};
export const OPTIONS = {
  age: range(18, 90, 1),
  height: range(140, 185, 1),
  weight: range(30, 115, 0.5),
  residualKtv: range(0, 2, 0.05),
};

// Consistent with the options above (the backend Pydantic limits are wider; the training data range is used here)
export const RANGES = {
  age: [18, 90],
  height: [140, 185],
  weight: [30, 115],
  residualKtv: [0, 2],
  // Hard limits = the model's reliable range, unrelated to clinical adequacy.
  // The upper limit of 2.1 is because the search interval is [target, target+0.2], which must stay entirely within the training data range.
  // Slider range (lets users see how large the error is for low targets)
  targetKtv: [1.0, 2.1],
  // Reliable range: below 1.3 there are too few training samples and the error grows markedly -> block submission
  targetKtvReliable: [1.3, 2.1],
  // Adequacy threshold: ISPD/KDOQI weekly total Kt/V of at least 1.7 (= peritoneal + residual renal)
  targetKtvRecommended: [1.7, 2.0],
  numRec: [1, 100],
};

export function outOfRange(value, [min, max]) {
  return value === "" || value === null || isNaN(value) || value < min || value > max;
}

export function validatePatient(p) {
  return (
    !outOfRange(p.age, RANGES.age) &&
    !outOfRange(p.height, RANGES.height) &&
    !outOfRange(p.weight, RANGES.weight) &&
    !outOfRange(p.residual_ktv, RANGES.residualKtv)
  );
}

/** Full pre-submit check. Only two situations block submission, for entirely different reasons:
 *
 *   1. The target is in the model's unreliable range (< 1.3): too few training samples, so predictions are inaccurate.
 *      This is independent of the patient; it is a limitation of the model itself.
 *   2. This patient cannot reach the target: /api/feasible-range reports 0 feasible prescriptions.
 *      This is unrelated to model accuracy; it is a physiological and prescription-limit constraint.
 *
 *  Whether total Kt/V reaches 1.7 is only a reminder and does not block submission (that is a clinical judgement, not a model capability issue).
 *
 *  @param feasibleAtTarget number of feasible prescriptions at the current target; null/undefined = not computed yet,
 *         in which case do not block (better to let the user submit and see real results than to lock while the estimate is pending).
 */
export function validateForSubmit(patient, settings, feasibleAtTarget = null, prevCheck = null) {
  if (feasibleAtTarget != null && feasibleAtTarget === 0) return false;
  if (prevCheck && !prevCheck.ok) return false;
  return (
    validatePatient(patient) &&
    !outOfRange(settings.target_ktv, RANGES.targetKtvReliable) &&
    !outOfRange(settings.num_rec, RANGES.numRec)
  );
}

/** From the /api/feasible-range result, take the feasible count of the grid point closest to the current target. */
export function feasibleAt(feasible, target) {
  const pts = feasible?.points;
  if (!pts || !pts.length) return null;
  const best = pts.reduce((a, b) =>
    Math.abs(b.ktv - target) < Math.abs(a.ktv - target) ? b : a
  );
  return best.n_distinct;
}

// ── Reasonable ranges for the prior prescription (based on CAPD records with a prior prescription in the training data, slightly widened) ──
//   For each concentration used: volume ≥ 500 mL, time ≥ 2 h; per-concentration volume limits in volMax
//   Daily total volume ≤ 13,000 mL; daily total dwell ≤ 24 h
export const PREV_CONCS = ["1.5", "2.5", "4.25", "7.5"];
export const PREV_LIMITS = {
  volMin: 500,
  volMax: { "1.5": 10000, "2.5": 12500, "4.25": 5100, "7.5": 3000 },
  timeMin: 2,
  timeMax: 24,
  totalVolMax: 13000,
  totalTimeMax: 24,
};

/** Check the prior prescription. Returns { ok, bad: {field: true}, errors: [{code, c?, max?}] }.
 *  bad is used to outline invalid cells in red; errors lists the reasons below. */
export function validatePrev(prev) {
  const bad = {};
  const errors = [];
  const num = (v) => (v === "" || v == null || isNaN(v) ? 0 : Number(v));
  let used = 0, totalVol = 0, totalTime = 0;

  if (outOfRange(prev.prev_residual_ktv, RANGES.residualKtv)) {
    bad.prev_residual_ktv = true;
    errors.push({ code: "resid" });
  }
  for (const c of PREV_CONCS) {
    const vk = `${c}_vol`, tk = `${c}_staytime`;
    const v = num(prev[vk]), t = num(prev[tk]);
    if (v < 0) { bad[vk] = true; errors.push({ code: "neg", c }); continue; }
    if (t < 0) { bad[tk] = true; errors.push({ code: "neg", c }); continue; }
    if (v === 0 && t === 0) continue;
    used += 1; totalVol += v; totalTime += t;
    if (v > 0 && t === 0) { bad[tk] = true; errors.push({ code: "pair", c }); continue; }
    if (v === 0 && t > 0) { bad[vk] = true; errors.push({ code: "pair", c }); continue; }
    const vmax = PREV_LIMITS.volMax[c];
    if (v < PREV_LIMITS.volMin || v > vmax) { bad[vk] = true; errors.push({ code: "vol", c, max: vmax }); }
    if (t < PREV_LIMITS.timeMin || t > PREV_LIMITS.timeMax) { bad[tk] = true; errors.push({ code: "time", c }); }
  }
  if (used === 0) {
    for (const c of PREV_CONCS) { bad[`${c}_vol`] = true; bad[`${c}_staytime`] = true; }
    errors.push({ code: "empty" });
  } else {
    if (totalVol > PREV_LIMITS.totalVolMax) {
      for (const c of PREV_CONCS) if (num(prev[`${c}_vol`]) > 0) bad[`${c}_vol`] = true;
      errors.push({ code: "totalVol" });
    }
    if (totalTime > PREV_LIMITS.totalTimeMax) {
      for (const c of PREV_CONCS) if (num(prev[`${c}_staytime`]) > 0) bad[`${c}_staytime`] = true;
      errors.push({ code: "totalTime" });
    }
  }
  return { ok: errors.length === 0, bad, errors };
}
