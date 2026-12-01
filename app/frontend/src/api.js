// Default to same-origin (Vite proxy handles /api & /health → backend).
// Override with VITE_API_BASE for production where the API is on a different host.
const BASE = import.meta.env.VITE_API_BASE || "";

export async function recommend(payload) {
  const r = await fetch(`${BASE}/api/recommend`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    let detail = "";
    try { detail = (await r.json()).detail; } catch { detail = await r.text(); }
    throw new Error(`${r.status} ${detail || r.statusText}`);
  }
  return r.json();
}

/** Lightweight pre-submit estimate: how many feasible prescriptions this patient has at each target Kt/V.
 *  Runs only the Kt/V model (~0.05 s on the backend), so it can be recomputed as the user edits inputs. */
export async function fetchFeasibleRange(payload) {
  const r = await fetch(`${BASE}/api/feasible-range`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    let detail = ""; try { detail = (await r.json()).detail; } catch { detail = await r.text(); }
    throw new Error(`${r.status} ${detail || r.statusText}`);
  }
  return r.json();
}

export async function health() {
  const r = await fetch(`${BASE}/health`);
  if (!r.ok) throw new Error(`${r.status}`);
  return r.json();
}

export async function fetchModelInfo() {
  const r = await fetch(`${BASE}/api/model-info`);
  if (!r.ok) throw new Error(`${r.status}`);
  return r.json();
}

/** Explainability for a single prescription: what-if adjustments + grouped SHAP (Kt/V only). */
export async function explain(payload) {
  const r = await fetch(`${BASE}/api/explain`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    let detail = ""; try { detail = (await r.json()).detail; } catch { detail = await r.text(); }
    throw new Error(`${r.status} ${detail || r.statusText}`);
  }
  return r.json();
}
