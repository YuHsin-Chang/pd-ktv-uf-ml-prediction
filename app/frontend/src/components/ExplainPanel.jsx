import React, { useEffect, useState } from "react";
import { explain as apiExplain } from "../api";

/** Explainability for a single prescription (expanded below its row in the results table).
 *
 *  Left: why this number: grouped SHAP (in Kt/V units), adding up from the population mean to this prescription's prediction.
 *      This shows how the model arrives at the number; it does not imply causation.
 *  Right: what-if adjustments: change the prescription slightly and re-predict with the same model.
 *      Total volume and glucose concentration have monotonic constraints, so the direction is guaranteed; changes beyond the training data range are marked "extrapolated".
 */
export default function ExplainPanel({ t, lang, ctx, rec }) {
  const zh = lang === "zh";
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    let alive = true;
    const vols = {}, times = {}, fills = {}, exchanges = {};
    for (const it of rec.items) {
      vols[it.conc] = it.vol_ml; times[it.conc] = it.staytime_hr;
      fills[it.conc] = it.fill_ml; exchanges[it.conc] = it.exchanges;
    }
    apiExplain({
      pd_type: ctx.pd_type,
      has_prev: ctx.has_prev,
      patient: ctx.patient,
      prev: ctx.prev,
      vols, times, fills, exchanges,
    })
      .then((d) => alive && setData(d))
      .catch((e) => alive && setErr(e.message));
    return () => { alive = false; };
  }, [rec, ctx]);

  if (err) return <div className="xp-err">{t.apiError}: {err}</div>;
  if (!data) return <div className="xp-loading">{t.xpLoading}</div>;

  const shap = data.shap;
  const groups = shap ? [...shap.groups].sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib)) : [];
  const maxAbs = Math.max(0.01, ...groups.map((g) => Math.abs(g.contrib)));
  const sgn = (v) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(3);

  return (
    <div className="xp">
      {/* Grouped SHAP */}
      <div className="xp-col">
        <div className="xp-title">{t.xpWhy}</div>
        {!shap ? (
          <div className="xp-note">{t.xpNoShap}</div>
        ) : (
          <>
            <div className="xp-wf">
              <div className="xp-wf-row base">
                <span className="xp-wf-label">{t.xpBase}</span>
                <span className="xp-wf-bar" />
                <span className="xp-wf-val mono">{shap.base.toFixed(3)}</span>
              </div>
              {groups.map((g) => {
                const w = (Math.abs(g.contrib) / maxAbs) * 50;
                return (
                  <div className="xp-wf-row" key={g.key}>
                    <span className="xp-wf-label">{zh ? g.zh : g.en}</span>
                    <span className="xp-wf-bar">
                      <span className="xp-wf-axis" />
                      <span
                        className={`xp-wf-fill ${g.contrib >= 0 ? "pos" : "neg"}`}
                        style={g.contrib >= 0
                          ? { left: "50%", width: `${w}%` }
                          : { left: `${50 - w}%`, width: `${w}%` }}
                      />
                    </span>
                    <span className={`xp-wf-val mono ${g.contrib >= 0 ? "pos" : "neg"}`}>{sgn(g.contrib)}</span>
                  </div>
                );
              })}
              <div className="xp-wf-row total">
                <span className="xp-wf-label">{t.xpPred}</span>
                <span className="xp-wf-bar" />
                <span className="xp-wf-val mono">{shap.pred.toFixed(3)}</span>
              </div>
            </div>
            <div className="xp-note">{t.xpWhyNote}</div>
            {/* Prior-prescription model: credit is shared between current and prior volume */}
            {shap.groups.some((g) => g.key === "prev") && (
              <div className="xp-note xp-prev-note">{t.xpPrevNote}</div>
            )}
          </>
        )}
      </div>

      {/* What-if adjustments */}
      <div className="xp-col">
        <div className="xp-title">{t.xpWhatIf}</div>
        <table className="xp-table">
          <tbody>
            <tr className="xp-cur">
              <td>
                {t.xpCurrent}
                {/* If the prescription itself is outside the training data range, mark it on this row; the adjustments below only mark newly introduced extrapolation */}
                {data.base_extrapolated && (
                  <span className="xp-tag">
                    {t.xpExtrap}
                    <span className="xp-tag-tip" role="tooltip">
                      {t.xpExtrapBaseTip}
                      {" "}({(zh ? data.base_extrapolated_zh : data.base_extrapolated_en).join(zh ? "、" : ", ")})
                    </span>
                  </span>
                )}
              </td>
              <td className="mono">{data.ktv.toFixed(3)}</td>
              <td />
            </tr>
            {data.whatif.map((w) => (
              <tr key={w.key} className={w.extrapolated || w.breaks_rules ? "xp-dim" : ""}>
                <td>
                  {zh ? w.zh : w.en}
                  {/* The label's meaning is in a hover tooltip attached to the label, so it is clear which label it explains */}
                  {w.extrapolated && (
                    <span className="xp-tag">
                      {t.xpExtrap}
                      <span className="xp-tag-tip" role="tooltip">
                        {t.xpExtrapTip}
                        {" "}({(zh ? w.extrapolated_zh : w.extrapolated_en).join(zh ? "、" : ", ")})
                      </span>
                    </span>
                  )}
                  {w.breaks_rules && (
                    <span className="xp-tag rule">
                      {t.xpRules}
                      <span className="xp-tag-tip" role="tooltip">{t.xpRulesTip}</span>
                    </span>
                  )}
                </td>
                <td className="mono">{w.ktv.toFixed(3)}</td>
                <td className={`mono xp-delta ${w.delta > 0.0005 ? "up" : w.delta < -0.0005 ? "down" : ""}`}>
                  {sgn(w.delta)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="xp-note">{t.xpWhatIfNote}</div>
      </div>
    </div>
  );
}
