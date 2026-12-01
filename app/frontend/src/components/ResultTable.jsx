import React, { useEffect, useState } from "react";
import ExplainPanel from "./ExplainPanel";

const CHIP_CLASS = {
  "1.5": "chip-15",
  "2.5": "chip-25",
  "4.25": "chip-425",
  "7.5": "chip-75",
};

const SORTERS = {
  complexity: (a, b) =>
    (a.n_types - b.n_types) ||
    (a.high_conc_count - b.high_conc_count) ||
    (a.total_time_hr - b.total_time_hr) ||
    (a.overshoot - b.overshoot),
  overshoot: (a, b) => a.overshoot - b.overshoot,
  vol: (a, b) => a.total_vol_ml - b.total_vol_ml,
  time: (a, b) => a.total_time_hr - b.total_time_hr,
};

const SORT_KEYS = ["complexity", "overshoot", "vol", "time"];

export default function ResultTable({ t, lang = "zh", data, ctx, sortKey = "complexity", onSortChange }) {
  // Row whose "Explain" panel is expanded (identified by rank; collapsed when a new set of results arrives)
  const [openRank, setOpenRank] = useState(null);
  useEffect(() => { setOpenRank(null); }, [data]);

  if (!data) {
    return (
      <div className="empty-state">
        <div className="empty-icon">⚗</div>
        <div className="empty-title">{t.emptyHint}</div>
      </div>
    );
  }

  const {
    recommendations, ktv_achievable, request_summary,
  } = data;

  // An empty result should not just say "not found": it should state what this patient can actually achieve,
  // and whether the problem is a target that is too high or one at the edge of the achievable range.
  if (recommendations.length === 0) {
    const a = ktv_achievable;
    const target = request_summary?.target_ktv;
    const tooHigh = a && target != null && target > a.p95;
    return (
      <div className="empty-state">
        <div className="empty-icon">○</div>
        <div className="empty-title">{t.noResultTitle}</div>
        {a && (
          <div className="empty-detail">
            <div className="empty-detail-row">
              <span className="empty-detail-label">{t.noResultAchievable}</span>
              <span className="empty-detail-val mono">
                {t.rangeLabel} {a.min.toFixed(2)} – {a.max.toFixed(2)}
              </span>
            </div>
            <div className="empty-detail-row">
              <span className="empty-detail-label">{t.typical} (p5–p95)</span>
              <span className="empty-detail-val mono">
                {a.p5.toFixed(2)} – {a.p95.toFixed(2)}
                <span className="empty-detail-sub"> · {t.predKtv} p50 {a.p50.toFixed(2)}</span>
              </span>
            </div>
            {target != null && (
              <div className="empty-detail-row">
                <span className="empty-detail-label">{t.targetKtv}</span>
                <span className="empty-detail-val mono warn">{target.toFixed(2)}</span>
              </div>
            )}
            <div className="empty-hint-text">
              {tooHigh ? t.noResultHintHigh : t.noResultHintSparse}
            </div>
          </div>
        )}
        {!a && <div className="empty-hint-text">{t.noResult}</div>}
      </div>
    );
  }

  const sorter = SORTERS[sortKey] || SORTERS.complexity;
  const sorted = [...recommendations].sort(sorter);

  return (
    <div className="table-wrap">
      <div className="table-toolbar">
        <div className="toolbar-left">
          <div className="table-title">{t.recommendations}</div>
          <div className="sort-controls">
            <span className="sort-label">{t.sortBy}</span>
            {SORT_KEYS.map((key) => (
              <button
                key={key}
                type="button"
                className={`sort-btn ${sortKey === key ? "active" : ""}`}
                onClick={() => onSortChange && onSortChange(key)}
              >
                {t[`sort_${key}`]}
              </button>
            ))}
          </div>
        </div>
      </div>

      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Kt/V</th>
            <th>{t.overshoot}</th>
            <th>
              {t.formula}
              <span className="th-sub">{t.formulaSub}</span>
            </th>
            <th>{t.totalVol}</th>
            <th>{t.totalTime}</th>
            <th>
              {t.ufHead}
            </th>
            <th />
          </tr>
        </thead>
        <tbody>
          {sorted.map((r, idx) => {
            const isOpen = openRank === r.rank;
            return (
              <React.Fragment key={r.rank}>
              <tr className={isOpen ? "row-open" : ""}>
                <td className="mono primary">{idx + 1}</td>
                <td>
                  <span className="ktv-badge">
                    {r.predicted_ktv.toFixed(3)}
                  </span>
                </td>
                <td className="mono" style={{ color: "var(--green)" }}>
                  +{r.overshoot.toFixed(3)}
                </td>
                <td>
                  {/* Show only each concentration's daily total volume + total dwell.
                      Per-exchange volume x count / hours per exchange is deliberately not shown:
                      the split is an internal structure used during sampling to ensure the total divides into equal-volume bags,
                      not a schedule for the patient; showing it would look like prescribing exchange times. */}
                  <div className="formula-list">
                    {r.items.map((it) => (
                      <React.Fragment key={it.conc}>
                        <span className={`chip ${CHIP_CLASS[it.conc] || ""}`}>{it.conc}%</span>
                        <span className="vol-text">{it.vol_ml.toLocaleString()} mL</span>
                        <span className="sep">·</span>
                        <span className="time-text">{it.staytime_hr.toFixed(1)} h</span>
                      </React.Fragment>
                    ))}
                  </div>
                </td>
                <td className="mono primary">{r.total_vol_ml.toLocaleString()} mL</td>
                <td className="mono">{r.total_time_hr.toFixed(1)} h</td>
                <td>
                  <span className="uf-range">
                    {Math.round(r.uf_q10_ml)}
                    <span className="sep">~</span>
                    {Math.round(r.uf_q90_ml)}
                    <span className="unit">mL</span>
                  </span>
                </td>
                <td className="xp-btn-cell">
                  <button type="button" className={`xp-btn ${isOpen ? "open" : ""}`}
                          onClick={() => setOpenRank(isOpen ? null : r.rank)}>
                    {t.xpBtn} {isOpen ? "▴" : "▾"}
                  </button>
                </td>
              </tr>
              {isOpen && ctx && (
                <tr className="xp-row">
                  <td colSpan={8}>
                    <ExplainPanel t={t} lang={lang} ctx={ctx} rec={r} />
                  </td>
                </tr>
              )}
              </React.Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
