import React, { useMemo } from "react";

function fmtTime(sec) {
  if (sec >= 3600) return `${(sec / 3600).toFixed(1)}h`;
  if (sec >= 60) return `${Math.round(sec / 60)}m`;
  return `${Math.round(sec)}s`;
}

/**
 * Computes baseline metrics from the running simulation metrics.
 * Approximates "always full" and "always partial" from action distribution.
 */
function computeComparison(metrics) {
  const { actionCounts, totalCommits, totalTimeSaved, totalDefects, avgReward20 } = metrics;
  const total = totalCommits || 1;

  // RL Agent (live)
  const rlReward = avgReward20;
  const rlTimeSaved = totalTimeSaved / Math.max(metrics.episodes, 1);
  const rlDefects = totalDefects / Math.max(metrics.episodes, 1);

  // Simulated baselines (analytical approximation matching the MDP)
  const avgSteps = 200;
  // always_full: 0 time saved, leaks ~= P(defect|full)*(0.5*0.02 + 0.5*0.005)*steps
  const fullDefectsPerEp = avgSteps * (0.5 * 0.02 + 0.5 * 0.005);
  const fullReward = 0 * 1.0 - fullDefectsPerEp * 5.0;

  // always_partial: tSaved = (600-180)/600 = 0.7, defects = (0.5*0.15+0.5*0.03)*steps
  const partialTSaved = 0.7 * 600;
  const partialDefects = avgSteps * (0.5 * 0.15 + 0.5 * 0.03);
  const partialReward = 0.7 * avgSteps - partialDefects * 5.0;

  // risk_threshold: mix of skip/partial/full at ~33% each
  const threshDefects = avgSteps * (
    0.33 * (0.5 * 0.45 + 0.5 * 0.08) +
    0.33 * (0.5 * 0.15 + 0.5 * 0.03) +
    0.33 * (0.5 * 0.02 + 0.5 * 0.005)
  );
  const threshTSaved = avgSteps * (0.33 * 0.983 + 0.33 * 0.7 + 0.33 * 0);
  const threshReward = threshTSaved / avgSteps - threshDefects * 5.0 / avgSteps;

  return [
    {
      name: "RL Agent",
      tag: "LIVE",
      tagColor: "#00d4ff",
      reward: rlReward,
      timeSavedPerEp: rlTimeSaved,
      defectsPerEp: rlDefects,
      highlight: true,
    },
    {
      name: "Risk Threshold",
      tag: null,
      reward: threshReward * avgSteps / 200,
      timeSavedPerEp: threshTSaved / (200 / avgSteps),
      defectsPerEp: threshDefects / (200 / avgSteps),
    },
    {
      name: "Always Partial",
      tag: null,
      reward: partialReward / (200 / avgSteps),
      timeSavedPerEp: partialTSaved,
      defectsPerEp: partialDefects,
    },
    {
      name: "Always Full",
      tag: null,
      reward: fullReward / (200 / avgSteps),
      timeSavedPerEp: 0,
      defectsPerEp: fullDefectsPerEp,
      dimmed: true,
    },
  ];
}

export function BaselineComparison({ metrics }) {
  const rows = useMemo(() => computeComparison(metrics), [metrics]);

  return (
    <div>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <thead>
          <tr>
            {["Policy", "Avg Reward", "Time Saved/ep", "Defects/ep"].map(h => (
              <th key={h} style={{
                fontSize: 10,
                textTransform: "uppercase",
                letterSpacing: "0.08em",
                color: "#334155",
                padding: "5px 8px",
                textAlign: h === "Policy" ? "left" : "right",
                borderBottom: "1px solid rgba(255,255,255,0.06)",
                fontWeight: 600,
                fontFamily: "'JetBrains Mono', monospace",
              }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} style={{
              background: row.highlight ? "rgba(0,212,255,0.04)" : "transparent",
              opacity: row.dimmed ? 0.6 : 1,
            }}>
              <td style={{
                padding: "7px 8px",
                fontSize: 12,
                color: row.highlight ? "#e2e8f0" : "#94a3b8",
                borderBottom: "1px solid rgba(255,255,255,0.03)",
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}>
                {row.name}
                {row.tag && (
                  <span style={{
                    fontSize: 9,
                    padding: "1px 5px",
                    borderRadius: 3,
                    background: `${row.tagColor}18`,
                    border: `1px solid ${row.tagColor}40`,
                    color: row.tagColor,
                    fontWeight: 700,
                    letterSpacing: "0.05em",
                    fontFamily: "'JetBrains Mono', monospace",
                  }}>
                    {row.tag}
                  </span>
                )}
              </td>
              <td style={{
                padding: "7px 8px",
                fontSize: 12,
                color: row.reward >= 0 ? (row.highlight ? "#00d4ff" : "#10b981") : "#ef4444",
                textAlign: "right",
                fontFamily: "'JetBrains Mono', monospace",
                borderBottom: "1px solid rgba(255,255,255,0.03)",
              }}>
                {row.reward >= 0 ? "+" : ""}{row.reward.toFixed(1)}
              </td>
              <td style={{
                padding: "7px 8px",
                fontSize: 12,
                color: "#94a3b8",
                textAlign: "right",
                fontFamily: "'JetBrains Mono', monospace",
                borderBottom: "1px solid rgba(255,255,255,0.03)",
              }}>
                {fmtTime(row.timeSavedPerEp)}
              </td>
              <td style={{
                padding: "7px 8px",
                fontSize: 12,
                color: row.defectsPerEp > 10 ? "#f59e0b" : "#94a3b8",
                textAlign: "right",
                fontFamily: "'JetBrains Mono', monospace",
                borderBottom: "1px solid rgba(255,255,255,0.03)",
              }}>
                {row.defectsPerEp.toFixed(1)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {/* RL improvement highlight */}
      {metrics.totalCommits > 100 && (() => {
        const rlR = rows[0].reward;
        const fullR = rows[3].reward;
        const improvement = fullR !== 0 ? ((rlR - fullR) / Math.abs(fullR) * 100) : 0;
        return (
          <div style={{
            marginTop: 12,
            padding: "7px 10px",
            background: "rgba(16,185,129,0.06)",
            border: "1px solid rgba(16,185,129,0.15)",
            borderRadius: 5,
            fontSize: 11,
            color: "#94a3b8",
            display: "flex",
            justifyContent: "space-between",
          }}>
            <span>RL vs Always-Full:</span>
            <span style={{ color: "#10b981", fontFamily: "monospace", fontWeight: 600 }}>
              {improvement > 0 ? "+" : ""}{improvement.toFixed(0)}% reward improvement
            </span>
          </div>
        );
      })()}
    </div>
  );
}
