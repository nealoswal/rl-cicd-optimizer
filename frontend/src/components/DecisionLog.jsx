import React from "react";

const ACTION_COLORS = {
  SKIP: "#10b981",
  PART: "#f59e0b",
  FULL: "#ef4444",
};

function riskColor(r) {
  if (r > 0.6) return "#ef4444";
  if (r > 0.35) return "#f59e0b";
  return "#10b981";
}

export function DecisionLog({ commits }) {
  return (
    <div style={{ height: 220, overflowY: "auto" }}>
      {/* Header */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "64px 72px 1fr 60px",
        gap: 8,
        padding: "4px 0 8px",
        borderBottom: "1px solid rgba(255,255,255,0.06)",
        fontSize: 10,
        color: "#334155",
        fontFamily: "'JetBrains Mono', monospace",
        textTransform: "uppercase",
        letterSpacing: "0.08em",
        fontWeight: 600,
        position: "sticky",
        top: 0,
        background: "#0a0e1a",
      }}>
        <span>Time</span>
        <span>Risk</span>
        <span>Decision</span>
        <span style={{ textAlign: "right" }}>Reward</span>
      </div>

      {commits.length === 0 ? (
        <div style={{ color: "#334155", fontSize: 11, padding: "12px 0" }}>
          No decisions yet...
        </div>
      ) : (
        commits.slice(0, 40).map((c, i) => {
          const ts = new Date(c.timestamp).toLocaleTimeString("en", { hour12: false });
          const rewardStr = c.reward >= 0 ? `+${c.reward.toFixed(2)}` : c.reward.toFixed(2);
          const rewardColor = c.reward >= 0 ? "#10b981" : "#ef4444";
          const color = ACTION_COLORS[c.actionLabel] || "#94a3b8";

          return (
            <div key={i} style={{
              display: "grid",
              gridTemplateColumns: "64px 72px 1fr 60px",
              gap: 8,
              padding: "5px 0",
              borderBottom: "1px solid rgba(255,255,255,0.03)",
              alignItems: "center",
              fontSize: 11,
              animation: i === 0 ? "fadeRow 0.3s ease" : "none",
            }}>
              <span style={{
                color: "#334155",
                fontFamily: "'JetBrains Mono', monospace",
                fontSize: 10,
              }}>
                {ts}
              </span>
              <span style={{ color: riskColor(c.risk) }}>
                {(c.risk * 100).toFixed(0)}% risk
              </span>
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span style={{
                  fontSize: 9,
                  padding: "1px 5px",
                  borderRadius: 3,
                  fontWeight: 700,
                  letterSpacing: "0.05em",
                  background: `${color}18`,
                  border: `1px solid ${color}40`,
                  color,
                  fontFamily: "'JetBrains Mono', monospace",
                }}>
                  {c.actionLabel}
                </span>
                {c.defect && (
                  <span style={{ fontSize: 10, color: "#f59e0b" }}>⚠ leaked</span>
                )}
              </span>
              <span style={{
                textAlign: "right",
                color: rewardColor,
                fontFamily: "'JetBrains Mono', monospace",
                fontSize: 11,
              }}>
                {rewardStr}
              </span>
            </div>
          );
        })
      )}

      <style>{`
        @keyframes fadeRow {
          from { opacity: 0; background: rgba(0,212,255,0.04); }
          to { opacity: 1; background: transparent; }
        }
      `}</style>
    </div>
  );
}
