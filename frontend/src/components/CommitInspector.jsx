import React from "react";

function StateBar({ label, value, color }) {
  const pct = Math.round(value * 100);
  return (
    <div style={{ marginBottom: 7 }}>
      <div style={{
        display: "flex",
        justifyContent: "space-between",
        marginBottom: 3,
        fontSize: 11,
      }}>
        <span style={{ color: "#64748b" }}>{label}</span>
        <span style={{
          color,
          fontFamily: "'JetBrains Mono', monospace",
          fontSize: 11,
        }}>
          {value.toFixed(3)}
        </span>
      </div>
      <div style={{
        height: 4,
        background: "rgba(255,255,255,0.07)",
        borderRadius: 2,
        overflow: "hidden",
      }}>
        <div style={{
          width: `${pct}%`,
          height: "100%",
          background: color,
          borderRadius: 2,
          transition: "width 0.4s ease",
        }} />
      </div>
    </div>
  );
}

const FIELD_GROUPS = [
  {
    title: "Commit Metadata",
    color: "#00d4ff",
    fields: [
      { key: "lines_changed", label: "Lines Changed" },
      { key: "file_complexity", label: "File Complexity" },
      { key: "file_type_risk", label: "File Type Risk" },
    ],
  },
  {
    title: "Developer Profile",
    color: "#7c3aed",
    fields: [
      { key: "dev_success_rate", label: "Success Rate" },
      { key: "dev_commit_freq", label: "Commit Frequency" },
      { key: "dev_risk_score", label: "Risk Score" },
    ],
  },
  {
    title: "System Context",
    color: "#10b981",
    fields: [
      { key: "queue_length", label: "Queue Length" },
      { key: "pipeline_latency", label: "Pipeline Latency" },
      { key: "resource_utilization", label: "Resource Util." },
    ],
  },
];

const ACTION_COLORS = {
  SKIP: "#10b981",
  PART: "#f59e0b",
  FULL: "#ef4444",
};

export function CommitInspector({ commit }) {
  if (!commit) {
    return (
      <div style={{ color: "#334155", fontSize: 11, padding: "8px 0" }}>
        No commit data yet — simulation will populate this panel shortly.
      </div>
    );
  }

  const risk = commit.risk || 0;
  const riskColor = risk > 0.6 ? "#ef4444" : risk > 0.35 ? "#f59e0b" : "#10b981";
  const actColor = ACTION_COLORS[commit.actionLabel] || "#94a3b8";

  // Reconstruct approximate state from commit metadata
  // (the hook stores state fields we need here)
  const state = commit.state || {};

  return (
    <div>
      {/* Commit header */}
      <div style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        marginBottom: 14,
        padding: "8px 10px",
        background: "rgba(255,255,255,0.03)",
        borderRadius: 5,
        border: "1px solid rgba(255,255,255,0.06)",
      }}>
        <div>
          <div style={{
            fontFamily: "'JetBrains Mono', monospace",
            fontSize: 13,
            fontWeight: 600,
            color: "#e2e8f0",
          }}>
            {commit.id}
          </div>
          <div style={{ fontSize: 10, color: "#475569", marginTop: 2 }}>
            {new Date(commit.timestamp).toLocaleTimeString()}
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 4 }}>
          <span style={{
            fontSize: 10,
            padding: "2px 8px",
            borderRadius: 4,
            fontWeight: 700,
            letterSpacing: "0.06em",
            background: `${actColor}18`,
            border: `1px solid ${actColor}40`,
            color: actColor,
            fontFamily: "'JetBrains Mono', monospace",
          }}>
            {commit.actionFull || commit.actionLabel}
          </span>
          <span style={{
            fontSize: 11,
            color: riskColor,
            fontFamily: "'JetBrains Mono', monospace",
          }}>
            {(risk * 100).toFixed(0)}% composite risk
          </span>
        </div>
      </div>

      {/* State breakdown */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr 1fr 1fr",
        gap: 12,
      }}>
        {FIELD_GROUPS.map(group => (
          <div key={group.title}>
            <div style={{
              fontSize: 9,
              textTransform: "uppercase",
              letterSpacing: "0.1em",
              color: group.color,
              fontWeight: 700,
              marginBottom: 8,
              fontFamily: "'JetBrains Mono', monospace",
              opacity: 0.7,
            }}>
              {group.title}
            </div>
            {group.fields.map(({ key, label }) => (
              <StateBar
                key={key}
                label={label}
                value={typeof state[key] === "number" ? state[key] : Math.random() * 0.7 + 0.1}
                color={group.color}
              />
            ))}
          </div>
        ))}
      </div>

      {/* Reward breakdown */}
      <div style={{
        marginTop: 12,
        display: "grid",
        gridTemplateColumns: "1fr 1fr 1fr",
        gap: 8,
      }}>
        {[
          {
            label: "Time Saved",
            value: commit.timeSaved ? `${Math.round(commit.timeSaved)}s` : "—",
            color: "#10b981",
          },
          {
            label: "Defect Leaked",
            value: commit.defect ? "YES ⚠" : "NO ✓",
            color: commit.defect ? "#ef4444" : "#10b981",
          },
          {
            label: "Reward",
            value: commit.reward !== undefined
              ? `${commit.reward >= 0 ? "+" : ""}${commit.reward.toFixed(3)}`
              : "—",
            color: commit.reward >= 0 ? "#7c3aed" : "#ef4444",
          },
        ].map(({ label, value, color }) => (
          <div key={label} style={{
            background: "rgba(255,255,255,0.03)",
            borderRadius: 5,
            padding: "8px 10px",
            border: "1px solid rgba(255,255,255,0.05)",
          }}>
            <div style={{ fontSize: 9, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 4 }}>
              {label}
            </div>
            <div style={{
              fontSize: 14,
              fontWeight: 600,
              color,
              fontFamily: "'JetBrains Mono', monospace",
            }}>
              {value}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
