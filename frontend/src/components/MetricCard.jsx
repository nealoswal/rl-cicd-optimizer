import React from "react";

export function MetricCard({ label, value, sub, valueColor = "#00d4ff", icon }) {
  return (
    <div style={{
      background: "rgba(255,255,255,0.03)",
      border: "1px solid rgba(255,255,255,0.07)",
      borderRadius: 8,
      padding: "14px 16px",
    }}>
      <div style={{
        fontSize: 10,
        color: "#64748b",
        textTransform: "uppercase",
        letterSpacing: "0.1em",
        fontWeight: 600,
        marginBottom: 6,
        display: "flex",
        alignItems: "center",
        gap: 6,
      }}>
        {icon && <span style={{ fontSize: 12 }}>{icon}</span>}
        {label}
      </div>
      <div style={{
        fontSize: 26,
        fontWeight: 700,
        fontFamily: "'JetBrains Mono', monospace",
        letterSpacing: "-0.02em",
        lineHeight: 1,
        color: valueColor,
        marginBottom: 4,
      }}>
        {value}
      </div>
      {sub && (
        <div style={{ fontSize: 11, color: "#475569" }}>{sub}</div>
      )}
    </div>
  );
}
