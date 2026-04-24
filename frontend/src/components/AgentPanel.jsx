import React from "react";

function QBar({ label, value, maxVal, color }) {
  const pct = maxVal > 0 ? Math.max(0, Math.min(100, ((value - (maxVal * -2)) / (maxVal * 4)) * 100)) : 50;
  return (
    <div style={{ display: "grid", gridTemplateColumns: "60px 1fr 52px", gap: 8, alignItems: "center", marginBottom: 8 }}>
      <span style={{ fontSize: 11, color: "#94a3b8" }}>{label}</span>
      <div style={{ height: 6, background: "rgba(255,255,255,0.07)", borderRadius: 3, overflow: "hidden" }}>
        <div style={{
          width: `${pct.toFixed(1)}%`,
          height: "100%",
          background: color,
          borderRadius: 3,
          transition: "width 0.4s ease",
        }} />
      </div>
      <span style={{
        fontSize: 11,
        color: "#e2e8f0",
        textAlign: "right",
        fontFamily: "'JetBrains Mono', monospace",
      }}>
        {value >= 0 ? `+${value.toFixed(3)}` : value.toFixed(3)}
      </span>
    </div>
  );
}

function StatRow({ label, value }) {
  return (
    <div style={{
      display: "flex",
      justifyContent: "space-between",
      alignItems: "center",
      padding: "5px 0",
      borderBottom: "1px solid rgba(255,255,255,0.04)",
    }}>
      <span style={{ fontSize: 11, color: "#64748b" }}>{label}</span>
      <span style={{
        fontSize: 12,
        color: "#e2e8f0",
        fontFamily: "'JetBrains Mono', monospace",
      }}>
        {value}
      </span>
    </div>
  );
}

export function AgentPanel({ metrics }) {
  const { epsilon, trainStep, bufferSize, qValues, updateCount, episodes, losses } = metrics;
  const avgLoss = losses.length > 0
    ? losses.slice(-20).reduce((a, b) => a + b, 0) / Math.min(losses.length, 20)
    : 0;

  const qMax = Math.max(...(qValues || [0, 0, 0]).map(Math.abs), 0.1);
  const qArr = qValues || [0, 0, 0];

  return (
    <div>
      {/* Epsilon section */}
      <div style={{ marginBottom: 14 }}>
        <div style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 6,
        }}>
          <span style={{ fontSize: 11, color: "#64748b" }}>Exploration ε</span>
          <span style={{
            fontSize: 12,
            color: "#e2e8f0",
            fontFamily: "'JetBrains Mono', monospace",
          }}>
            {(epsilon || 1).toFixed(4)}
          </span>
        </div>
        <div style={{ height: 6, background: "rgba(255,255,255,0.07)", borderRadius: 3, overflow: "hidden" }}>
          <div style={{
            width: `${((epsilon || 1) * 100).toFixed(1)}%`,
            height: "100%",
            background: "linear-gradient(90deg, #7c3aed, #00d4ff)",
            borderRadius: 3,
            transition: "width 0.5s ease",
          }} />
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 3 }}>
          <span style={{ fontSize: 9, color: "#475569" }}>exploit</span>
          <span style={{ fontSize: 9, color: "#475569" }}>explore</span>
        </div>
      </div>

      {/* Stats */}
      <div style={{ marginBottom: 14 }}>
        <StatRow label="Episodes" value={episodes?.toLocaleString() || "0"} />
        <StatRow label="Train steps" value={trainStep?.toLocaleString() || "0"} />
        <StatRow label="Buffer" value={`${bufferSize || 0} / 2000`} />
        <StatRow label="Net updates" value={updateCount?.toLocaleString() || "0"} />
        <StatRow label="Target sync" value="every 100 steps" />
        <StatRow label="Avg TD loss" value={avgLoss.toFixed(4)} />
      </div>

      {/* Q-values */}
      <div>
        <div style={{
          fontSize: 10,
          color: "#475569",
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          marginBottom: 10,
          fontWeight: 600,
        }}>
          Q-values — current state
        </div>
        <QBar label="Skip" value={qArr[0]} maxVal={qMax} color="#10b981" />
        <QBar label="Partial" value={qArr[1]} maxVal={qMax} color="#f59e0b" />
        <QBar label="Full" value={qArr[2]} maxVal={qMax} color="#ef4444" />

        {/* Softmax confidence */}
        {(() => {
          const exp = qArr.map(q => Math.exp(q - Math.max(...qArr)));
          const sum = exp.reduce((a, b) => a + b, 0);
          const softmax = exp.map(e => e / sum);
          const chosen = softmax.indexOf(Math.max(...softmax));
          return (
            <div style={{
              marginTop: 8,
              padding: "6px 8px",
              background: "rgba(0,212,255,0.06)",
              border: "1px solid rgba(0,212,255,0.12)",
              borderRadius: 4,
              fontSize: 11,
              color: "#94a3b8",
            }}>
              Confidence:{" "}
              <span style={{ color: "#00d4ff", fontFamily: "monospace" }}>
                {(softmax[chosen] * 100).toFixed(1)}%
              </span>{" "}
              → {["Skip", "Partial", "Full"][chosen]}
            </div>
          );
        })()}
      </div>
    </div>
  );
}
