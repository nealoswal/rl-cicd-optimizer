import React, { useRef, useEffect } from "react";

const ACTION_COLORS = {
  SKIP: { bg: "rgba(16,185,129,0.12)", border: "rgba(16,185,129,0.3)", text: "#10b981" },
  PART: { bg: "rgba(245,158,11,0.12)", border: "rgba(245,158,11,0.3)", text: "#f59e0b" },
  FULL: { bg: "rgba(239,68,68,0.12)", border: "rgba(239,68,68,0.3)", text: "#ef4444" },
};

function riskColor(r) {
  if (r > 0.6) return "#ef4444";
  if (r > 0.35) return "#f59e0b";
  return "#10b981";
}

function CommitNode({ commit }) {
  const col = ACTION_COLORS[commit.actionLabel] || ACTION_COLORS.FULL;
  return (
    <div style={{
      minWidth: 88,
      padding: "8px 10px",
      borderRight: "1px solid rgba(255,255,255,0.06)",
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      gap: 5,
      animation: "slideUp 0.35s ease forwards",
    }}>
      <span style={{
        fontSize: 9,
        padding: "2px 7px",
        borderRadius: 3,
        fontWeight: 700,
        letterSpacing: "0.05em",
        background: col.bg,
        border: `1px solid ${col.border}`,
        color: col.text,
        fontFamily: "'JetBrains Mono', monospace",
      }}>
        {commit.actionLabel}
      </span>
      <span style={{
        fontSize: 9,
        color: "#475569",
        fontFamily: "'JetBrains Mono', monospace",
      }}>
        {commit.id}
      </span>
      {/* Risk bar */}
      <div style={{
        width: 44,
        height: 3,
        background: "rgba(255,255,255,0.08)",
        borderRadius: 2,
        overflow: "hidden",
      }}>
        <div style={{
          width: `${(commit.risk * 100).toFixed(0)}%`,
          height: "100%",
          background: riskColor(commit.risk),
          borderRadius: 2,
        }} />
      </div>
      <span style={{ fontSize: 9, color: "#475569" }}>
        {(commit.risk * 100).toFixed(0)}% risk
      </span>
    </div>
  );
}

export function PipelineFeed({ commits }) {
  const scrollRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollLeft = scrollRef.current.scrollWidth;
    }
  }, [commits.length]);

  const actionCounts = commits.reduce((acc, c) => {
    acc[c.actionLabel] = (acc[c.actionLabel] || 0) + 1;
    return acc;
  }, {});
  const total = commits.length || 1;
  const skipPct = ((actionCounts.SKIP || 0) / total * 100).toFixed(0);
  const partPct = ((actionCounts.PART || 0) / total * 100).toFixed(0);
  const fullPct = ((actionCounts.FULL || 0) / total * 100).toFixed(0);

  return (
    <div>
      {/* Stream track */}
      <div
        ref={scrollRef}
        style={{
          height: 80,
          background: "rgba(0,0,0,0.3)",
          borderRadius: 6,
          display: "flex",
          alignItems: "center",
          overflowX: "auto",
          overflowY: "hidden",
          scrollbarWidth: "none",
        }}
      >
        {commits.length === 0 ? (
          <div style={{ padding: 20, color: "#475569", fontSize: 11 }}>
            Waiting for commits...
          </div>
        ) : (
          commits.slice(-24).map((c, i) => (
            <CommitNode key={`${c.id}-${i}`} commit={c} />
          ))
        )}
      </div>

      {/* Legend + distribution bar */}
      <div style={{ marginTop: 10, display: "flex", gap: 20, alignItems: "center" }}>
        {[
          { label: "Skip — no risk", color: "#10b981" },
          { label: "Partial — medium risk", color: "#f59e0b" },
          { label: "Full — high risk", color: "#ef4444" },
        ].map(({ label, color }) => (
          <div key={label} style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, color: "#94a3b8" }}>
            <span style={{ width: 8, height: 8, borderRadius: 2, background: color, display: "inline-block" }} />
            {label}
          </div>
        ))}
      </div>

      {/* Stacked bar */}
      <div style={{
        display: "flex",
        height: 18,
        borderRadius: 3,
        overflow: "hidden",
        gap: 2,
        marginTop: 8,
      }}>
        {[
          { pct: skipPct, color: "#10b981", label: `SKIP ${skipPct}%` },
          { pct: partPct, color: "#f59e0b", label: `PART ${partPct}%` },
          { pct: fullPct, color: "#ef4444", label: `FULL ${fullPct}%` },
        ].map(({ pct, color, label }) => (
          <div key={label} style={{
            flex: parseInt(pct) || 1,
            background: color,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: 9,
            fontWeight: 700,
            color: "white",
            fontFamily: "'JetBrains Mono', monospace",
            letterSpacing: "0.05em",
            transition: "flex 0.5s ease",
            minWidth: 0,
          }}>
            {parseInt(pct) > 10 ? label : ""}
          </div>
        ))}
      </div>

      <style>{`
        @keyframes slideUp {
          from { opacity: 0; transform: translateY(6px); }
          to { opacity: 1; transform: translateY(0); }
        }
      `}</style>
    </div>
  );
}
