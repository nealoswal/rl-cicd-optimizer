import React, { useState } from "react";

function ConfigRow({ label, value, min, max, step, onChange, description }) {
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        marginBottom: 4,
      }}>
        <span style={{ fontSize: 11, color: "#94a3b8" }}>{label}</span>
        <span style={{
          fontSize: 12,
          color: "#e2e8f0",
          fontFamily: "'JetBrains Mono', monospace",
          background: "rgba(255,255,255,0.05)",
          padding: "1px 7px",
          borderRadius: 3,
        }}>
          {value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={e => onChange(parseFloat(e.target.value))}
        style={{ width: "100%", accentColor: "#7c3aed" }}
      />
      {description && (
        <div style={{ fontSize: 10, color: "#334155", marginTop: 2 }}>{description}</div>
      )}
    </div>
  );
}

export function TrainingControls({
  metrics, onTrain, onInject, onPause, paused,
  trainingActive, trainingProgress,
}) {
  const [config, setConfig] = useState({
    episodes: 200,
    lr: 0.003,
    gamma: 0.99,
    epsilonDecay: 0.9975,
    batchSize: 32,
  });

  const { totalCommits, totalTimeSaved, totalDefects, episodes, trainStep, epsilon } = metrics;

  function StatBox({ label, value, color = "#94a3b8" }) {
    return (
      <div style={{
        background: "rgba(255,255,255,0.03)",
        border: "1px solid rgba(255,255,255,0.06)",
        borderRadius: 6,
        padding: "10px 12px",
      }}>
        <div style={{ fontSize: 9, color: "#475569", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: 5, fontWeight: 600 }}>
          {label}
        </div>
        <div style={{
          fontSize: 18,
          fontWeight: 700,
          color,
          fontFamily: "'JetBrains Mono', monospace",
        }}>
          {value}
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 20 }}>

      {/* Hyperparameter tuning */}
      <div>
        <div style={{
          fontSize: 10, color: "#475569", textTransform: "uppercase",
          letterSpacing: "0.1em", fontWeight: 600, marginBottom: 12,
          fontFamily: "'JetBrains Mono', monospace",
        }}>
          Hyperparameters
        </div>
        <ConfigRow
          label="Training Episodes"
          value={config.episodes}
          min={50} max={500} step={50}
          onChange={v => setConfig(c => ({ ...c, episodes: v }))}
          description="Number of episodes per training run"
        />
        <ConfigRow
          label="Learning Rate"
          value={config.lr}
          min={0.0001} max={0.01} step={0.0001}
          onChange={v => setConfig(c => ({ ...c, lr: v }))}
          description="Adam optimizer learning rate"
        />
        <ConfigRow
          label="Discount Factor γ"
          value={config.gamma}
          min={0.8} max={1.0} step={0.01}
          onChange={v => setConfig(c => ({ ...c, gamma: v }))}
          description="Future reward discounting"
        />
        <ConfigRow
          label="ε Decay Rate"
          value={config.epsilonDecay}
          min={0.99} max={0.9999} step={0.0001}
          onChange={v => setConfig(c => ({ ...c, epsilonDecay: v }))}
          description="Exploration-exploitation decay"
        />
      </div>

      {/* Session stats */}
      <div>
        <div style={{
          fontSize: 10, color: "#475569", textTransform: "uppercase",
          letterSpacing: "0.1em", fontWeight: 600, marginBottom: 12,
          fontFamily: "'JetBrains Mono', monospace",
        }}>
          Session Statistics
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 12 }}>
          <StatBox label="Episodes" value={episodes?.toLocaleString() || "0"} color="#00d4ff" />
          <StatBox label="Train Steps" value={trainStep?.toLocaleString() || "0"} color="#7c3aed" />
          <StatBox label="Commits" value={totalCommits?.toLocaleString() || "0"} color="#10b981" />
          <StatBox
            label="ε Current"
            value={(epsilon || 1).toFixed(3)}
            color={epsilon < 0.2 ? "#10b981" : epsilon < 0.6 ? "#f59e0b" : "#ef4444"}
          />
        </div>

        {/* Epsilon phase indicator */}
        <div style={{
          padding: "8px 10px",
          background: "rgba(255,255,255,0.03)",
          borderRadius: 5,
          border: "1px solid rgba(255,255,255,0.06)",
          fontSize: 11,
          color: "#94a3b8",
        }}>
          <div style={{ marginBottom: 4, fontSize: 10, color: "#475569" }}>Agent phase</div>
          {epsilon > 0.7 ? (
            <span style={{ color: "#ef4444" }}>🔴 Exploration — random actions dominate</span>
          ) : epsilon > 0.3 ? (
            <span style={{ color: "#f59e0b" }}>🟡 Transition — learning from experience</span>
          ) : (
            <span style={{ color: "#10b981" }}>🟢 Exploitation — policy driving decisions</span>
          )}
        </div>
      </div>

      {/* Action buttons */}
      <div>
        <div style={{
          fontSize: 10, color: "#475569", textTransform: "uppercase",
          letterSpacing: "0.1em", fontWeight: 600, marginBottom: 12,
          fontFamily: "'JetBrains Mono', monospace",
        }}>
          Controls
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {/* Train button */}
          <button
            onClick={onTrain}
            disabled={trainingActive}
            style={{
              padding: "10px 16px",
              background: trainingActive
                ? "rgba(124,58,237,0.3)"
                : "linear-gradient(135deg, #7c3aed, #00d4ff)",
              border: "none",
              borderRadius: 6,
              color: "white",
              fontSize: 12,
              fontWeight: 600,
              cursor: trainingActive ? "not-allowed" : "pointer",
              fontFamily: "'DM Sans', sans-serif",
              letterSpacing: "0.04em",
              position: "relative",
              overflow: "hidden",
            }}
          >
            {trainingActive ? (
              <span>Training... {trainingProgress}%</span>
            ) : (
              `Fast Train (${config.episodes} episodes)`
            )}
            {trainingActive && (
              <div style={{
                position: "absolute",
                bottom: 0, left: 0,
                height: 3,
                background: "rgba(255,255,255,0.5)",
                width: `${trainingProgress}%`,
                transition: "width 0.3s ease",
              }} />
            )}
          </button>

          <button
            onClick={onInject}
            style={{
              padding: "9px 16px",
              background: "rgba(255,255,255,0.05)",
              border: "1px solid rgba(255,255,255,0.08)",
              borderRadius: 6,
              color: "#94a3b8",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
              fontFamily: "'DM Sans', sans-serif",
            }}
          >
            Inject Single Commit
          </button>

          <button
            onClick={onPause}
            style={{
              padding: "9px 16px",
              background: paused
                ? "rgba(16,185,129,0.1)"
                : "rgba(255,255,255,0.05)",
              border: paused
                ? "1px solid rgba(16,185,129,0.3)"
                : "1px solid rgba(255,255,255,0.08)",
              borderRadius: 6,
              color: paused ? "#10b981" : "#94a3b8",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
              fontFamily: "'DM Sans', sans-serif",
            }}
          >
            {paused ? "▶ Resume Simulation" : "⏸ Pause Simulation"}
          </button>

          {/* Architecture info */}
          <div style={{
            marginTop: 8,
            padding: "8px 10px",
            background: "rgba(0,0,0,0.3)",
            borderRadius: 5,
            fontSize: 10,
            color: "#334155",
            fontFamily: "'JetBrains Mono', monospace",
            lineHeight: 1.7,
          }}>
            <div style={{ color: "#475569", marginBottom: 4 }}>Network Architecture</div>
            <div>Input: ℝ¹¹ (state features)</div>
            <div>Hidden: 128 → 128 → 64 (ReLU)</div>
            <div>Output: ℝ³ (Q-values per action)</div>
            <div>Optimizer: Adam (β₁=0.9, β₂=0.999)</div>
            <div>Replay buffer: 2,000 transitions</div>
            <div>Target sync: every 100 steps</div>
          </div>
        </div>
      </div>
    </div>
  );
}
