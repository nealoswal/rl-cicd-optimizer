import React, { useState, useCallback, useRef } from "react";
import { useSimulation, ACTION_LABELS } from "./hooks/useSimulation";
import { MetricCard } from "./components/MetricCard";
import { PipelineFeed } from "./components/PipelineFeed";
import { AgentPanel } from "./components/AgentPanel";
import { RewardChart, LossChart } from "./components/Charts";
import { DecisionLog } from "./components/DecisionLog";
import { BaselineComparison } from "./components/BaselineComparison";
import { CommitInspector } from "./components/CommitInspector";
import { TrainingControls } from "./components/TrainingControls";

function fmtTime(sec) {
  if (sec >= 3600) return `${(sec / 3600).toFixed(1)}h`;
  if (sec >= 60) return `${Math.round(sec / 60)}m`;
  return `${Math.round(sec)}s`;
}

function fmtNum(n) {
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

export default function App() {
  const { metrics, togglePause, isRunning, fastTrain, tick } = useSimulation({
    tickMs: 350,
    autoStart: true,
  });

  const [paused, setPaused] = useState(false);
  const [trainingActive, setTrainingActive] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const trainingRef = useRef(null);

  const handlePause = useCallback(() => {
    togglePause();
    setPaused(p => !p);
  }, [togglePause]);

  const handleTrain = useCallback(() => {
    if (trainingActive) return;
    setTrainingActive(true);
    setTrainingProgress(0);
    let done = 0;
    const id = setInterval(() => {
      done++;
      setTrainingProgress(Math.round((done / 200) * 100));
      if (done >= 200) {
        clearInterval(id);
        setTrainingActive(false);
        setTrainingProgress(100);
        setTimeout(() => setTrainingProgress(0), 1500);
      }
    }, 25);
    trainingRef.current = id;
    fastTrain(200);
  }, [trainingActive, fastTrain]);

  const handleInjectCommit = useCallback(() => {
    tick();
  }, [tick]);

  const leakRate = metrics.totalCommits > 0
    ? ((metrics.totalDefects / metrics.totalCommits) * 100).toFixed(1)
    : "0.0";

  const avgReward = metrics.avgReward20.toFixed(2);

  return (
    <div style={{
      background: "#0a0e1a",
      minHeight: "100vh",
      color: "#e2e8f0",
      fontFamily: "'DM Sans', system-ui, sans-serif",
      fontSize: 13,
    }}>
      {/* ── Top Bar ─────────────────────────────────────────────────── */}
      <TopBar
        paused={paused}
        trainingActive={trainingActive}
        trainingProgress={trainingProgress}
        episodes={metrics.episodes}
        onPause={handlePause}
        onTrain={handleTrain}
        onInject={handleInjectCommit}
      />

      {/* ── KPI Row ──────────────────────────────────────────────────── */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(4, 1fr)",
        gap: 1,
        background: "rgba(255,255,255,0.05)",
        borderBottom: "1px solid rgba(255,255,255,0.06)",
      }}>
        <MetricCard
          label="Commits Processed"
          value={fmtNum(metrics.totalCommits)}
          sub={`+${metrics.totalCommits} this session`}
          valueColor="#00d4ff"
        />
        <MetricCard
          label="Total Time Saved"
          value={fmtTime(metrics.totalTimeSaved)}
          sub="vs always-full testing"
          valueColor="#10b981"
        />
        <MetricCard
          label="Defects Leaked"
          value={String(metrics.totalDefects)}
          sub={`${leakRate}% leak rate`}
          valueColor={parseFloat(leakRate) > 5 ? "#f59e0b" : "#94a3b8"}
        />
        <MetricCard
          label="Avg Episode Reward"
          value={avgReward}
          sub={`best: ${metrics.bestReward > -Infinity ? metrics.bestReward.toFixed(2) : "—"}`}
          valueColor="#7c3aed"
        />
      </div>

      {/* ── Pipeline Feed ────────────────────────────────────────────── */}
      <Section label="Live Pipeline Feed — Commit Decisions">
        <PipelineFeed commits={metrics.recentCommits} />
      </Section>

      {/* ── Charts Row ───────────────────────────────────────────────── */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr 1fr",
        gap: 1,
        background: "rgba(255,255,255,0.05)",
      }}>
        <Section label="Episode Reward History">
          <div style={{ height: 180 }}>
            <RewardChart rewards={metrics.episodeRewards} />
          </div>
        </Section>
        <Section label="Training Loss (TD Error)">
          <div style={{ height: 180 }}>
            <LossChart losses={metrics.losses} />
          </div>
        </Section>
      </div>

      {/* ── Agent + Comparison ───────────────────────────────────────── */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr 1fr",
        gap: 1,
        background: "rgba(255,255,255,0.05)",
      }}>
        <Section label="RL Agent State">
          <AgentPanel metrics={metrics} />
        </Section>
        <Section label="Policy Comparison — Static vs RL">
          <BaselineComparison metrics={metrics} />
        </Section>
      </div>

      {/* ── Commit Inspector + Decision Log ──────────────────────────── */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr 1fr",
        gap: 1,
        background: "rgba(255,255,255,0.05)",
      }}>
        <Section label="Commit Inspector — Latest State">
          <CommitInspector commit={metrics.recentCommits[0]} />
        </Section>
        <Section label="Decision Log — Recent Commits">
          <DecisionLog commits={metrics.recentCommits} />
        </Section>
      </div>

      {/* ── Training Controls ────────────────────────────────────────── */}
      <Section label="Training Controls & Configuration">
        <TrainingControls
          metrics={metrics}
          onTrain={handleTrain}
          onInject={handleInjectCommit}
          onPause={handlePause}
          paused={paused}
          trainingActive={trainingActive}
          trainingProgress={trainingProgress}
        />
      </Section>

      {/* ── Footer ───────────────────────────────────────────────────── */}
      <div style={{
        borderTop: "1px solid rgba(255,255,255,0.06)",
        padding: "10px 20px",
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        fontSize: 10,
        color: "#334155",
        fontFamily: "'JetBrains Mono', monospace",
      }}>
        <span>RL-CICD-OPTIMIZER v1.0 — DQN (11→128→128→64→3) — γ=0.99 — ε-greedy</span>
        <span>MDP: S∈ℝ¹¹ · A∈{"{0,1,2}"} · R=(T_saved·W_speed)-(D_leak·W_penalty)</span>
      </div>
    </div>
  );
}

function TopBar({ paused, trainingActive, trainingProgress, episodes, onPause, onTrain, onInject }) {
  const [time, setTime] = React.useState(new Date().toLocaleTimeString());
  React.useEffect(() => {
    const id = setInterval(() => setTime(new Date().toLocaleTimeString()), 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <div style={{
      background: "rgba(13,18,32,0.98)",
      borderBottom: "1px solid rgba(255,255,255,0.07)",
      padding: "10px 20px",
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      position: "sticky",
      top: 0,
      zIndex: 100,
    }}>
      {/* Logo */}
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{
          width: 30, height: 30,
          background: "linear-gradient(135deg, #7c3aed, #00d4ff)",
          borderRadius: 7,
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 16, fontWeight: 700,
        }}>⬡</div>
        <div>
          <div style={{
            fontSize: 13, fontWeight: 600, letterSpacing: "0.06em",
            color: "#00d4ff", fontFamily: "'JetBrains Mono', monospace",
          }}>
            RL-CICD OPTIMIZER
          </div>
          <div style={{ fontSize: 10, color: "#334155" }}>
            Dynamic Risk-Aware Pipeline Scheduling
          </div>
        </div>
      </div>

      {/* Status pills */}
      <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
        <Pill color="#10b981">
          <span style={{
            width: 6, height: 6, borderRadius: "50%",
            background: "#10b981", display: "inline-block",
            marginRight: 5, animation: "pulse 1.8s ease infinite",
          }} />
          LIVE
        </Pill>
        <Pill color="#7c3aed">EP {episodes}</Pill>
        {trainingActive && (
          <Pill color="#f59e0b">TRAINING {trainingProgress}%</Pill>
        )}
        <span style={{
          fontSize: 11, color: "#334155",
          fontFamily: "'JetBrains Mono', monospace",
        }}>{time}</span>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 8 }}>
        <Btn onClick={onInject} variant="ghost">Inject Commit</Btn>
        <Btn onClick={onPause} variant="ghost">{paused ? "Resume" : "Pause"}</Btn>
        <Btn onClick={onTrain} variant="primary" disabled={trainingActive}>
          {trainingActive ? `Training ${trainingProgress}%` : "Fast Train (200ep)"}
        </Btn>
      </div>

      <style>{`@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }`}</style>
    </div>
  );
}

function Pill({ children, color }) {
  return (
    <span style={{
      padding: "3px 10px",
      borderRadius: 20,
      fontSize: 10,
      fontWeight: 700,
      letterSpacing: "0.08em",
      background: `${color}18`,
      color,
      border: `1px solid ${color}40`,
      fontFamily: "'JetBrains Mono', monospace",
      display: "flex", alignItems: "center",
    }}>
      {children}
    </span>
  );
}

function Btn({ children, onClick, variant = "ghost", disabled }) {
  const styles = {
    primary: {
      background: "linear-gradient(135deg, #7c3aed, #00d4ff)",
      color: "white",
      border: "none",
    },
    ghost: {
      background: "rgba(255,255,255,0.05)",
      color: "#94a3b8",
      border: "1px solid rgba(255,255,255,0.08)",
    },
  };
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        padding: "6px 14px",
        borderRadius: 5,
        fontSize: 11,
        fontWeight: 600,
        letterSpacing: "0.04em",
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.5 : 1,
        fontFamily: "'DM Sans', sans-serif",
        transition: "opacity 0.2s",
        ...styles[variant],
      }}
    >
      {children}
    </button>
  );
}

function Section({ label, children }) {
  return (
    <div style={{
      background: "#0a0e1a",
      padding: "16px 20px",
    }}>
      <div style={{
        fontSize: 10,
        color: "#475569",
        textTransform: "uppercase",
        letterSpacing: "0.12em",
        fontWeight: 600,
        marginBottom: 14,
        display: "flex",
        alignItems: "center",
        gap: 7,
        fontFamily: "'JetBrains Mono', monospace",
      }}>
        <span style={{
          width: 3, height: 3, borderRadius: "50%",
          background: "#00d4ff", display: "inline-block",
        }} />
        {label}
      </div>
      {children}
    </div>
  );
}
