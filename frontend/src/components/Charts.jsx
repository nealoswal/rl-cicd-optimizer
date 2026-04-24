import React, { useMemo } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, Area, AreaChart,
} from "recharts";

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload || !payload.length) return null;
  return (
    <div style={{
      background: "#0d1220",
      border: "1px solid rgba(255,255,255,0.1)",
      borderRadius: 6,
      padding: "6px 10px",
      fontSize: 11,
      fontFamily: "'JetBrains Mono', monospace",
    }}>
      <div style={{ color: "#64748b" }}>ep {label}</div>
      <div style={{ color: payload[0].color }}>
        {typeof payload[0].value === "number" ? payload[0].value.toFixed(3) : payload[0].value}
      </div>
    </div>
  );
};

function movingAvg(data, w = 15) {
  return data.map((_, i) => {
    const slice = data.slice(Math.max(0, i - w + 1), i + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });
}

export function RewardChart({ rewards }) {
  const data = useMemo(() => {
    const ma = movingAvg(rewards, 15);
    return rewards.map((r, i) => ({ ep: i + 1, reward: r, ma: ma[i] }));
  }, [rewards]);

  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
        <defs>
          <linearGradient id="rewardGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#7c3aed" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#7c3aed" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
        <XAxis
          dataKey="ep"
          tick={{ fill: "#475569", fontSize: 10 }}
          tickLine={false}
          axisLine={false}
        />
        <YAxis
          tick={{ fill: "#475569", fontSize: 10 }}
          tickLine={false}
          axisLine={false}
        />
        <Tooltip content={<CustomTooltip />} />
        <ReferenceLine y={0} stroke="rgba(255,255,255,0.1)" strokeDasharray="4 4" />
        <Area
          type="monotone"
          dataKey="reward"
          stroke="rgba(124,58,237,0.4)"
          strokeWidth={1}
          fill="url(#rewardGrad)"
          dot={false}
          isAnimationActive={false}
        />
        <Line
          type="monotone"
          dataKey="ma"
          stroke="#7c3aed"
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function LossChart({ losses }) {
  const data = useMemo(() => {
    const nonzero = losses.filter(l => l > 0);
    const ma = movingAvg(nonzero, 10);
    return nonzero.map((l, i) => ({ step: i + 1, loss: l, ma: ma[i] }));
  }, [losses]);

  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
        <defs>
          <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#00d4ff" stopOpacity={0.15} />
            <stop offset="95%" stopColor="#00d4ff" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
        <XAxis
          dataKey="step"
          tick={{ fill: "#475569", fontSize: 10 }}
          tickLine={false}
          axisLine={false}
        />
        <YAxis
          tick={{ fill: "#475569", fontSize: 10 }}
          tickLine={false}
          axisLine={false}
          scale="log"
          domain={["auto", "auto"]}
          allowDataOverflow
        />
        <Tooltip content={<CustomTooltip />} />
        <Area
          type="monotone"
          dataKey="loss"
          stroke="rgba(0,212,255,0.2)"
          strokeWidth={1}
          fill="url(#lossGrad)"
          dot={false}
          isAnimationActive={false}
        />
        <Line
          type="monotone"
          dataKey="ma"
          stroke="#00d4ff"
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function ComparisonChart({ data }) {
  const chartData = useMemo(() => {
    if (!data) return [];
    return [
      { name: "RL Agent", reward: data.rl_agent?.mean_reward || 0, fill: "#7c3aed" },
      { name: "Risk Thresh.", reward: data.risk_threshold?.mean_reward || 0, fill: "#00d4ff" },
      { name: "Always Partial", reward: data.always_partial?.mean_reward || 0, fill: "#f59e0b" },
      { name: "Always Full", reward: data.always_full?.mean_reward || 0, fill: "#ef4444" },
    ];
  }, [data]);

  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={[]} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
      </AreaChart>
    </ResponsiveContainer>
  );
}
