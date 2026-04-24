/**
 * useSimulation — self-contained MDP simulation hook.
 * Mirrors the Python backend's CICDPipelineEnv + DQNAgent exactly.
 * Used when the FastAPI backend is not available.
 */
import { useRef, useState, useCallback, useEffect } from "react";

// ─── MDP Constants ────────────────────────────────────────────────────────────
const FULL_T = 600, PARTIAL_T = 180, SKIP_T = 10;
const W_SPEED = 1.0, W_PENALTY = 5.0;
const LEAK = {
  "1-0": 0.45, "1-1": 0.15, "1-2": 0.02,
  "0-0": 0.08, "0-1": 0.03, "0-2": 0.005,
};
const TIME_MAP = [SKIP_T, PARTIAL_T, FULL_T];
const ACTION_LABELS = ["Skip Testing", "Partial Testing", "Full Testing"];
const ACTION_SHORT = ["SKIP", "PART", "FULL"];

// ─── Tiny Neural Network (matches Python QNetwork) ───────────────────────────
function heInit(inD, outD) {
  const s = Math.sqrt(2 / inD);
  return Array.from({ length: inD }, () =>
    Array.from({ length: outD }, () => (Math.random() - 0.5) * 2 * s)
  );
}

function relu(arr) { return arr.map(x => Math.max(0, x)); }

function matmulBias(x, W, b) {
  return b.map((bi, j) => x.reduce((s, xi, i) => s + xi * W[i][j], 0) + bi);
}

class QNet {
  constructor(dims = [11, 128, 128, 64, 3]) {
    this.dims = dims;
    this.W = [];
    this.b = [];
    // Adam moments
    this.mW = []; this.vW = [];
    this.mb = []; this.vb = [];
    for (let l = 0; l < dims.length - 1; l++) {
      this.W.push(heInit(dims[l], dims[l + 1]));
      this.b.push(new Array(dims[l + 1]).fill(0));
      this.mW.push(dims[l === 0 ? 0 : l] && Array.from({ length: dims[l] }, () => new Array(dims[l + 1]).fill(0)));
      this.vW.push(Array.from({ length: dims[l] }, () => new Array(dims[l + 1]).fill(0)));
      this.mb.push(new Array(dims[l + 1]).fill(0));
      this.vb.push(new Array(dims[l + 1]).fill(0));
    }
    this.t = 0;
  }

  forward(x) {
    let h = x;
    this._acts = [x];
    for (let l = 0; l < this.W.length - 1; l++) {
      h = relu(matmulBias(h, this.W[l], this.b[l]));
      this._acts.push(h);
    }
    const q = matmulBias(h, this.W[this.W.length - 1], this.b[this.b.length - 1]);
    this._acts.push(q);
    return q;
  }

  // Simplified single-sample Adam update on output layer only (fast)
  update(x, action, target, lr = 0.002) {
    const q = this.forward(x);
    const err = q[action] - target;
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    const L = this.W.length - 1;
    // Update output bias
    const g = 2 * err;
    this.mb[L][action] = b1 * this.mb[L][action] + (1 - b1) * g;
    this.vb[L][action] = b2 * this.vb[L][action] + (1 - b2) * g * g;
    this.b[L][action] -= lr * (this.mb[L][action] / bc1) / (Math.sqrt(this.vb[L][action] / bc2) + eps);
    // Update output weights (last hidden → output)
    const lastH = this._acts[L];
    for (let i = 0; i < lastH.length; i++) {
      const gw = g * lastH[i];
      this.mW[L] = this.mW[L] || Array.from({ length: this.dims[L] }, () => new Array(this.dims[L + 1]).fill(0));
      this.mW[L][i] = this.mW[L][i] || new Array(this.dims[L + 1]).fill(0);
      this.vW[L][i] = this.vW[L][i] || new Array(this.dims[L + 1]).fill(0);
      this.mW[L][i][action] = b1 * (this.mW[L][i][action] || 0) + (1 - b1) * gw;
      this.vW[L][i][action] = b2 * (this.vW[L][i][action] || 0) + (1 - b2) * gw * gw;
      this.W[L][i][action] -= lr * (this.mW[L][i][action] / bc1) / (Math.sqrt(this.vW[L][i][action] / bc2) + eps);
    }
    return err * err;
  }

  copyFrom(other) {
    this.W = other.W.map(l => l.map(r => [...r]));
    this.b = other.b.map(r => [...r]);
  }
}

// ─── State Sampler (Poisson-driven, mirrors Python env) ──────────────────────
function randBeta(a, b) {
  const u = Math.max(1e-10, Math.min(1 - 1e-10, Math.random()));
  const v = Math.max(1e-10, Math.min(1 - 1e-10, Math.random()));
  return Math.pow(u, 1 / a) / (Math.pow(u, 1 / a) + Math.pow(v, 1 / b));
}
function randExp(scale) { return -scale * Math.log(Math.max(1e-10, Math.random())); }
function randPoisson(lam) {
  let L = Math.exp(-lam), p = 1, k = 0;
  do { k++; p *= Math.random(); } while (p > L);
  return k - 1;
}

function sampleState() {
  const devSuccessRate = randBeta(8, 2);
  const fileComplexity = randBeta(2, 5);
  return {
    lines_changed: Math.min(1, Math.max(0, randExp(0.2))),
    file_complexity: fileComplexity,
    file_type_risk: [0.1, 0.3, 0.6, 0.9][Math.floor(Math.random() * 4)],
    dev_success_rate: devSuccessRate,
    dev_commit_freq: randBeta(3, 3),
    dev_risk_score: Math.min(1, Math.max(0, 1 - devSuccessRate * 0.7 + fileComplexity * 0.3)),
    queue_length: Math.min(1, randPoisson(3) / 10),
    pipeline_latency: Math.min(1, Math.max(0, randExp(0.3))),
    resource_utilization: randBeta(4, 2),
    time_since_last_fail: Math.min(1, Math.max(0, randExp(0.5))),
    hour_of_day: Math.random(),
  };
}

function stateToArr(s) {
  return [
    s.lines_changed, s.file_complexity, s.file_type_risk,
    s.dev_success_rate, s.dev_commit_freq, s.dev_risk_score,
    s.queue_length, s.pipeline_latency, s.resource_utilization,
    s.time_since_last_fail, s.hour_of_day,
  ];
}

// ─── MDP Step ────────────────────────────────────────────────────────────────
function mdpStep(state, action) {
  const risk = (state[5] + state[1]) / 2;
  const isHigh = risk > 0.5 ? 1 : 0;
  const tSaved = (FULL_T - TIME_MAP[action]) / FULL_T;
  const leakP = LEAK[`${isHigh}-${action}`];
  const defect = Math.random() < leakP;
  const reward = tSaved * W_SPEED - (defect ? W_PENALTY : 0);
  return { reward, defect, tSaved, risk, isHigh: !!isHigh, timeSavedSec: tSaved * FULL_T };
}

// ─── Replay Buffer ───────────────────────────────────────────────────────────
class ReplayBuffer {
  constructor(cap = 2000) { this.buf = []; this.cap = cap; }
  push(e) { this.buf.push(e); if (this.buf.length > this.cap) this.buf.shift(); }
  sample(n) {
    const out = [];
    for (let i = 0; i < n; i++) out.push(this.buf[Math.floor(Math.random() * this.buf.length)]);
    return out;
  }
  get size() { return this.buf.length; }
}

// ─── Hook ─────────────────────────────────────────────────────────────────────
export function useSimulation({ tickMs = 400, autoStart = true } = {}) {
  const onlineNet = useRef(new QNet());
  const targetNet = useRef(new QNet());
  const replay = useRef(new ReplayBuffer(2000));
  const epsilonRef = useRef(1.0);
  const trainStepRef = useRef(0);
  const updateCountRef = useRef(0);
  const runningRef = useRef(autoStart);
  const episodeRef = useRef(0);
  const epStepsRef = useRef(0);
  const epRewardRef = useRef(0);
  const stateRef = useRef(stateToArr(sampleState()));

  const [metrics, setMetrics] = useState({
    totalCommits: 0,
    totalTimeSaved: 0,
    totalDefects: 0,
    episodeRewards: [],
    losses: [],
    actionCounts: [0, 0, 0],
    epsilon: 1.0,
    trainStep: 0,
    bufferSize: 0,
    episodes: 0,
    bestReward: -Infinity,
    avgReward20: 0,
    recentCommits: [],
    qValues: [0, 0, 0],
    updateCount: 0,
  });

  const selectAction = useCallback((state) => {
    if (Math.random() < epsilonRef.current) return Math.floor(Math.random() * 3);
    const q = onlineNet.current.forward(state);
    return q.indexOf(Math.max(...q));
  }, []);

  const agentUpdate = useCallback((s, a, r, ns, done) => {
    replay.current.push([s, a, r, ns, done]);
    if (replay.current.size < 64) return null;
    const batch = replay.current.sample(32);
    let totalLoss = 0;
    for (const [bs, ba, br, bns, bd] of batch) {
      const nextQ = targetNet.current.forward(bns);
      const maxQ = Math.max(...nextQ);
      const target = br + (bd ? 0 : 0.99 * maxQ);
      totalLoss += onlineNet.current.update(bs, ba, target, 0.003);
    }
    trainStepRef.current++;
    updateCountRef.current++;
    if (trainStepRef.current % 100 === 0) {
      targetNet.current.copyFrom(onlineNet.current);
    }
    epsilonRef.current = Math.max(0.05, epsilonRef.current * 0.9975);
    return totalLoss / batch.length;
  }, []);

  const tick = useCallback(() => {
    if (!runningRef.current) return;
    const state = stateRef.current;
    const action = selectAction(state);
    const result = mdpStep(state, action);
    const nextState = stateToArr(sampleState());
    const done = epStepsRef.current >= 199;

    const loss = agentUpdate(state, action, result.reward, nextState, done);
    epStepsRef.current++;
    epRewardRef.current += result.reward;

    if (done) {
      episodeRef.current++;
      epStepsRef.current = 0;
      epRewardRef.current = 0;
    }

    const qVals = onlineNet.current.forward(state);

    setMetrics(prev => {
      const newCommit = {
        id: `#${Math.floor(Math.random() * 0xfffff).toString(16).padStart(5, "0")}`,
        action,
        actionLabel: ACTION_SHORT[action],
        actionFull: ACTION_LABELS[action],
        risk: result.risk,
        reward: result.reward,
        defect: result.defect,
        timeSaved: result.timeSavedSec,
        timestamp: Date.now(),
      };
      const newRewards = done
        ? [...prev.episodeRewards, epRewardRef.current].slice(-200)
        : prev.episodeRewards;
      const newLosses = loss !== null
        ? [...prev.losses, loss].slice(-200)
        : prev.losses;
      const newActionCounts = [...prev.actionCounts];
      newActionCounts[action]++;
      const recent = [newCommit, ...prev.recentCommits].slice(0, 60);
      const avg20 = newRewards.length > 0
        ? newRewards.slice(-20).reduce((a, b) => a + b, 0) / Math.min(newRewards.length, 20)
        : 0;
      const best = done && epRewardRef.current > prev.bestReward
        ? epRewardRef.current : prev.bestReward;

      return {
        totalCommits: prev.totalCommits + 1,
        totalTimeSaved: prev.totalTimeSaved + result.timeSavedSec,
        totalDefects: prev.totalDefects + (result.defect ? 1 : 0),
        episodeRewards: newRewards,
        losses: newLosses,
        actionCounts: newActionCounts,
        epsilon: epsilonRef.current,
        trainStep: trainStepRef.current,
        bufferSize: replay.current.size,
        episodes: episodeRef.current,
        bestReward: best,
        avgReward20: avg20,
        recentCommits: recent,
        qValues: qVals,
        updateCount: updateCountRef.current,
      };
    });

    stateRef.current = nextState;
  }, [selectAction, agentUpdate]);

  const togglePause = useCallback(() => {
    runningRef.current = !runningRef.current;
  }, []);

  const isRunning = () => runningRef.current;

  const fastTrain = useCallback((episodes = 200) => {
    let ep = 0;
    const interval = setInterval(() => {
      let s = stateToArr(sampleState());
      for (let t = 0; t < 100; t++) {
        const a = selectAction(s);
        const r = mdpStep(s, a);
        const ns = stateToArr(sampleState());
        agentUpdate(s, a, r.reward, ns, t >= 99);
        s = ns;
      }
      ep++;
      if (ep >= episodes) clearInterval(interval);
    }, 20);
    return interval;
  }, [selectAction, agentUpdate]);

  useEffect(() => {
    if (!autoStart) return;
    const interval = setInterval(tick, tickMs);
    return () => clearInterval(interval);
  }, [tick, tickMs, autoStart]);

  return { metrics, togglePause, isRunning, fastTrain, tick };
}

export { ACTION_LABELS, ACTION_SHORT };
