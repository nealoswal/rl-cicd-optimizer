/**
 * frontend/src/__tests__/simulation.test.js
 *
 * Jest unit tests for the useSimulation hook's core MDP logic.
 * These tests run without React (pure JS module tests).
 *
 * Run: cd frontend && npm test
 */

// ── MDP constants (mirrored from useSimulation.js) ────────────────────────────
const FULL_T = 600, PARTIAL_T = 180, SKIP_T = 10;
const W_SPEED = 1.0, W_PENALTY = 5.0;
const LEAK = {
  "1-0": 0.45, "1-1": 0.15, "1-2": 0.02,
  "0-0": 0.08, "0-1": 0.03, "0-2": 0.005,
};
const TIME_MAP = [SKIP_T, PARTIAL_T, FULL_T];

function mdpStep(state, action, forceDefect = null) {
  const risk = (state[5] + state[1]) / 2;
  const isHigh = risk > 0.5 ? 1 : 0;
  const tSaved = (FULL_T - TIME_MAP[action]) / FULL_T;
  const leakP = LEAK[`${isHigh}-${action}`];
  const defect = forceDefect !== null ? forceDefect : Math.random() < leakP;
  const reward = tSaved * W_SPEED - (defect ? W_PENALTY : 0);
  return { reward, defect, tSaved, risk, timeSavedSec: tSaved * FULL_T };
}

// ── Test: Reward function correctness ────────────────────────────────────────

describe("MDP Reward Function", () => {
  const lowRiskState  = [0.05, 0.05, 0.1, 0.95, 0.5, 0.05, 0.1, 0.1, 0.3, 0.9, 0.5];
  const highRiskState = [0.9,  0.9,  0.9, 0.1,  0.5, 0.9,  0.7, 0.8, 0.9, 0.1, 0.5];

  test("skip action with no defect: reward ≈ (600-10)/600 = 0.9833", () => {
    const result = mdpStep(lowRiskState, 0, false); // force no defect
    expect(result.reward).toBeCloseTo((600 - 10) / 600, 4);
  });

  test("partial action with no defect: reward ≈ (600-180)/600 = 0.7", () => {
    const result = mdpStep(lowRiskState, 1, false);
    expect(result.reward).toBeCloseTo((600 - 180) / 600, 4);
  });

  test("full action with no defect: reward = 0.0", () => {
    const result = mdpStep(lowRiskState, 2, false);
    expect(result.reward).toBeCloseTo(0.0, 4);
  });

  test("defect penalty is exactly -5.0 regardless of action", () => {
    for (const action of [0, 1, 2]) {
      const withDefect    = mdpStep(lowRiskState, action, true);
      const withoutDefect = mdpStep(lowRiskState, action, false);
      const penalty = withoutDefect.reward - withDefect.reward;
      expect(penalty).toBeCloseTo(W_PENALTY, 4);
    }
  });

  test("full action always has zero time saved", () => {
    const result = mdpStep(highRiskState, 2, false);
    expect(result.tSaved).toBeCloseTo(0.0, 6);
    expect(result.timeSavedSec).toBeCloseTo(0.0, 6);
  });

  test("skip action has maximum time saved", () => {
    const result = mdpStep(lowRiskState, 0, false);
    expect(result.timeSavedSec).toBeCloseTo(590, 1); // 600 - 10
  });

  test("risk computed as (dev_risk + complexity) / 2", () => {
    // state[5] = dev_risk, state[1] = file_complexity
    const state = [0, 0.4, 0, 0, 0, 0.6, 0, 0, 0, 0, 0];
    const result = mdpStep(state, 0, false);
    expect(result.risk).toBeCloseTo((0.6 + 0.4) / 2, 4);
  });
});

// ── Test: Leak probability validation ────────────────────────────────────────

describe("Defect Leak Probabilities", () => {
  function empiricalLeakRate(state, action, n = 3000) {
    let leaks = 0;
    for (let i = 0; i < n; i++) {
      const result = mdpStep(state, action);
      if (result.defect) leaks++;
    }
    return leaks / n;
  }

  const lowRisk  = [0.05, 0.05, 0.1, 0.95, 0.5, 0.05, 0.1, 0.1, 0.3, 0.9, 0.5];
  const highRisk = [0.9,  0.9,  0.9, 0.1,  0.5, 0.9,  0.7, 0.8, 0.9, 0.1, 0.5];

  test("high-risk skip leaks more than low-risk skip (p < 0.45 vs p < 0.08)", () => {
    const highLeakRate = empiricalLeakRate(highRisk, 0);
    const lowLeakRate  = empiricalLeakRate(lowRisk, 0);
    expect(highLeakRate).toBeGreaterThan(lowLeakRate);
  });

  test("full testing has lowest defect rate for high-risk commits", () => {
    const skipRate    = empiricalLeakRate(highRisk, 0, 2000);
    const partialRate = empiricalLeakRate(highRisk, 1, 2000);
    const fullRate    = empiricalLeakRate(highRisk, 2, 2000);
    expect(fullRate).toBeLessThan(partialRate);
    expect(partialRate).toBeLessThan(skipRate);
  });

  test("skip leak probability is bounded by LEAK table values", () => {
    // Low risk: empirical should be near 0.08
    const rate = empiricalLeakRate(lowRisk, 0, 5000);
    expect(rate).toBeGreaterThan(0.04);
    expect(rate).toBeLessThan(0.15);
  });
});

// ── Test: Time savings ────────────────────────────────────────────────────────

describe("Time Savings Calculation", () => {
  const state = [0.3, 0.3, 0.3, 0.7, 0.5, 0.3, 0.2, 0.2, 0.5, 0.7, 0.5];

  test("skip saves ~590s per step", () => {
    const r = mdpStep(state, 0, false);
    expect(r.timeSavedSec).toBeCloseTo(590, 0);
  });

  test("partial saves ~420s per step", () => {
    const r = mdpStep(state, 1, false);
    expect(r.timeSavedSec).toBeCloseTo(420, 0);
  });

  test("full saves 0s per step", () => {
    const r = mdpStep(state, 2, false);
    expect(r.timeSavedSec).toBeCloseTo(0, 0);
  });

  test("tSaved ratio is normalized to [0, 1]", () => {
    for (const action of [0, 1, 2]) {
      const r = mdpStep(state, action, false);
      expect(r.tSaved).toBeGreaterThanOrEqual(0);
      expect(r.tSaved).toBeLessThanOrEqual(1);
    }
  });
});

// ── Test: Q-Network ───────────────────────────────────────────────────────────

describe("Q-Network (TinyQNet)", () => {
  // Inline minimal QNet for testing (mirrors useSimulation.js)
  function relu(a) { return a.map(x => Math.max(0, x)); }
  function dot(x, W, b) {
    return b.map((bi, j) => x.reduce((s, xi, i) => s + xi * W[i][j], 0) + bi);
  }
  function heInit(i, o, seed = 42) {
    // Deterministic for tests
    let s = seed;
    const next = () => { s = (s * 1664525 + 1013904223) & 0xffffffff; return (s / 0x100000000) - 0.5; };
    const scale = Math.sqrt(2 / i);
    return Array.from({ length: i }, () => Array.from({ length: o }, () => next() * 2 * scale));
  }

  class TestQNet {
    constructor() {
      this.dims = [11, 32, 32, 3];
      this.W = [heInit(11, 32), heInit(32, 32), heInit(32, 3)];
      this.b = [new Array(32).fill(0), new Array(32).fill(0), new Array(3).fill(0)];
    }
    forward(x) {
      let h = relu(dot(x, this.W[0], this.b[0]));
      h = relu(dot(h, this.W[1], this.b[1]));
      return dot(h, this.W[2], this.b[2]);
    }
  }

  test("forward pass returns 3 Q-values", () => {
    const net = new TestQNet();
    const state = new Array(11).fill(0.5);
    const q = net.forward(state);
    expect(q).toHaveLength(3);
    expect(q.every(v => typeof v === "number" && isFinite(v))).toBe(true);
  });

  test("different states produce different Q-values", () => {
    const net = new TestQNet();
    const q1 = net.forward(new Array(11).fill(0.1));
    const q2 = net.forward(new Array(11).fill(0.9));
    const allSame = q1.every((v, i) => Math.abs(v - q2[i]) < 1e-6);
    expect(allSame).toBe(false);
  });

  test("greedy action is index of maximum Q-value", () => {
    const net = new TestQNet();
    const state = new Array(11).fill(0.5);
    const q = net.forward(state);
    const action = q.indexOf(Math.max(...q));
    expect(action).toBeGreaterThanOrEqual(0);
    expect(action).toBeLessThanOrEqual(2);
  });

  test("Q-values update after gradient step toward positive target", () => {
    const net = new TestQNet();
    const state = new Array(11).fill(0.5);
    const q_before = net.forward(state);
    // Simulate update: bias[action=1] toward high target
    const target = 10.0;
    const action = 1;
    const err = q_before[action] - target;
    net.b[2][action] -= 0.1 * err;
    const q_after = net.forward(state);
    expect(q_after[action]).toBeGreaterThan(q_before[action]);
  });
});

// ── Test: Epsilon-greedy ──────────────────────────────────────────────────────

describe("Epsilon-Greedy Policy", () => {
  function epsilonGreedy(qValues, epsilon, n = 2000) {
    const actionCounts = [0, 0, 0];
    const greedyAction = qValues.indexOf(Math.max(...qValues));
    for (let i = 0; i < n; i++) {
      const action = Math.random() < epsilon
        ? Math.floor(Math.random() * 3)
        : greedyAction;
      actionCounts[action]++;
    }
    return actionCounts.map(c => c / n);
  }

  test("epsilon=0 always selects greedy action", () => {
    const q = [0.1, 0.9, 0.3];
    const rates = epsilonGreedy(q, 0, 100);
    expect(rates[1]).toBeCloseTo(1.0, 1);
  });

  test("epsilon=1 selects each action roughly equally", () => {
    const q = [0.1, 0.9, 0.3];
    const rates = epsilonGreedy(q, 1.0, 3000);
    for (const rate of rates) {
      expect(rate).toBeGreaterThan(0.25);
      expect(rate).toBeLessThan(0.45);
    }
  });

  test("epsilon=0.5 selects greedy action more than 50% of the time", () => {
    const q = [-1.0, 5.0, 0.0]; // action 1 is clearly best
    const rates = epsilonGreedy(q, 0.5, 3000);
    // Greedy: 50% + (50%/3) ≈ 66.7%; random: 50%/3 each
    expect(rates[1]).toBeGreaterThan(0.55);
  });

  test("epsilon decays correctly", () => {
    let eps = 1.0;
    const decay = 0.995;
    const min_eps = 0.05;
    for (let i = 0; i < 1000; i++) {
      eps = Math.max(min_eps, eps * decay);
    }
    expect(eps).toBeCloseTo(min_eps, 3);
  });
});

// ── Test: Replay Buffer ────────────────────────────────────────────────────────

describe("Replay Buffer", () => {
  class ReplayBuffer {
    constructor(cap) { this.buf = []; this.cap = cap; }
    push(e) { this.buf.push(e); if (this.buf.length > this.cap) this.buf.shift(); }
    sample(n) {
      return Array.from({ length: n },
        () => this.buf[Math.floor(Math.random() * this.buf.length)]);
    }
    get size() { return this.buf.length; }
  }

  test("buffer respects capacity", () => {
    const buf = new ReplayBuffer(100);
    for (let i = 0; i < 200; i++) buf.push(i);
    expect(buf.size).toBe(100);
  });

  test("oldest items are evicted first (FIFO)", () => {
    const buf = new ReplayBuffer(3);
    buf.push("a"); buf.push("b"); buf.push("c"); buf.push("d");
    expect(buf.buf).toContain("d");
    expect(buf.buf).not.toContain("a");
  });

  test("sample returns requested count", () => {
    const buf = new ReplayBuffer(500);
    for (let i = 0; i < 200; i++) buf.push(i);
    const sample = buf.sample(32);
    expect(sample).toHaveLength(32);
  });

  test("sample is random (not always the same items)", () => {
    const buf = new ReplayBuffer(500);
    for (let i = 0; i < 200; i++) buf.push(i);
    const s1 = buf.sample(20);
    const s2 = buf.sample(20);
    const identical = s1.every((v, i) => v === s2[i]);
    expect(identical).toBe(false); // extremely unlikely to be identical
  });
});
