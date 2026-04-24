/**
 * frontend/src/utils/api.js
 * Complete API client wired to all backend endpoints.
 */
const BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

async function request(method, path, body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(`${BASE}${path}`, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}: ${path}`);
  }
  return res.json();
}

export const api = {
  health:          ()       => request("GET",  "/health"),
  simulateCommit:  ()       => request("POST", "/api/simulate_commit"),
  makeDecision:    (commit) => request("POST", "/api/decide", commit),
  pipelineStatus:  ()       => request("GET",  "/api/pipeline_status"),
  commitLog:       (n = 50) => request("GET",  `/api/commit_log?limit=${n}`),
  startTraining:   (p)      => request("POST", "/api/train", p),
  trainingResults: ()       => request("GET",  "/api/training_results"),
  trainingStatus:  ()       => request("GET",  "/api/training_status"),
  loadModel:       (path)   => request("POST", `/api/load_model?path=${encodeURIComponent(path)}`),
  metricsJson:     ()       => request("GET",  "/metrics/json"),
  abStart:         (b)      => request("POST", "/ab/start", b),
  abStatus:        ()       => request("GET",  "/ab/status"),
  abResults:       ()       => request("GET",  "/ab/results"),
  abConclude:      ()       => request("POST", "/ab/conclude"),
  abHistory:       ()       => request("GET",  "/ab/history"),
  devProfiles:     ()       => request("GET",  "/webhook/dev_profiles"),
  pipelineResult:  (b)      => request("POST", "/webhook/pipeline_result", b),
  poll(fn, ms, cb) {
    let active = true;
    const tick = async () => { if (!active) return; try { cb(null, await fn()); } catch(e) { cb(e, null); } };
    tick(); const id = setInterval(tick, ms);
    return () => { active = false; clearInterval(id); };
  },
};

export function formatTimeSaved(sec) {
  if (sec >= 3600) return `${(sec/3600).toFixed(1)}h`;
  if (sec >= 60) return `${Math.round(sec/60)}m`;
  return `${Math.round(sec)}s`;
}
export function formatNum(n) {
  if (n >= 1e6) return `${(n/1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n/1e3).toFixed(1)}k`;
  return String(Math.round(n));
}
export const ACTION_NAMES  = ["Skip Testing", "Partial Testing", "Full Testing"];
export const ACTION_SHORT  = ["SKIP", "PART", "FULL"];
export const ACTION_COLORS = ["#10b981", "#f59e0b", "#ef4444"];
export default api;
