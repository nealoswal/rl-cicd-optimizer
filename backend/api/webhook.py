"""
backend/api/webhook.py — Real CI/CD webhook integration adapter.

Connects the RL agent to live GitHub/GitLab push events.
Mount this router onto the FastAPI app in server.py:

    from api.webhook import router as webhook_router
    app.include_router(webhook_router, prefix="/webhook")

Then configure your GitHub/GitLab repo to POST push events to:
    https://your-host/webhook/github
    https://your-host/webhook/gitlab
"""
import hashlib
import hmac
import logging
import os
from datetime import datetime
from typing import Dict, Any, Optional

from fastapi import APIRouter, Request, HTTPException, Header
import numpy as np

logger = logging.getLogger("rl-cicd-webhook")
router = APIRouter()

# Optional: set WEBHOOK_SECRET env var to validate GitHub signatures
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")


# ─── Feature Extraction ───────────────────────────────────────────────────────

FILE_RISK_MAP = {
    # Infrastructure / deployment = highest risk
    "dockerfile": 0.9, "docker-compose": 0.9,
    "terraform": 0.9, "tf": 0.9, "tfvars": 0.9,
    "yaml": 0.7, "yml": 0.7, "toml": 0.7,
    "json": 0.5, "env": 0.6,
    # Application code = medium risk
    "py": 0.6, "js": 0.6, "ts": 0.6, "jsx": 0.6, "tsx": 0.6,
    "go": 0.6, "rs": 0.6, "java": 0.6, "kt": 0.6, "cpp": 0.6,
    # Config / scripts = medium-low
    "sh": 0.7, "bash": 0.7, "makefile": 0.6,
    "sql": 0.7, "prisma": 0.7,
    # Documentation / assets = low risk
    "md": 0.1, "txt": 0.1, "rst": 0.1,
    "png": 0.05, "jpg": 0.05, "svg": 0.05, "ico": 0.05,
    "css": 0.2, "html": 0.3,
    # Tests = negative risk modifier (handled separately)
    "test": 0.3, "spec": 0.3,
}

_developer_history: Dict[str, Dict] = {}  # in-memory dev profile store


def get_file_type_risk(files: list[str]) -> float:
    """Compute composite file-type risk from changed file paths."""
    if not files:
        return 0.5
    risks = []
    for f in files:
        ext = f.split(".")[-1].lower()
        name = f.split("/")[-1].lower()
        # Check full filename for known high-risk patterns
        if any(k in name for k in ["dockerfile", "makefile", "jenkinsfile"]):
            risks.append(0.85)
        elif any(k in f.lower() for k in ["migration", "schema", "seed"]):
            risks.append(0.8)
        elif any(f.lower().endswith(f".{t}") for t in ["test.py", "spec.js", ".test.ts"]):
            risks.append(0.3)
        else:
            risks.append(FILE_RISK_MAP.get(ext, 0.5))
    return float(np.clip(np.mean(risks), 0.0, 1.0))


def estimate_complexity(lines_added: int, lines_removed: int, n_files: int) -> float:
    """Proxy for cyclomatic complexity based on diff stats."""
    total_changes = lines_added + lines_removed
    # Normalize: small changes < 50 lines → low; large > 500 lines → high
    size_factor = float(np.clip(total_changes / 500.0, 0.0, 1.0))
    # File count factor: touching many files increases complexity
    file_factor = float(np.clip(n_files / 20.0, 0.0, 1.0))
    return float(np.clip(0.6 * size_factor + 0.4 * file_factor, 0.0, 1.0))


def get_or_create_dev_profile(author_email: str) -> Dict:
    """Return or initialize an in-memory developer profile."""
    if author_email not in _developer_history:
        _developer_history[author_email] = {
            "total_commits": 0,
            "failed_commits": 0,
            "commit_timestamps": [],
        }
    return _developer_history[author_email]


def update_dev_profile(author_email: str, pipeline_failed: bool = False):
    """Update developer history after pipeline result."""
    profile = get_or_create_dev_profile(author_email)
    profile["total_commits"] += 1
    if pipeline_failed:
        profile["failed_commits"] += 1
    profile["commit_timestamps"].append(datetime.utcnow().isoformat())
    # Keep last 100 timestamps only
    profile["commit_timestamps"] = profile["commit_timestamps"][-100:]


def compute_dev_features(author_email: str) -> Dict[str, float]:
    """Compute normalized developer profile features."""
    profile = get_or_create_dev_profile(author_email)
    total = max(profile["total_commits"], 1)
    failures = profile["failed_commits"]

    success_rate = 1.0 - (failures / total)

    # Commit frequency: commits in last 7 days / expected 5
    recent = [t for t in profile["commit_timestamps"]
              if (datetime.utcnow() - datetime.fromisoformat(t)).days < 7]
    commit_freq = float(np.clip(len(recent) / 5.0, 0.0, 1.0))

    risk_score = float(np.clip(1.0 - success_rate * 0.7 + (1 - commit_freq) * 0.3, 0.0, 1.0))

    return {
        "dev_success_rate": float(np.clip(success_rate, 0.0, 1.0)),
        "dev_commit_freq": commit_freq,
        "dev_risk_score": risk_score,
    }


def extract_state_from_github_push(payload: Dict[str, Any]) -> np.ndarray:
    """
    Extract the 11-dim MDP state from a GitHub push webhook payload.

    GitHub push payload structure:
    {
      "ref": "refs/heads/main",
      "commits": [
        {
          "id": "...",
          "message": "...",
          "author": {"email": "..."},
          "added": [...], "removed": [...], "modified": [...]
        }
      ],
      "repository": {"name": "...", "full_name": "..."},
      ...
    }
    """
    commits = payload.get("commits", [])
    if not commits:
        # No commits in payload — return neutral state
        return np.full(11, 0.5, dtype=np.float32)

    # Aggregate across all commits in the push
    all_files = []
    total_added = 0
    total_removed = 0

    for commit in commits:
        all_files.extend(commit.get("added", []))
        all_files.extend(commit.get("modified", []))
        all_files.extend(commit.get("removed", []))
        # GitHub doesn't give line counts in push events directly
        # Use file count as a proxy; for accurate counts use the Commits API
        total_added += len(commit.get("added", [])) + len(commit.get("modified", []))
        total_removed += len(commit.get("removed", []))

    author_email = commits[-1].get("author", {}).get("email", "unknown@unknown")
    n_files = len(set(all_files))

    # Feature extraction
    lines_changed = float(np.clip((total_added + total_removed) / 50.0, 0.0, 1.0))
    file_complexity = estimate_complexity(total_added, total_removed, n_files)
    file_type_risk = get_file_type_risk(all_files)
    dev_features = compute_dev_features(author_email)

    # System context: use defaults (would be read from k8s/prometheus in prod)
    queue_length = 0.3
    pipeline_latency = 0.2
    resource_util = 0.5
    time_since_fail = 0.5
    hour_of_day = datetime.utcnow().hour / 24.0

    state = np.array([
        lines_changed,
        file_complexity,
        file_type_risk,
        dev_features["dev_success_rate"],
        dev_features["dev_commit_freq"],
        dev_features["dev_risk_score"],
        queue_length,
        pipeline_latency,
        resource_util,
        time_since_fail,
        hour_of_day,
    ], dtype=np.float32)

    return state


def extract_state_from_gitlab_push(payload: Dict[str, Any]) -> np.ndarray:
    """
    Extract MDP state from a GitLab push webhook payload.

    GitLab push payload structure:
    {
      "object_kind": "push",
      "commits": [
        {
          "id": "...",
          "message": "...",
          "author": {"email": "..."},
          "added": [...], "modified": [...], "removed": [...]
        }
      ],
      ...
    }
    """
    # GitLab and GitHub push payloads have the same structure for our purposes
    return extract_state_from_github_push(payload)


# ─── Webhook Endpoints ────────────────────────────────────────────────────────

def verify_github_signature(body: bytes, signature: str) -> bool:
    """Verify GitHub webhook HMAC-SHA256 signature."""
    if not WEBHOOK_SECRET:
        return True  # Skip verification if no secret configured
    expected = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(), body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


@router.post("/github")
async def github_webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str = Header(default=""),
):
    """
    Receive GitHub push webhooks.

    Configure at: GitHub Repo → Settings → Webhooks → Add webhook
      Payload URL: https://your-host/webhook/github
      Content type: application/json
      Events: Just the push event
    """
    body = await request.body()

    if WEBHOOK_SECRET and not verify_github_signature(body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    if x_github_event not in ("push", ""):
        return {"status": "ignored", "event": x_github_event}

    payload = await request.json()
    ref = payload.get("ref", "")

    # Only process pushes to default/main branches
    if ref and not any(b in ref for b in ["main", "master", "develop"]):
        return {"status": "ignored", "reason": f"non-default branch: {ref}"}

    # Extract state and make decision
    from api.server import _agent, log_decision, ACTION_NAMES, TIME_COSTS
    import time

    state = extract_state_from_github_push(payload)
    q_values = _agent.get_q_values(state)
    action = int(np.argmax(q_values))

    t_saved = (600.0 - TIME_COSTS[action]) / 600.0
    composite_risk = float((state[5] + state[1]) / 2.0)
    from env.cicd_env import CICDPipelineEnv
    is_high_risk = composite_risk > 0.5
    leak_prob = CICDPipelineEnv.DEFECT_LEAK_PROB[(is_high_risk, action)]
    expected_reward = t_saved * 1.0 - leak_prob * 5.0

    commit_ids = [c["id"][:8] for c in payload.get("commits", [])]
    commit_id = "+".join(commit_ids) if commit_ids else f"push-{int(time.time())}"

    log_decision(commit_id, action, expected_reward, state, q_values)

    logger.info(
        "GitHub webhook: ref=%s commits=%d action=%s risk=%.2f",
        ref, len(payload.get("commits", [])), ACTION_NAMES[action], composite_risk
    )

    return {
        "status": "ok",
        "commit_id": commit_id,
        "ref": ref,
        "action": action,
        "action_name": ACTION_NAMES[action],
        "composite_risk": round(composite_risk, 3),
        "q_values": [round(float(q), 4) for q in q_values],
        "expected_reward": round(expected_reward, 4),
        "recommendation": _build_recommendation(action, composite_risk, payload),
    }


@router.post("/gitlab")
async def gitlab_webhook(
    request: Request,
    x_gitlab_token: str = Header(default=""),
):
    """
    Receive GitLab push webhooks.

    Configure at: GitLab Project → Settings → Webhooks
      URL: https://your-host/webhook/gitlab
      Trigger: Push events
      Secret token: match WEBHOOK_SECRET env var
    """
    if WEBHOOK_SECRET and x_gitlab_token != WEBHOOK_SECRET:
        raise HTTPException(status_code=401, detail="Invalid webhook token")

    payload = await request.json()
    event_type = payload.get("object_kind", "")

    if event_type != "push":
        return {"status": "ignored", "event": event_type}

    from api.server import _agent, log_decision, ACTION_NAMES, TIME_COSTS
    import time

    state = extract_state_from_gitlab_push(payload)
    q_values = _agent.get_q_values(state)
    action = int(np.argmax(q_values))

    composite_risk = float((state[5] + state[1]) / 2.0)
    t_saved = (600.0 - TIME_COSTS[action]) / 600.0
    from env.cicd_env import CICDPipelineEnv
    is_high_risk = composite_risk > 0.5
    leak_prob = CICDPipelineEnv.DEFECT_LEAK_PROB[(is_high_risk, action)]
    expected_reward = t_saved * 1.0 - leak_prob * 5.0

    commit_id = f"gl-{payload.get('checkout_sha', 'unknown')[:8]}"
    log_decision(commit_id, action, expected_reward, state, q_values)

    return {
        "status": "ok",
        "commit_id": commit_id,
        "action": action,
        "action_name": ACTION_NAMES[action],
        "composite_risk": round(composite_risk, 3),
        "q_values": [round(float(q), 4) for q in q_values],
        "expected_reward": round(expected_reward, 4),
        "recommendation": _build_recommendation(action, composite_risk, payload),
    }


@router.post("/pipeline_result")
async def pipeline_result_callback(request: Request):
    """
    Receive pipeline completion results to update developer profiles.
    Call this from your CI/CD pipeline's post-step:

        curl -X POST https://your-host/webhook/pipeline_result \
          -d '{"author_email": "dev@company.com", "success": true}'
    """
    data = await request.json()
    author_email = data.get("author_email", "")
    success = data.get("success", True)

    if author_email:
        update_dev_profile(author_email, pipeline_failed=not success)
        logger.info("Profile updated: %s success=%s", author_email, success)

    return {"status": "ok", "author": author_email, "success": success}


@router.get("/dev_profiles")
async def get_dev_profiles():
    """Return all known developer profiles and their risk scores."""
    profiles = {}
    for email, hist in _developer_history.items():
        total = max(hist["total_commits"], 1)
        profiles[email] = {
            "total_commits": hist["total_commits"],
            "failed_commits": hist["failed_commits"],
            "success_rate": round(1.0 - hist["failed_commits"] / total, 3),
            "recent_commits_7d": len([
                t for t in hist["commit_timestamps"]
                if (datetime.utcnow() - datetime.fromisoformat(t)).days < 7
            ]),
        }
    return {"profiles": profiles, "total_developers": len(profiles)}


# ─── Helper ───────────────────────────────────────────────────────────────────

def _build_recommendation(action: int, risk: float, payload: Dict) -> str:
    """Build a human-readable recommendation string."""
    actions = {
        0: "Skip testing — low-risk change detected. Deploy directly.",
        1: "Run partial test suite — medium risk. Execute smoke + unit tests only.",
        2: "Run full test suite — high risk detected. Execute all tests before deploy.",
    }
    msg = actions.get(action, "Unknown action")
    if risk > 0.75:
        msg += " ALERT: Composite risk is very high — consider manual review."
    return msg
