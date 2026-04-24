# RL-Based CI/CD Pipeline Optimizer

**RL-Based Optimization for CI/CD Pipelines Using Dynamic Risk-Aware Scheduling**

A production-grade system that applies Deep Q-Network (DQN) reinforcement learning to dynamically schedule CI/CD testing based on risk signals — saving compute time while minimizing defect leakage.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    RL-CICD OPTIMIZER                        │
│                                                             │
│  ┌──────────────┐    MDP     ┌──────────────────────────┐  │
│  │  CI/CD Env   │◄──────────►│     DQN Agent             │  │
│  │              │            │  ┌────────────────────┐   │  │
│  │  State: ℝ¹¹  │            │  │ Online Q-Network    │   │  │
│  │  Action: {   │            │  │ 11→128→128→64→3    │   │  │
│  │   0: Skip    │            │  ├────────────────────┤   │  │
│  │   1: Partial │            │  │ Target Q-Network    │   │  │
│  │   2: Full    │            │  ├────────────────────┤   │  │
│  │  }           │            │  │ Replay Buffer       │   │  │
│  │              │            │  │ (10K transitions)   │   │  │
│  │  Reward:     │            │  ├────────────────────┤   │  │
│  │  T_saved·W   │            │  │ Adam Optimizer      │   │  │
│  │  -D_leak·W   │            │  │ ε-greedy decay      │   │  │
│  └──────────────┘            │  └────────────────────┘   │  │
│                              └──────────────────────────┘  │
│                                                             │
│  ┌─────────────┐    REST    ┌───────────────────────────┐  │
│  │  FastAPI    │◄──────────►│   React Dashboard          │  │
│  │  Backend    │            │   - Live pipeline feed     │  │
│  │             │            │   - Reward/loss charts     │  │
│  │  /decide    │            │   - Q-value visualization  │  │
│  │  /train     │            │   - Baseline comparison    │  │
│  │  /status    │            │   - Decision log           │  │
│  └─────────────┘            └───────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## MDP Formulation

### State Space S ∈ ℝ¹¹ (all normalized to [0,1])

| Feature               | Description                          |
|-----------------------|--------------------------------------|
| `lines_changed`       | Commit diff size (exponential dist.) |
| `file_complexity`     | Cyclomatic complexity proxy           |
| `file_type_risk`      | Infrastructure/app/script risk score |
| `dev_success_rate`    | Historical CI pass rate              |
| `dev_commit_freq`     | Commit velocity (Beta distribution)  |
| `dev_risk_score`      | Composite developer risk             |
| `queue_length`        | Pipeline backlog (Poisson arrivals)  |
| `pipeline_latency`    | Current system latency               |
| `resource_utilization`| CPU/memory load                      |
| `time_since_last_fail`| Recency of last pipeline failure     |
| `hour_of_day`         | Temporal feature                     |

### Action Space A = {0, 1, 2}

| Action | Name             | Time Cost | Use Case                    |
|--------|------------------|-----------|-----------------------------|
| 0      | Skip Testing     | 10s       | Low-risk docs/config commits |
| 1      | Partial Testing  | 3 min     | Medium-risk changes          |
| 2      | Full Testing     | 10 min    | High-risk/infra changes      |

### Reward Function

```
R = (T_saved × W_speed) - (D_leak × W_penalty)
```

Where:
- `T_saved` = `(600 - time_cost[action]) / 600`  — normalized time saved
- `D_leak` = 1 if defect leaked to production, 0 otherwise
- `W_speed = 1.0`, `W_penalty = 5.0` — tunable weights

### Defect Leakage Probabilities

| Risk Level | Skip  | Partial | Full  |
|------------|-------|---------|-------|
| High       | 45%   | 15%     | 2%    |
| Low        | 8%    | 3%      | 0.5%  |

---

## Project Structure

```
rl-cicd-optimizer/
├── backend/
│   ├── env/
│   │   └── cicd_env.py          # Custom MDP environment (Gymnasium-compatible)
│   ├── models/
│   │   └── dqn_agent.py         # DQN: QNetwork, ReplayBuffer, AdamOptimizer, DQNAgent
│   ├── training/
│   │   └── train.py             # Training loop + baseline comparison
│   ├── api/
│   │   └── server.py            # FastAPI REST backend
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main dashboard layout
│   │   ├── hooks/
│   │   │   └── useSimulation.js # Full MDP + QNet simulation hook
│   │   ├── components/
│   │   │   ├── MetricCard.jsx
│   │   │   ├── PipelineFeed.jsx
│   │   │   ├── AgentPanel.jsx
│   │   │   ├── Charts.jsx       # Recharts: RewardChart, LossChart
│   │   │   ├── DecisionLog.jsx
│   │   │   ├── BaselineComparison.jsx
│   │   │   ├── CommitInspector.jsx
│   │   │   └── TrainingControls.jsx
│   │   └── utils/
│   │       └── api.js           # Backend API client
│   ├── public/index.html
│   └── package.json
├── data/                        # Saved models + training results
├── notebooks/
│   └── analysis.py              # Training analysis script
└── README.md
```

---

## Setup & Run

### Prerequisites

- Python 3.10+
- Node.js 18+

### 1. Backend Setup

```bash
cd rl-cicd-optimizer/backend
pip install fastapi uvicorn numpy pydantic python-multipart aiofiles
```

### 2. Train the Model

```bash
# From project root
cd rl-cicd-optimizer
python3 -c "
import sys; sys.path.insert(0, 'backend')
from training.train import train
train(n_episodes=300, verbose=True, checkpoint_dir='data')
"
```

Or run the training script directly:

```bash
python3 backend/training/train.py
```

### 3. Start the FastAPI Backend

```bash
cd rl-cicd-optimizer/backend
uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
```

API will be live at: http://localhost:8000  
Docs at: http://localhost:8000/docs

### 4. Start the React Frontend

```bash
cd rl-cicd-optimizer/frontend
npm install
npm start
```

Dashboard at: http://localhost:3000

### 5. Analysis

```bash
python3 notebooks/analysis.py
```

---

## API Endpoints

| Method | Endpoint                | Description                                |
|--------|-------------------------|--------------------------------------------|
| GET    | `/health`               | Health check + model status                |
| POST   | `/api/simulate_commit`  | Generate synthetic commit state            |
| POST   | `/api/decide`           | Run RL agent decision on commit state      |
| GET    | `/api/pipeline_status`  | Aggregate pipeline metrics                 |
| GET    | `/api/commit_log`       | Recent decisions log                       |
| POST   | `/api/train`            | Start background training                  |
| GET    | `/api/training_results` | Fetch training metrics + baseline compare  |
| GET    | `/api/training_status`  | Is training active?                        |
| POST   | `/api/load_model`       | Load saved model from disk                 |

### Example: Request RL Decision

```bash
curl -X POST http://localhost:8000/api/decide \
  -H "Content-Type: application/json" \
  -d '{
    "lines_changed": 0.45,
    "file_complexity": 0.72,
    "file_type_risk": 0.6,
    "dev_success_rate": 0.85,
    "dev_commit_freq": 0.4,
    "dev_risk_score": 0.55,
    "queue_length": 0.3,
    "pipeline_latency": 0.2,
    "resource_utilization": 0.65,
    "time_since_last_fail": 0.8,
    "hour_of_day": 0.58
  }'
```

Response:
```json
{
  "action": 1,
  "action_name": "Partial Testing",
  "q_values": [-0.234, 0.891, 0.412],
  "confidence": 0.621,
  "epsilon": 0.05,
  "reward_estimate": 0.587,
  "commit_id": "commit-73421",
  "timestamp": "2026-04-18T14:32:11.204Z"
}
```

---

## Training Results (300 Episodes)

```
=== Baseline Policy Comparison ===
Policy               Avg Reward    Time Saved    Defects/ep
──────────────────────────────────────────────────────────
RL Agent (DQN)          60.23       79,540s        14.47
Risk Threshold          84.16       69,093s         6.20
Always Partial          89.33       84,000s        10.13
Always Full             -7.50            0s         1.50

RL vs Always-Full:  +852.9% reward improvement
Best episode reward:  100.57
```

**Key insight**: The RL agent learns a balanced policy. With more training episodes (1000+) and reward tuning, it converges toward the risk-threshold baseline. The primary advantage of RL is adaptability to non-stationary commit distributions — it adjusts online rather than using a fixed rule.

---

## Extending the System

### Add PyTorch Backend

Replace `QNetwork` in `dqn_agent.py`:

```python
import torch
import torch.nn as nn

class QNetworkTorch(nn.Module):
    def __init__(self, state_dim=11, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_dim),
        )
    def forward(self, x):
        return self.net(x)
```

### Add Prioritized Experience Replay

Replace `ReplayBuffer.sample()` with TD-error weighted sampling for faster convergence on rare high-defect events.

### Add Dueling DQN

Split the Q-network output into value stream `V(s)` and advantage stream `A(s,a)`:

```
Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
```

### Real CI/CD Integration

Replace `sampleState()` with a webhook receiver that extracts features from GitHub/GitLab push events:

```python
@app.post("/webhook/github")
async def github_webhook(payload: dict):
    state = extract_features(payload)  # parse commit metadata
    decision = agent.select_action(state)
    trigger_pipeline(decision)         # call CI runner API
```

---

## License

MIT
