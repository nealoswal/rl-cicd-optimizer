# RL CI/CD Optimizer — Makefile
# Run `make help` for available commands.

.PHONY: help train evaluate sweep test serve frontend clean docker-up docker-down

PYTHON  := python3
CLI     := $(PYTHON) cli.py
DATA    := data
BACKEND := backend

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  RL CI/CD Optimizer — Available Commands"
	@echo "  ───────────────────────────────────────"
	@echo "  make install       Install Python backend dependencies"
	@echo "  make train         Train DQN agent (300 episodes)"
	@echo "  make train-quick   Train DQN agent (50 episodes, fast test)"
	@echo "  make evaluate      Evaluate best model (50 episodes)"
	@echo "  make sweep         Hyperparameter grid search"
	@echo "  make sweep-quick   Quick HP sweep (2×2 grid)"
	@echo "  make infer         Single commit decision (default state)"
	@echo "  make test          Run all 34 integration tests"
	@echo "  make analysis      Run analysis notebook"
	@echo "  make serve         Start FastAPI backend on :8000"
	@echo "  make frontend      Start React dev server on :3000"
	@echo "  make docker-up     Start full stack with Docker Compose"
	@echo "  make docker-down   Stop Docker containers"
	@echo "  make clean         Remove generated data files"
	@echo "  make experiments   List experiment runs"
	@echo "  make leaderboard   Show experiment leaderboard"
	@echo ""

# ── Install ───────────────────────────────────────────────────────────────────
install:
	pip install fastapi uvicorn numpy pydantic python-multipart aiofiles httpx

# ── Training ──────────────────────────────────────────────────────────────────
train:
	$(CLI) train --episodes 300 --lr 0.001 --gamma 0.99

train-quick:
	$(CLI) train --episodes 50 --lr 0.001 --max-steps 100

train-custom:
	$(CLI) train \
		--episodes $(EPISODES) \
		--lr $(LR) \
		--gamma $(GAMMA) \
		--name $(NAME)

# ── Evaluation ────────────────────────────────────────────────────────────────
evaluate:
	$(CLI) evaluate --model $(DATA)/best_model.json --episodes 50

evaluate-final:
	$(CLI) evaluate --model $(DATA)/final_model.json --episodes 100

compare:
	$(CLI) compare $(DATA)/best_model.json $(DATA)/final_model.json

# ── Hyperparameter Sweep ──────────────────────────────────────────────────────
sweep:
	$(CLI) sweep

sweep-quick:
	$(CLI) sweep --quick

# ── Single Inference ──────────────────────────────────────────────────────────
infer:
	$(CLI) infer --lines 0.4 --complexity 0.7 --risk 0.6 --hour 14

infer-highrisk:
	$(CLI) infer --lines 0.9 --complexity 0.9 --file-risk 0.9 \
		--dev-success 0.3 --risk 0.85 --hour 23

infer-lowrisk:
	$(CLI) infer --lines 0.05 --complexity 0.1 --file-risk 0.1 \
		--dev-success 0.95 --risk 0.05 --hour 10

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	$(PYTHON) tests/test_integration.py

test-verbose:
	$(PYTHON) -v tests/test_integration.py

# ── Analysis ──────────────────────────────────────────────────────────────────
analysis:
	$(PYTHON) notebooks/analysis.py

# ── Experiments ───────────────────────────────────────────────────────────────
experiments:
	$(CLI) experiments --list

leaderboard:
	$(CLI) experiments --leaderboard --top 10

# ── Serving ───────────────────────────────────────────────────────────────────
serve:
	$(CLI) serve --host 0.0.0.0 --port 8000 --reload

serve-prod:
	$(CLI) serve --host 0.0.0.0 --port 8000

# ── Frontend ──────────────────────────────────────────────────────────────────
frontend:
	cd frontend && npm start

frontend-install:
	cd frontend && npm install

frontend-build:
	cd frontend && npm run build

# ── Docker ────────────────────────────────────────────────────────────────────
docker-up:
	docker compose up --build

docker-up-detach:
	docker compose up --build -d

docker-train:
	docker compose --profile train up trainer

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	rm -f $(DATA)/test_model.json $(DATA)/test_model_meta.json
	rm -f $(DATA)/evaluation_report.json
	rm -rf $(DATA)/logs
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned."

clean-all: clean
	rm -f $(DATA)/best_model.json $(DATA)/best_model_meta.json
	rm -f $(DATA)/final_model.json $(DATA)/final_model_meta.json
	rm -f $(DATA)/training_results.json $(DATA)/analysis_summary.json
	rm -rf $(DATA)/experiments
	@echo "All data cleaned."
