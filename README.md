# AutoOpt — Constraint-Driven Automated Model Compression and Optimization Platform

AutoOpt is a locally-runnable web platform that takes a Hugging Face sequence-classification model, a text-classification dataset, a target hardware profile, and a set of constraints/objectives, and determines which compression pipeline to use through automated benchmarking and Pareto analysis.

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- (Optional) Docker + Docker Compose for the demo mode

### Local Development

```bash
# 1. Clone and set up environment
git clone <repo-url> && cd autoopt
./infra/scripts/bootstrap_dev.sh

# 2. Set up Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ml-engine -e apps/api -e apps/worker

# 3. Set up database (SQLite for dev)
cd apps/api && alembic upgrade head && cd ../..

# 4. Install frontend dependencies
cd apps/web && npm install && cd ../..

# 5. Start services (3 terminals)
uvicorn autoopt_api.main:app --reload          # API server :8000
npm run dev --prefix apps/web                  # Frontend :5173

# Note: Worker requires Redis (install separately or use Docker)
```

### Docker Demo Mode

```bash
docker compose up --build
# Open http://localhost:5173, seed demo data, then create a job from the wizard
```

## Architecture

- `ml-engine/` — Framework-agnostic ML/optimization logic
- `apps/api/` — FastAPI backend (REST API)
- `apps/worker/` — RQ worker (job execution engine)
- `apps/web/` — React + TypeScript frontend
- `infra/` — Docker configs, deployment scripts
- `docs/` — Full documentation set

## License

MIT
