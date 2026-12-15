#!/usr/bin/env bash
# AutoOpt self-hosted launcher: migrations + demo seed + API + frontend.
# Usage:  ./run_local.sh
# Env:    PYTHON=/path/to/venv/bin/python  AUTOOPT_DEMO_TINY_BERT=1|0
set -euo pipefail
cd "$(dirname "$0")"

export DATABASE_URL="${DATABASE_URL:-sqlite:///./autoopt_dev.db}"
export HF_HOME="${HF_HOME:-./hf_cache}"
export ARTIFACT_STORE_PATH="${ARTIFACT_STORE_PATH:-./artifacts}"
PY="${PYTHON:-python3}"

"$PY" -c "import autoopt_api, autoopt_ml" 2>/dev/null || {
  echo "Dependencies not installed. Run:"
  echo "  pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu --extra-index-url https://pypi.org/simple"
  echo "  pip install -e ./ml-engine -e ./apps/api -e ./apps/worker"
  echo "  (cd apps/web && npm ci)"
  exit 1
}

echo "=== AutoOpt: database migrations ==="
PYBIN="$(command -v "$PY" || echo "$PY")"
(cd apps/api && "$PYBIN" -m alembic upgrade head)

echo "=== AutoOpt: seeding demo data (if empty) ==="
"$PY" infra/scripts/seed_demo.py || true

cleanup() { kill $(jobs -p) 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "=== AutoOpt: API on http://localhost:8000 ==="
"$PY" -m uvicorn autoopt_api.main:app --host 127.0.0.1 --port 8000 &

echo "=== AutoOpt: frontend on http://localhost:5173 ==="
(cd apps/web && npm run dev) &

wait
