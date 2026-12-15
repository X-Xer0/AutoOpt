# AutoOpt — Project Context for AI Assistants

> Generated: 2026-08-04
> Trigger: Full project handoff for DeepSeek-v4-flash or any future coding agent.
> Purpose: One file containing everything you need to know to continue development.

---

## 1. What is AutoOpt?

AutoOpt is a **4th-year B.Tech CS capstone project** — a web platform that takes a Hugging Face sequence-classification model, a dataset, a hardware profile, and constraints, then automatically benchmarks multiple compression techniques (quantization, pruning, distillation, and combinations) to find the optimal pipeline. It produces a Pareto frontier analysis and a deterministic recommendation.

**Research contribution:** The orchestration/decision layer — NOT new compression algorithms. The system answers "which technique should I use?" with measured benchmarks, not assumptions.

---

## 2. Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 19 + TypeScript + Vite 7 + Tailwind 4 + Recharts |
| Backend API | FastAPI (Python 3.11+) |
| Database | SQLite (local file) |
| Queue | Redis (local, optional; in-process fallback) |
| ML Engine | PyTorch, Transformers, ONNX Runtime, Optuna |
| Deployment | Local host only (venv or Docker Compose) |
| Storage | Local filesystem (`ARTIFACT_STORE_PATH`) |

---

## 3. Repository Structure

```
Capstone-I/                    # GitHub repo root
├── apps/
│   ├── api/                   # FastAPI backend
│   │   ├── src/autoopt_api/
│   │   │   ├── main.py        # App factory + startup
│   │   │   ├── config.py      # pydantic-settings (.env driven)
│   │   │   ├── db.py          # SQLModel engine (Postgres/SQLite)
│   │   │   ├── models/model.py # All SQLModel table definitions
│   │   │   ├── routers/system.py # ALL API routes (single file)
│   │   │   ├── services/      # Business logic (state_machine, model_validation, etc.)
│   │   │   ├── queue/         # RQ client + tasks
│   │   │   └── security/      # Allowlists, upload validation
│   │   ├── migrations/        # Alembic (env.py reads DATABASE_URL from env)
│   │   └── pyproject.toml
│   ├── worker/                # RQ worker (can run locally or on Modal)
│   │   └── src/autoopt_worker/
│   │       ├── main.py        # RQ worker entrypoint
│   │       └── orchestrator.py # Job execution engine (the real worker logic)
│   └── web/                   # React frontend
│       ├── src/
│       │   ├── App.tsx        # Router setup (6 routes)
│       │   ├── api/client.ts  # All API calls (uses VITE_API_URL env var)
│       │   ├── hooks/useApi.ts # TanStack Query hooks
│       │   └── pages/         # 6 pages: Dashboard, NewJobWizard, JobDetails, ResultsComparison, Registry, SystemCapabilities
│       ├── vite.config.ts     # Dev proxy /api → localhost:8000
│       ├── .env.production.example # VITE_API_URL template (local builds)
│       └── package.json
├── ml-engine/                 # Framework-agnostic ML logic
│   └── src/autoopt_ml/
│       ├── loading/           # model_loader.py, dataset_loader.py, model_factory.py (create_tiny_bert)
│       ├── benchmark/         # harness.py (warmup + timed runs + memory), system_probe.py
│       ├── plugins/           # OptimizerPlugin protocol + 6 implementations
│       │   ├── base.py        # OptimizerPlugin abstract class + PluginConfig
│       │   ├── baseline.py    # No-op (reference)
│       │   ├── quant_dynamic_int8.py  # PyTorch dynamic INT8
│       │   ├── quant_onnx_int8.py     # Export to ONNX + optional INT8 quantize
│       │   ├── distillation.py        # Hinton KD loss (alpha*CE + (1-alpha)*T^2*KL)
│       │   ├── prune_attention_heads.py # Head importance scoring + prune_heads()
│       │   └── combined.py    # Composer (sequences other plugins)
│       ├── planner/           # candidate.py, compatibility.py, pareto.py, recommend.py, search.py
│       ├── export/            # artifact_store.py (LocalFS + S3/R2), checksums.py, manifest.py
│       ├── evaluation/        # metrics.py (accuracy, F1)
│       └── security/          # model_allowlist.py
├── infra/
│   ├── docker/                # api.Dockerfile, worker.Dockerfile, web.Dockerfile, nginx.conf
│   ├── scripts/
│   │   ├── bootstrap_dev.sh   # Environment verification
│   │   ├── seed_demo.py       # Seeds demo model + dataset + hardware profile
│   │   ├── startup.sh         # Docker entrypoint (migrations + optional SEED_DEMO + uvicorn)
├── .env.example               # Template for env vars (no secrets)
├── .env                       # REAL credentials (NEVER commit — in .gitignore)
├── .gitignore
├── docker-compose.yml
└── GUIDE.md                   # User guide (kid-friendly)
```

---

## 4. API Endpoints (all under /api/v1)

| Method | Path | Purpose |
|--------|------|---------|
| GET | /health | Liveness check → `{"status":"ok"}` |
| GET | /system/capabilities | CPU/RAM/plugin availability + DB stats |
| POST | /models | Register from HF Hub |
| POST | /models/upload | Upload .safetensors + config.json + tokenizer.json |
| GET | /models | List registered models |
| GET | /datasets | List datasets |
| POST | /datasets | Register dataset |
| GET | /hardware-profiles | List hardware profiles (auto-detected on boot) |
| POST | /jobs/preview | Show planned candidates before committing |
| POST | /jobs | Create job + candidates → spawns background worker thread |
| GET | /jobs | List jobs (dashboard) |
| GET | /jobs/{id} | Job detail with candidates |
| POST | /jobs/{id}/cancel | Set cancel_requested flag |
| GET | /jobs/{id}/metrics | All candidate metrics for comparison table |
| GET | /jobs/{id}/pareto | Pareto-optimal candidate IDs |
| GET | /jobs/{id}/recommendation | Deterministic recommendation text |
| GET | /artifacts/download/{candidate_id} | Download exported model file |
| GET | /candidates/{id}/manifest | Reproducibility manifest |
| GET/DELETE | /models/{id} | Model detail / delete (409 if referenced by active job) |
| GET | /jobs/{id}/candidates, /jobs/{id}/logs | Candidate list / job logs |
| POST | /candidates/{id}/retry | Clone a failed candidate and re-dispatch |
| GET | /artifacts/{id}[ /download] | Artifact metadata (no storage_path) / download |
| POST | /hardware-profiles | Create hardware profile |
| DELETE | /jobs/{id}, /datasets/{id} | Delete terminal job / unreferenced dataset |

---

## 5. Database Schema (SQLite, local)

9 tables, all with UUID PKs, created_at/updated_at, nullable owner_id (for future auth):

| Table | Key Fields |
|-------|-----------|
| models | hf_model_id, revision, architecture, num_parameters, status, label_map, checksum |
| datasets | hf_dataset_id, hf_config, text_column, label_column, splits, sampling_limit |
| hardware_profiles | cpu_model, cpu_cores, ram_mb, has_gpu, is_auto_detected |
| optimization_jobs | model_id FK, dataset_id FK, hardware_profile_id FK, objective, constraints, status, cancel_requested |
| candidate_runs | job_id FK, pipeline_spec (JSON), plugin_ids (JSON[]), status, is_baseline |
| optimization_steps | candidate_id FK, step_name, progress_pct |
| metrics | candidate_id FK, task_metric_value, model_size_bytes, p50/p95 latency, throughput, peak_ram |
| artifacts | candidate_id FK, kind, storage_path, size_bytes, checksum_sha256 |
| logs | job_id/candidate_id, severity, message |

Migrations managed by Alembic. `env.py` reads `DATABASE_URL` directly from environment (NOT from alembic.ini) to avoid configparser `%` interpolation issues with URL-encoded passwords.

---

## 6. Plugin Architecture

All plugins follow the `OptimizerPlugin` protocol (defined in `base.py`):

```python
class OptimizerPlugin(ABC):
    plugin_id: str
    def is_available(self) -> bool
    def prepare(self, model, tokenizer, config) -> dict
    def execute(self, prepared_state) -> Any  # returns modified model
    def export(self, result, output_dir) -> list[str]  # saves to disk
    def cleanup(self, output_dir)
```

**Critical design rule:** `execute()` MUST return a PyTorch model (not a dict/string/path). The orchestrator passes the result to the next plugin's `prepare()` or to `run_benchmark()`. The ONNX plugin was the hardest to get right — it used to return a dict `{"format": "onnx", "path": ...}` which crashed the benchmark. Fixed by stashing the ONNX path as `model._autoopt_onnx_quantized_path` and returning the model.

---

## 7. Local Deployment

AutoOpt is a **local-host project**: no cloud services, no hosted database,
no external artifact storage. Everything runs on the developer's machine.

### Services (all local)

| Service | How | Purpose |
|---------|-----|---------|
| Frontend | Vite dev server (`:5173`) or nginx in Docker | React UI |
| API | uvicorn (`:8000`) | FastAPI backend |
| Worker | RQ worker process, or in-process thread fallback | Job execution |
| Database | SQLite file (`DATABASE_URL=sqlite:///./autoopt_dev.db`) | All app data |
| Queue | Local Redis (`redis://localhost:6379/0`), optional | RQ job queue |
| Artifacts | Local filesystem (`./artifacts`) | Exported model files |
| HF cache | Local filesystem (`./hf_cache`) | Downloaded models/datasets |

### How the API container starts (Docker)

`infra/scripts/startup.sh` runs in sequence:
1. `alembic upgrade head` (reads `DATABASE_URL` from env; fails loudly on error)
2. Seed demo data **only if** `SEED_DEMO=true`
3. Start uvicorn on `$PORT` (default 8000)

### How jobs auto-process

`POST /jobs` enqueues to RQ when Redis is reachable. If enqueue fails and
`ALLOW_INPROCESS_FALLBACK` is enabled (default), the API process runs the job
on a background thread instead. The worker loads the job's registered HF
model + dataset from the local HF cache / Hub, benchmarks each candidate,
measures accuracy on the eval split, and writes artifacts under
`ARTIFACT_STORE_PATH`. Set `AUTOOPT_DEMO_TINY_BERT=true` only for fast demos
with unmeasured quality (`demo_unmeasured` metric).

### Environment variables

Copy `.env.example` to `.env` (gitignored). Local defaults need no secrets:

```
DATABASE_URL=sqlite:///./autoopt_dev.db
REDIS_URL=redis://localhost:6379/0
ARTIFACT_STORE_PATH=./artifacts
CORS_ALLOWED_ORIGINS=http://localhost:5173,http://localhost:3000
AUTOOPT_API_KEY=            # optional; leave empty for open local dev mode
```

The frontend talks to the API same-origin (`/api/v1`) via the Vite dev proxy
or the Docker nginx proxy; set `VITE_API_URL` only for split local setups.

---

## 8. Current State & Known Issues

### What works (verified)

- ✅ Model registration from HF Hub (tolerates broken configs, falls back to raw JSON)
- ✅ Dataset registration
- ✅ Hardware auto-detection
- ✅ Job creation with 7-candidate preview
- ✅ Background job processing (auto, no manual worker needed)
- ✅ All 7 preset candidates run end-to-end (failures reported honestly): Baseline, Dynamic INT8 (benchmark-only; no safe standalone export, see plugin), ONNX INT8, Distillation (real training on the job dataset), Head Pruning (structural slicing, ONNX export), Distill+ONNX, Prune+ONNX
- ✅ Real file sizes from exported artifacts in metrics
- ✅ Artifact export with checksums
- ✅ Download endpoint serves model files
- ✅ Pareto chart (Recharts scatter) on Results Comparison page
- ✅ Comparison table with metrics
- ✅ Dashboard with live job status
- ✅ Local frontend → API communication (Vite proxy / nginx)
- ✅ 13/13 unit + integration tests pass
- ✅ Ruff lint: 0 errors
- ✅ TypeScript: clean
- ✅ Frontend builds successfully

### Known limitations

1. **Demo mode is opt-in** — `AUTOOPT_DEMO_TINY_BERT=1` benchmarks a hardcoded tiny BERT with unmeasured quality (`demo_unmeasured` metric). Default (off) loads the job's registered HF model + dataset and measures real accuracy.
2. **ONNX quantization often fails** — `onnxruntime.quantization.quantize_dynamic` produces shape errors on some architectures. Currently falls back to raw ONNX export (smaller file, but INT8 quantization is best-effort).
3. **All candidates in demo use `create_tiny_bert()`** — Not real models. This is by design for fast demos. To use real HF models, the worker needs to download them (slow, needs disk space).
4. **No GPU support by default** — jobs run on CPU. GPU is detected in code (`torch.cuda.is_available`) but benchmarking forces CPU.
5. **Artifact persistence** — The worker copies artifacts under `ARTIFACT_STORE_PATH` with sizes/checksums taken from the source files.
6. **Redis queue not actively used** — The auto-processing thread bypasses the RQ queue entirely. Redis is installed but the queue mechanism is dormant.
7. **Frontend doesn't show file upload progress** — Model upload via multipart works but has no progress bar.

---

## 9. Testing

```bash
# Run all tests
cd Capstone-I && source .venv/bin/activate
pytest ml-engine/tests/ -v

# ml-engine: unit (planner, plugins, security) + integration (baseline benchmark, dynamic int8); apps/api: API tests (auth, validation, upload safety, job guards)
```

Tests are fast and hermetic: `ml-engine/tests/conftest.py` sets `HF_HUB_OFFLINE=1` and `create_tiny_bert()` falls back to a local char tokenizer. Run: `pytest ml-engine/tests apps/api/tests -q`.

CI runs on GitHub Actions (`.github/workflows/ci.yml`): ruff lint → mypy type check → pytest → frontend TypeScript check → frontend build.

---

## 10. Local Development Quick Start

```bash
cd Capstone-I
source .venv/bin/activate
pip install -e ml-engine -e apps/api -e apps/worker
cd apps/api && alembic upgrade head && cd ../..
cd apps/web && npm install && cd ../..

# Terminal 1: API
uvicorn autoopt_api.main:app --reload --port 8000

# Terminal 2: Frontend
cd apps/web && npm run dev

# Optional: Process jobs locally
export DATABASE_URL="postgresql://..."
python -c "from autoopt_worker.orchestrator import execute_job_wrapper; execute_job_wrapper('<job-uuid>')"
```

---

## 11. Git Workflow

- **Remote:** `git@github.com:X-Xer0/Capstone-I.git` (SSH)
- **Branch:** `main`
- **Deployment:** local only — `docker compose up --build` or the venv quick-start in README.md
- **Don't commit:** `.env` (filtered by `.gitignore`), `node_modules/`, `__pycache__/`, `.venv/`, `artifacts/`, `hf_cache/`, `*.db`

---

## 12. Key Architectural Decisions

1. **Single router file** (`system.py`) — All API routes in one file to avoid circular imports and simplify iteration. Was originally 7 separate router files; consolidated during cloud deployment push.
2. **SQLModel + Alembic** — DB schema defined in `models/model.py`. Alembic handles migrations. `init_db()` is a no-op because migrations create tables.
3. **enum.StrEnum** (not `str, enum.Enum`) — Required by ruff lint. Available since Python 3.11 (our minimum).
4. **No `trust_remote_code=True`** — Hard security requirement. Architecture is validated against an allowlist in `model_allowlist.py`.
5. **Polling for frontend progress** — TanStack Query refetches every 3s while job is active, stops on terminal status. No WebSockets (intentional for MVP simplicity).
6. **Model loader tolerates failures** — Falls back from AutoConfig to raw config.json download, and allows registration even if weights can't load (num_params = 0). This lets users register models with broken/old configs.
7. **Benchmark harness uses fixed protocol** — 3 warmup + 10 timed reps at batch_size=1, max_sequence_length=32 for demo mode. Same procedure for every candidate (comparability).
