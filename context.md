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
| Database | PostgreSQL (Supabase cloud) |
| Queue | Redis (Upstash cloud) |
| ML Engine | PyTorch, Transformers, ONNX Runtime, Optuna |
| Deployment | Railway (API), Vercel (frontend) |
| Storage | Cloudflare R2 (S3-compatible) |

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
│       ├── .env.production    # VITE_API_URL for Vercel builds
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
│   │   ├── startup.sh         # Railway entrypoint (migration + seeding + uvicorn)
├── .env.example               # Template for env vars (no secrets)
├── .env                       # REAL credentials (NEVER commit — in .gitignore)
├── .gitignore
├── vercel.json                # Vercel build config (framework: vite, output: apps/web/dist)
├── railway.json               # Railway service config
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

## 5. Database Schema (PostgreSQL on Supabase)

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

## 7. Cloud Deployment

### Current active services

| Service | URL | Purpose |
|---------|-----|---------|
| **Vercel** | https://localhost | Frontend (React, built from GitHub push) |
| **Railway** | https://localhost | API + auto-worker (FastAPI, Docker) |
| **Supabase** | postgresql://db.<project-ref>.supabase.co:5432 | PostgreSQL database |
| **Upstash** | rediss://<instance>.upstash.io:6379 | Redis (job queue, currently unused since worker runs in-process) |
| **Cloudflare R2** | https://...r2.cloudflarestorage.com (bucket: autoopt-models) | Model artifact storage |

### How Railway starts

`infra/scripts/startup.sh` runs in sequence:
1. Check if DB has leftover tables from a failed deploy → clean them
2. Run `alembic upgrade head` (reads DATABASE_URL from env)
3. Seed demo data (model + dataset + hardware profile) if empty
4. Start uvicorn on `$PORT` (Railway assigns this dynamically)

### How jobs auto-process

In `system.py`, after creating a job:
```python
threading.Thread(target=_process_job_background, args=(job.id, settings.database_url), daemon=True).start()
```

This means **no separate worker is needed** for demo-scale jobs. The Railway API container processes jobs in a background thread. Jobs take ~60-90 seconds for 7 candidates (ultra-tiny mode: 2-layer BERT, 32 tokens, 3 warmup + 10 timed reps).

### Environment variables

These are set in the Railway dashboard (NOT in code; values must never be
committed — a previous version of this file contained live credentials,
which must be treated as compromised and rotated):

```
DATABASE_URL=postgresql://postgres:<password>@db.<project-ref>.supabase.co:5432/postgres
REDIS_URL=rediss://default:<password>@<instance>.upstash.io:6379
R2_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com
R2_ACCESS_KEY=<access-key>
R2_SECRET_KEY=<secret-key>
R2_BUCKET=autoopt-models
AUTOOPT_API_KEY=<shared-api-key>   # required by the API when set (X-API-Key header)
```

These are set in Vercel dashboard:

```
VITE_API_URL=https://localhost/api/v1
```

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
- ✅ Vercel → Railway API communication
- ✅ 13/13 unit + integration tests pass
- ✅ Ruff lint: 0 errors
- ✅ TypeScript: clean
- ✅ Frontend builds successfully

### Known limitations

1. **Demo mode is opt-in** — `AUTOOPT_DEMO_TINY_BERT=1` benchmarks a hardcoded tiny BERT with unmeasured quality (`demo_unmeasured` metric). Default (off) loads the job's registered HF model + dataset and measures real accuracy.
2. **ONNX quantization often fails** — `onnxruntime.quantization.quantize_dynamic` produces shape errors on some architectures. Currently falls back to raw ONNX export (smaller file, but INT8 quantization is best-effort).
3. **All candidates in demo use `create_tiny_bert()`** — Not real models. This is by design for fast demos. To use real HF models, the worker needs to download them (slow, needs disk space).
4. **No GPU support in deployed setup** — Railway runs CPU-only. GPU is supported in code (`torch.cuda.is_available`) but not configured.
5. **Artifact persistence** — The worker copies artifacts to local storage or R2 and records sizes/checksums from the source files. On Railway, set the R2 env vars (or a persistent volume) or artifacts live on ephemeral container disk.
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
- **Push triggers:** Vercel auto-deploys frontend, Railway auto-deploys backend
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
