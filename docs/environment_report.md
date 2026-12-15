# AutoOpt Environment Report (Phase 0)

> Historical snapshot of the author's machine (2026-08-03). Not a spec:
> versions/paths here supersede nothing — see `pyproject.toml` files and
> `README.md` for current requirements.

**Generated:** 2026-08-03
**Host:** Arch Linux (rolling), x86_64

## Summary

| Item | Value | Status |
|------|-------|--------|
| OS | Arch Linux (rolling) | OK |
| Python (default) | 3.14.6 | OK (>= 3.11 required) |
| Python 3.10 (alt) | 3.10.19 | Available |
| Node.js | v26.5.0 | OK (>= 20 required) |
| npm | 12.0.1 | OK |
| pnpm | 11.3.0 | Available |
| CPU | Intel Core i3-1005G1, 4 cores | OK |
| AVX2 | Supported | OK (benefits ONNX Runtime INT8) |
| AVX-512 | Supported (multiple sub-flags) | OK (benefits ONNX Runtime INT8) |
| RAM | 7.5 GB total, ~3 GB available | Tight for training |
| Disk | 890 GB free | OK |
| GPU | Intel Iris Plus Graphics G1 (iGPU) | No CUDA (as expected) |
| Docker | NOT INSTALLED | Local-dev mode required |
| Redis | NOT INSTALLED | Install or skip for early phases |
| PostgreSQL | NOT INSTALLED | Use SQLite for dev, install later |
| git | 2.55.0 | OK |

## Resolved Dependency Versions

### Python Backend & ML Engine

| Package | Latest Stable | Notes |
|---------|--------------|-------|
| torch | 2.13.0 | CPU-only build sufficient |
| transformers | 5.14.1 | HF model loading |
| fastapi | 0.141.1 | Backend framework |
| sqlmodel | 0.0.39 | ORM |
| alembic | 1.18.5 | Migrations |
| redis | 8.1.0 | Queue client (needs Redis server) |
| rq | 2.10.0 | Queue worker |
| optuna | 4.9.0 | Multi-objective search |
| optimum | 2.2.0 | HF to ONNX |
| onnxruntime | 1.28.0 | Inference runtime |
| uvicorn | 0.52.1 | ASGI server |
| pydantic-settings | 2.14.2 | Config management |
| psutil | 7.2.2 | System probes |
| safetensors | 0.8.0 | Safe model serialization |
| datasets | TBD | HF datasets loading |
| evaluate | TBD | Metrics computation |

### Frontend (Node.js)

| Package | Latest Stable | Notes |
|---------|--------------|-------|
| react | 19.2.8 | UI library |
| react-router-dom | 7.18.2 | Client routing |
| @tanstack/react-query | 5.101.4 | Server state |
| recharts | 3.10.1 | Charting |
| vite | 8.2.0 | Build tool |
| tailwindcss | 4.3.3 | CSS framework |

## Demo Model / Dataset Resolution

- **Primary teacher model:** `textattack/bert-base-uncased-SST-2` (to be verified at load time)
- **Fallback teacher:** `distilbert-base-uncased-finetuned-sst-2-english`
- **Primary dataset:** GLUE SST-2 (via `datasets` library, config: `sst2`)
- **Fallback dataset:** AG News (via `datasets` library, config: `ag_news`)
- **Smoke test model:** `prajjwal1/bert-tiny` or tiny 2-layer BERT config built locally

## Key Risks

1. **Python 3.14 is very new** (released 2025+). Some ML packages may not have pre-built wheels. If install fails, fall back to Python 3.10.19 (also installed) and update pip/packaging tools.
2. **No Docker** -- Must use local-developer mode for all phases. Compose demo deferred until Docker is installed.
3. **No Redis/PostgreSQL installed locally** -- For early phases, use SQLite backend. Install Redis when Phase 4 (queue) begins.
4. **7.5 GB RAM** -- Training workloads must use minimal settings (tiny models, small batch sizes, few epochs). Sequential candidate execution is mandatory.

## "Verify at Implementation Time" Items Resolved

- [x] OS/CPU/RAM/GPU/AVX flags confirmed
- [x] Python and Node versions confirmed acceptable
- [x] Docker availability confirmed (not installed → local-dev mode)
- [x] PyPI/NPM package latest versions checked
- [ ] Demo model/dataset ids confirmed loadable (Phase 1 task)
- [ ] Exact Optuna NSGA-II Sampler API confirmed (Phase 9 task)
- [ ] Optimum ONNX Runtime API confirmed (Phase 3 task)
- [ ] `model.prune_heads()` behavior confirmed (Phase 7 task)
