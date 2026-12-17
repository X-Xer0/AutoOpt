<h1 align="center">AutoOpt</h1>

<p align="center">A local web platform that tries model compression methods and compares them for a given model, dataset, and set of constraints.</p>

---

[Quick start](#quick-start) · [What it does](#what-it-does) · [Project layout](#project-layout) · [License](#license)

---

AutoOpt takes a Hugging Face sequence-classification model, a text
classification dataset, a target hardware profile, and your constraints and
objectives, then benchmarks compression options and compares the results so
you can pick a pipeline with real numbers behind it. It is for people who
want a smaller or faster text-classification model and a way to compare
options locally, instead of guessing.

## Quick start

With Docker installed, build and start all services (web, API, worker, and
Redis) from the `docker-compose.yml` in this repo:

```bash
docker compose up --build
```

Then open `http://localhost:5173`. The API runs on port 8000.

Gotcha: without Docker, use the local setup instead — Python 3.11 or newer
and Node.js 20 or newer, the packages in `ml-engine/pyproject.toml`,
`apps/api/pyproject.toml`, and `apps/worker/pyproject.toml`, plus
`npm install` in `apps/web`. `./run_local.sh` then starts the API and
frontend; [GUIDE.md](GUIDE.md) walks through every step.

## What it does

- [apps/web](apps/web): the React and TypeScript web interface (`npm run dev`
  runs Vite; `npm run build` typechecks and builds).
- [apps/api](apps/api): the FastAPI backend (`autoopt_api.main:app`, served
  with uvicorn on port 8000).
- [apps/worker](apps/worker): the job worker that runs compression jobs.
- [ml-engine](ml-engine): the model compression and optimization logic,
  separate from the web app and API.
- [infra](infra): Docker files under `infra/docker/` and helper scripts
  under `infra/scripts/`, including the demo seed script.

[GUIDE.md](GUIDE.md) is the user guide, from installing to creating a job
and reading the results. [docs/environment_report.md](docs/environment_report.md)
records the development environment.

## Project layout

```
AutoOpt/
├── apps/web/       # React frontend
├── apps/api/       # FastAPI backend
├── apps/worker/    # background job worker
├── ml-engine/      # compression and optimization logic
├── infra/          # Docker files and helper scripts
├── docs/           # project notes
└── docker-compose.yml  # all services in Docker
```

## License

MIT License. See [LICENSE](LICENSE) for the full text.
