# AutoOpt - User Guide

## What is AutoOpt?

AutoOpt helps you make your AI models smaller and faster. You give it a model, a dataset, and tell it what matters to you (smaller size? faster speed?). AutoOpt tries different compression techniques and tells you which one works best — with real numbers to prove it.

Think of it like a personal trainer for AI models: it tests different "workouts" (quantization, pruning, distillation) and shows you the results.

---

## How to Install & Run

### Method 1: The Easy Way (Python virtual environment)

**You need:** Python 3.11 or newer, Node.js 20 or newer.

```bash
# Step 1: Download the code
cd /path/to/autoopt

# Step 2: Create a Python environment (one-time setup)
python3 -m venv .venv
source .venv/bin/activate

# Step 3: Install Python packages (one-time, takes 2-5 minutes)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ml-engine -e apps/api -e apps/worker
pip install transformers datasets evaluate safetensors optimum onnxruntime optuna psutil
pip install fastapi "uvicorn[standard]" pydantic-settings sqlmodel alembic redis rq

# Step 4: Install frontend packages (one-time)
cd apps/web && npm install && cd ../..

# Step 5: Seed demo data
.venv/bin/python infra/scripts/seed_demo.py

# Step 6: Start the backend (Terminal 1)
.venv/bin/uvicorn autoopt_api.main:app --host 0.0.0.0 --port 8000 --reload

# Step 7: Start the frontend (Terminal 2)
cd apps/web && npx vite --host 0.0.0.0 --port 5173

# Step 8: Open your browser
# Go to → http://localhost:5173
```

### Method 2: Docker (if you have Docker installed)

```bash
docker compose up --build
# Open http://localhost:5173
```

---

## How to Use AutoOpt

### Step 1: The Dashboard

When you open the app, you'll see the **Dashboard**. It shows:
- Your computer's specs (CPU cores, RAM)
- How many models and datasets you have
- A list of your optimization jobs
- Quick action buttons

### Step 2: Register a Model (if needed)

The demo data already includes a model. But if you want to use your own:

1. Click **Registry** in the top navigation
2. Make sure the **Models** tab is selected
3. Type a Hugging Face model ID (like `bert-base-uncased` or `textattack/bert-base-uncased-SST-2`)
4. Click **Register**

AutoOpt will check the model and show it in the list.

### Step 3: Register a Dataset (if needed)

Same as above, but on the **Datasets** tab. Enter a Hugging Face dataset ID like `glue` (for SST-2) or `ag_news`.

### Step 4: Create a New Optimization Job

This is the fun part!

1. Click **New Optimization Job** on the Dashboard
2. **Choose a Model** - Select from the dropdown or register a new one
3. **Choose a Dataset** - Same thing, pick or register
4. **Pick Hardware** - Usually you want "Local CPU (auto-detected)"
5. **Set Your Goals:**
   - **Objective**: What matters most to you?
     - *Smallest Size*: You want the tiniest model possible
     - *Fastest*: You want the quickest response time
     - *Best Quality Under Limits*: You set a size limit, it finds the best within it
     - *Balanced*: Good mix of everything
   - **Max Model Size**: Drag the slider to set the biggest model you'll accept
   - **Min Quality**: How much accuracy are you willing to trade? (85% means "keep at least 85% of original accuracy")
6. Click **Review** to see what you've chosen
7. Click **Preview Plan** to see which techniques AutoOpt will try
8. Click **Launch Job** to start!

### Step 5: Watch the Progress

After launching, you'll see the **Job Details** page. It shows:

- A progress bar at the top
- Each "candidate" (a compression technique being tested)
- Status badges: QUEUED → RUNNING → COMPLETED (or FAILED)

The page updates automatically. You don't need to refresh.

### Step 6: View the Results

When the job finishes, click **View Results**. You'll see:

- **Recommendation**: A plain-English suggestion at the top telling you which candidate is best for your goals, with specific numbers showing why.

- **Pareto Frontier Chart**: A scatter plot showing all candidates. Points in the lower-left corner are best (smaller AND faster). Blue points are "Pareto optimal" — meaning nothing is strictly better than them in every way.

- **Comparison Table**: A table with every candidate's:
  - Size (in megabytes)
  - P95 Latency (how fast it responds, in milliseconds)
  - Throughput (how many predictions per second)
  - Peak RAM usage
  - Whether it's Pareto optimal

### Step 7: Download Your Optimized Model

On the Results page, click **Download** next to a completed candidate to grab its artifact (safetensors weights or ONNX file, depending on the technique).

---

## What Each Technique Does

| Technique | What It Does | When To Use |
|-----------|-------------|-------------|
| **Baseline** | No changes — just measures the original model | Reference point |
| **Dynamic INT8** | Compresses the math from 32-bit to 8-bit numbers | Want a quick, easy size reduction |
| **ONNX INT8** | Exports to ONNX + compresses to 8-bit | Want the best CPU speed boost |
| **Distillation** | Trains a smaller model to mimic the big one | Want maximum size reduction |
| **Head Pruning** | Removes unnecessary attention heads | Want moderate size + speed gains |
| **Combined** | Distill + Quantize together | Want the most aggressive optimization |

---

## The Research Contribution

AutoOpt doesn't invent new compression algorithms. Instead, it solves the question: **"Which technique should I use for MY model, on MY hardware, with MY constraints?"**

Every candidate is independently benchmarked under identical conditions. The results are measured, not assumed. Failed candidates stay visible (not hidden) so you can see why they didn't work.

The recommendation is generated deterministically from the actual measurements — never from a language model guessing.

---

## Troubleshooting

### "Port already in use"
Kill existing processes:
```bash
pkill -f uvicorn
pkill -f vite
```

### "Module not found"
Make sure you're in the virtual environment:
```bash
source .venv/bin/activate
```

### "Out of memory"
AutoOpt needs ~3 GB of free RAM. Close other programs first, or set lower experiment budgets.

### API shows empty data
Run the seed script:
```bash
.venv/bin/python infra/scripts/seed_demo.py
```

### Can't connect to Redis
Jobs execute through Redis/RQ when available. If Redis is unreachable and
`AUTOOPT_API_KEY` in-process fallback is enabled (`ALLOW_INPROCESS_FALLBACK`,
default on for local dev), the API process runs jobs on a background thread
instead. The UI and API work either way; check the server logs to see which
path ran.
- Install Redis with: `sudo pacman -S redis` (Arch) or `sudo apt install redis` (Ubuntu)

---

## File Structure (for developers)

```
autoopt/
├── apps/api/          # FastAPI backend (Python)
├── apps/worker/       # RQ worker (job runner)
├── apps/web/          # React frontend (TypeScript)
├── ml-engine/         # ML logic (model loading, plugins, planner)
├── infra/             # Docker configs, scripts
└── docs/              # Documentation
```
