# Serving Queries During a Partial Embedding Migration

CSC2508 term project. This folder is the starting point: it downloads the data,
embeds it once with each model, and checks that the pipeline reproduces published
scores before any migration experiment is built on top of it.

**Why start here:** every later number (E0 to E3) is a percentage of the full-rebuild
score. If the full-rebuild score is wrong, everything downstream is wrong too. So the
first milestone is boring on purpose: match published numbers.

Commands below are for **Windows CMD**. The project uses **uv** for Python, packages and
running scripts, and **GitHub** for version control.

---

## The plan at a glance

| Week | Goal | Done when |
| --- | --- | --- |
| **1 (this folder)** | Setup, data, embeddings, baseline check | `results\baselines.csv` matches published nDCG@10 within ~1.5 points, HNSW check looks right |
| 2 | E0: reproduce Drift-Adapter on AG News | Recall retention near the paper's 0.97 to 0.99 for MiniLM to MPNet |
| 3 | E1: migration simulation, five serving strategies | Quality-versus-p curves for every strategy, dataset and model pair |
| 4 | E2 (HNSW effect) and E3 (re-embedding order) | ANN recall split by native/translated docs; p* for each order |
| 5+ | Analysis, figures, report | 10-page ACM paper |

---

## Part 0: before writing any code (15 minutes)

1. **Check the course's AI-use policy** and how it wants AI help disclosed. Note it down
   now, because it decides how you write the report later.
2. **Write down the final report deadline** and work back from it.
3. **Start a lab notebook.** A plain `NOTES.md` in this folder is enough: date, what you
   ran, what came out, anything odd. You'll lean on it for the methodology section.

---

## Part 1: install the tools (once per computer)

Open **CMD** and run:

```bat
winget install --id astral-sh.uv -e
winget install --id Git.Git -e
winget install --id GitHub.cli -e
```

**Close CMD and open a new one** so it picks up the new programs, then check:

```bat
uv --version
git --version
gh --version
```

Each should print a version number.

### Check the NVIDIA driver

The project installs PyTorch built for CUDA 13.0, which needs a recent NVIDIA driver
(the 580 series or newer):

```bat
nvidia-smi
```

Look at **Driver Version** in the top row. If it's below 580, update it through the
NVIDIA App (or GeForce Experience), or from nvidia.com/drivers. If you can't update,
see "GPU not found" under Troubleshooting for a version that works with older drivers.

---

## Part 2: set up Git and GitHub (once per computer)

Tell Git who you are (use the email on your GitHub account):

```bat
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global init.defaultBranch main
git config --global core.autocrlf true
```

`core.autocrlf true` stops Windows line endings from showing up as changes on every line.

Log in to GitHub from the terminal:

```bat
gh auth login
```

Answer the prompts: **GitHub.com**, **HTTPS**, **Yes** (authenticate Git with your GitHub
credentials), **Login with a web browser**. It shows a one-time code, opens the browser,
and you paste the code there. Check it worked:

```bat
gh auth status
```

---

## Part 3: set up the project

### 3.1 Put the folder somewhere sensible

Unzip `embedding-migration.zip` to a folder that **OneDrive doesn't sync**. Downloaded
models and embeddings run to a few GB, and OneDrive syncing them slows everything down.
For example:

```bat
mkdir %USERPROFILE%\projects
```

Unzip into `%USERPROFILE%\projects`, so the project is at
`%USERPROFILE%\projects\embedding-migration`. Then:

```bat
cd /d %USERPROFILE%\projects\embedding-migration
```

### 3.2 Create the environment

```bat
uv sync
```

This one command:
- downloads Python 3.12 if you don't have it (the version is set in `.python-version`)
- creates a `.venv` folder in the project
- installs every package from `pyproject.toml`, with PyTorch from the CUDA 13.0 index
- writes `uv.lock`, which pins the exact version of all ~140 packages

The first run downloads PyTorch with its CUDA libraries (a few GB), so give it some
time. Later runs take seconds.

### 3.3 Check the GPU and run the tests

```bat
uv run python scripts\00_check_gpu.py
```

Expect something like:

```
PyTorch 2.14.1+cu130
CUDA available: yes (13.0)
GPU: NVIDIA GeForce RTX 3060 Laptop GPU
```

Then the tests, which use a tiny made-up dataset and a fake model, so they download
nothing:

```bat
uv run pytest
```

You should see `8 passed`. If not, fix that before going on (see Troubleshooting).

### 3.4 Open it in VS Code

```bat
code .
```

Then `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one in `.venv`
(`.venv\Scripts\python.exe`). Install the **Ruff** extension if you haven't. It reads the
rules from `pyproject.toml`. To lint from the terminal: `uv run ruff check .`

### How uv works day to day

| You want to | Run |
| --- | --- |
| Run a script | `uv run python scripts\02_embed.py` |
| Add a package | `uv add scipy` (updates `pyproject.toml` and `uv.lock`) |
| Add a dev-only tool | `uv add --dev ipykernel` |
| Remove a package | `uv remove scipy` |
| Get back to exactly the locked versions | `uv sync` |

**Don't use `pip install` in this project.** Packages installed that way aren't recorded
in `uv.lock`, so they silently go missing on another machine. You also never need to
activate the `.venv`: `uv run` uses it automatically.

---

## Part 4: put it on GitHub

From the project folder:

```bat
git init
git add .
git status
```

Check the list `git status` prints. You should see `pyproject.toml`, `uv.lock`,
`.python-version`, `src\`, `scripts\`, `tests\` and `README.md`. You should **not** see
`.venv`, `data` or `cache`. `.gitignore` keeps those out, because they're large and can
be rebuilt.

```bat
git commit -m "Project skeleton: data loading, embeddings, baseline check"
gh repo create embedding-migration --private --source=. --remote=origin --push
```

That creates a private repo on your GitHub account and pushes to it. To see it in the
browser:

```bat
gh repo view --web
```

**From now on, after each step that works:**

```bat
git add -A
git commit -m "Short note on what changed"
git push
```

Commit `uv.lock` whenever it changes. It's what makes the environment reproducible,
and the report can say so.

---

## Part 5: download the data

```bat
uv run python scripts\01_download_data.py
```

Downloads SciFact, NFCorpus and FiQA from the BEIR server into `data\`, then checks the
sizes. Expected:

```
scifact   docs=  5183  test queries= 300  ... OK
nfcorpus  docs=  3633  test queries= 323  ... OK
fiqa      docs= 57638  test queries= 648  ... OK
```

If any line says MISMATCH, delete that dataset's folder in `data\` and run it again.

---

## Part 6: embed everything

Start with the smallest case, so the whole loop is tested in a minute or two:

```bat
uv run python scripts\02_embed.py --datasets scifact --models minilm
uv run python scripts\03_check_baselines.py
```

If MiniLM on SciFact comes out near **64.5** nDCG@10, the pipeline works. Then embed the
rest. The RTX 3060's 6 GB handles a batch size of 128:

```bat
uv run python scripts\02_embed.py --batch-size 128
```

Notes:
- The script prints `Device: cuda` at the start. If it says `cpu`, stop and fix the GPU
  first (see Troubleshooting). It still works on the CPU, just much slower.
- Saved embeddings are skipped on re-runs, so you can stop and resume.
- Each model downloads from Hugging Face the first time: roughly 90 to 130 MB for MiniLM
  and bge-small, about 420 MB for MPNet.
- **bge-small needs an instruction in front of each query** ("Represent this sentence
  for searching relevant passages: "), not in front of documents. `src\config.py`
  handles this. Forgetting it is the most common reason bge scores come out low.
- Disk: the largest file (FiQA × MPNet) is about 180 MB. All the embeddings together
  are well under 1 GB.
- Commit when it's done (the `cache\` folder stays local; only code goes to GitHub).

---

## Part 7: check the baselines

```bat
uv run python scripts\03_check_baselines.py
```

For every embedded dataset and model this does exact search, scores nDCG@10 and
Recall@100, compares with the published number, then builds an HNSW index and measures
how close it gets to exact search.

**Published nDCG@10 to match** (full rebuild, ×100):

| Model | SciFact | NFCorpus | FiQA |
| --- | --- | --- | --- |
| MiniLM (old model A) | 64.5 | 31.7 | *look up* |
| MPNet (B1) | 65.6 | *look up* | 50.0 |
| bge-small (B2) | 71.3 | 34.3 | 40.3 |

Sources: bge from its model card's MTEB results; MPNet SciFact/FiQA from MTEB numbers
quoted in the fin-mpnet-base model card; MiniLM SciFact/NFCorpus from arXiv 2609.15576.
Fill in the three blanks from the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
(task: Retrieval, metric: nDCG@10) and update `PUBLISHED_NDCG10` in `src\config.py`.

**Within about 1.5 points is a match.** Small gaps come from different maximum input
lengths or library versions. One published source puts MPNet on SciFact at 64.1 rather
than 65.6, which shows how much setups vary.

**HNSW check (`results\hnsw_check.csv`):** ANN recall@10 should rise towards 1.0 as
`ef_search` grows. On SciFact and NFCorpus it will be close to 1.0 even at low values,
because the collections are small. FiQA is where you should see a real gap at
`ef_search` 16 or 32. That gap is what experiment E2 needs, so note how big it is.

---

## Week 1 is done when

- [ ] `uv run pytest` passes and `00_check_gpu.py` shows the RTX 3060
- [ ] The repo is on GitHub with `uv.lock` committed
- [ ] All three datasets downloaded with the expected sizes
- [ ] 9 embedding sets saved (3 datasets × 3 models)
- [ ] `baselines.csv`: every row within ~1.5 points of its published number, or the gap
      explained in `NOTES.md`
- [ ] `hnsw_check.csv`: you know which `ef_search` values make FiQA's HNSW recall drop
      below about 0.95
- [ ] Results committed and pushed

These baseline numbers go straight into the report's methodology section ("our pipeline
reproduces published scores to within X points").

---

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `uv`, `git` or `gh` "is not recognized" | CMD opened before the install | Close CMD and open a new one |
| `00_check_gpu.py` says no GPU, version ends in `+cpu` | PyTorch came from PyPI, not the CUDA index | Check `[tool.uv.sources]` in `pyproject.toml` is intact, then `uv sync --reinstall-package torch` |
| No GPU, version ends in `+cu130` | Driver too old for CUDA 13 | Update the NVIDIA driver to 580 or newer. If you can't, change both `cu130` entries in `pyproject.toml` to `cu126` and run `uv sync` (PyTorch 2.14 is the last release with CUDA 12.6 builds) |
| `uv sync` can't find a torch version | The CUDA index has no build for that combination | Make sure `.python-version` says 3.12 |
| bge scores well below 71.3 / 34.3 / 40.3 | Query instruction missing | Check `query_prefix` in `src\config.py`; delete `cache\<dataset>\bge` and re-embed |
| Every model is several points low | Title not joined to text, or vectors not normalized | `load_beir` joins title and text; `encode` uses `normalize_embeddings=True`. Don't change these |
| `RuntimeError: Cached ids ... don't match` | Dataset re-downloaded or changed after embedding | Delete that model's folder under `cache\<dataset>\` and re-run Part 6 |
| `CUDA out of memory` | Batch too big for 6 GB | `--batch-size 32` |
| Hugging Face warns about symlinks | Windows without Developer Mode | Harmless. To silence it: `setx HF_HUB_DISABLE_SYMLINKS_WARNING 1`, then open a new CMD |
| `git push` asks for a password | Git isn't using the GitHub login | Run `gh auth setup-git`, then push again |

---

## What's next: Week 2 (E0, reproducing Drift-Adapter)

Drift-Adapter's setup, from the paper:
- Database items sampled from AG News's training set; queries are 10,000 test-set
  documents, kept separate from the database.
- Ground truth = exact kNN with the **new** model (MPNet) for both queries and items.
- Adapters trained on 20,000 paired embeddings sampled from the database, with an 80/20
  train/validation split for the low-rank affine and MLP adapters.
- Metric: recall@10 of adapted search, divided by the new model's own recall@10 (they
  call it ARR). Reported on AG News: 0.983 (low-rank affine), 0.992 (MLP).

One mismatch to note: the paper says it uses a 1-million-item database "randomly
sampled" from the training set, but AG News's training set has only 120,000 articles.
Use all 120,000 and say so in the report. This is why the proposal says "reduced scale".

AG News isn't a BEIR dataset. It loads with the Hugging Face `datasets` library, which
is already in `pyproject.toml`. Week 2's code will add a loader for it plus the adapters
in `src\adapters.py`.

---

## Folder layout

```
embedding-migration/
├── README.md               this guide
├── pyproject.toml          packages and tool settings (uv, pytest, ruff)
├── uv.lock                 exact package versions (created by uv sync; commit it)
├── .python-version         3.12
├── src/
│   ├── config.py           datasets, models, folders, published scores
│   ├── data.py             download + load BEIR
│   ├── embed.py            encode text, save/load embeddings
│   ├── search.py           exact + HNSW search, ANN recall
│   └── metrics.py          nDCG@10, Recall@100 via pytrec_eval
├── scripts/
│   ├── 00_check_gpu.py
│   ├── 01_download_data.py
│   ├── 02_embed.py
│   └── 03_check_baselines.py
├── tests/test_pipeline.py  runs on fake data, no downloads
├── data/      (created)    raw datasets, not committed
├── cache/     (created)    embeddings, not committed
└── results/                csv files for the report (committed)
```
