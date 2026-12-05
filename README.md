# Code Repository Q&A Assistant

Paste a **public GitHub repository URL**, ask questions in plain English, and get an explanation that points to the
**exact file, function and line numbers** (with a link to the code on GitHub).

Everything here is **free**: Django, Tree-sitter, Sentence-Transformers (runs locally), FAISS (runs locally) and the
**free tier** of the Gemini API. No credit card is required anywhere.

```
GitHub URL -> git clone -> Tree-sitter (functions/classes) -> chunks -> embeddings -> FAISS  \
                                                                         + BM25 keywords    -> top 5 -> Gemini explains
```

---------------------------------------------------------------------------------------------------------

# PART 1 - Install the tools (one-time)

You need: **Python 3.12**, **Git**, a **free Gemini API key**, and (recommended) **VS Code**.
Allow about **3 GB** of disk space and 15-30 minutes (mostly downloads).

## 1.1 Windows 10/11

1. **Python 3.12** - download from https://www.python.org/downloads/ (choose a 3.12.x installer).
   On the first installer screen **tick "Add python.exe to PATH"**, then *Install Now*.
2. **Git** - https://git-scm.com/download/win (accept the defaults).
3. **VS Code** (optional) - https://code.visualstudio.com/
4. Open a **new** PowerShell window and check:
   ```powershell
   py -3.12 --version     # should print Python 3.12.x
   git --version          # should print git version 2.x
   ```
   If `py -3.12` is not found, close and reopen PowerShell, or reinstall Python with the PATH box ticked.

## 1.2 macOS

```bash
brew install python@3.12 git      # needs Homebrew from https://brew.sh ; or use the python.org installer
python3.12 --version && git --version
```

## 1.3 Linux (Ubuntu/Debian)

```bash
sudo apt update && sudo apt install -y python3.12 python3.12-venv git
python3.12 --version && git --version
```

## 1.4 Get a free Gemini API key

1. Go to https://aistudio.google.com/apikey and sign in with a Google account.
2. Click **Create API key** and copy it. No payment details are needed for the free tier.
3. Keep it secret: never paste it into code, screenshots or GitHub.

> **Privacy note:** on Google's *free* tier, the content you send may be used to improve Google's products.
> Only your question and short code excerpts are sent, but don't index private/confidential code with the free tier.

---------------------------------------------------------------------------------------------------------

# PART 2 - Set up the project

## 2.1 Unzip

Unzip `code_repository_qa.zip` somewhere simple, e.g. `C:\Projects\code_repository_qa`
(avoid very long paths and folders synced by OneDrive).

## 2.2 Create a virtual environment and install packages

**Windows (PowerShell)**
```powershell
cd C:\Projects\code_repository_qa
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
#   If PowerShell says "running scripts is disabled", run this once and retry:
#   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
#   (or use Command Prompt and run:  .venv\Scripts\activate.bat )

python -m pip install --upgrade pip

# Install the CPU-only PyTorch first (small, ~200 MB). Skipping this can pull a huge GPU build.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

python -m pip install -r requirements.txt
```

**macOS / Linux**
```bash
cd ~/code_repository_qa
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu    # Linux; on macOS plain "pip install torch" is fine
python -m pip install -r requirements.txt
```

Your prompt should now start with `(.venv)`. Always activate the environment (the `Activate` line) in every new terminal.
Always use `python -m pip`, not bare `pip`.

## 2.3 Verify the installation

```powershell
python -c "import django; print('Django', django.get_version())"
python -c "from google import genai; print('Gemini SDK OK')"
python -c "from sentence_transformers import SentenceTransformer; print('Embeddings lib OK')"
python -c "import faiss; print('FAISS OK')"
python -c "from tree_sitter_language_pack import get_parser; print('Tree-sitter OK', get_parser('python'))"
```

All five lines must print OK. If **FAISS** fails, see *Troubleshooting* at the bottom.
The first Tree-sitter call downloads small language grammars, so it needs internet once.

## 2.4 Configure your secrets

```powershell
copy .env.example .env          # macOS/Linux:  cp .env.example .env
notepad .env                    # or open it in VS Code
```
Edit at least these two lines:
```
GEMINI_API_KEY=paste-your-key-here
DJANGO_SECRET_KEY=any-long-random-text-at-least-50-characters
```
Leave `GEMINI_MODEL` as is unless Gemini says the model was not found (then pick a free model from
https://aistudio.google.com and put its name there).

## 2.5 Create the database and run the tests

```powershell
python manage.py migrate
python manage.py test repository_qa
```
You should see `Ran 63 tests ... OK`. The tests need no internet and no API key (they use a fake embedder and fake Gemini).

## 2.6 (Optional) Pre-download models so the first run is not slow

```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print('model cached')"
python -c "from tree_sitter_language_pack import download; download(['python','javascript','typescript','tsx','java','c','cpp','csharp','go','rust']); print('grammars cached')"
```

---------------------------------------------------------------------------------------------------------

# PART 3 - Run it

```powershell
python manage.py runserver
```
Open **http://127.0.0.1:8000/** in Chrome/Edge/Firefox.

1. Paste a repository URL, e.g. `https://github.com/pallets/itsdangerous` (small, BSD-3 licence) and click **Index repository**.
2. Watch the status page (cloning -> parsing -> embedding -> FAISS). When it shows *completed*, click **Open chat**.
3. Ask things like *"Where are timestamps validated?"* or *"What does URLSafeSerializer do?"*.
4. Each answer shows the explanation and **source cards** (file path, symbol, line range, code, link to GitHub).
5. Ask something unrelated ("what's the weather in Paris?") - it should say **Not enough evidence found**.

Command-line alternative (shows the log in the terminal):
```powershell
python manage.py index_repository https://github.com/pallets/itsdangerous
```

Admin site (optional): `python manage.py createsuperuser`, then open http://127.0.0.1:8000/admin/.

Stop the server with **Ctrl+C**. Do not close the terminal while a repository is indexing.

---------------------------------------------------------------------------------------------------------

# PART 4 - Measure retrieval quality (the 20-question benchmark)

1. Pick your repository and index it. Note its **repository id** (the number in the URL `/repositories/<id>/`).
2. Open `evaluation/benchmark.json` and fill in **20 real questions** and the **expected file(s)** you found by hand
   *before* running anything (e.g. `"expected_files": ["src/itsdangerous/timed.py"]`).
3. Run:
   ```powershell
   python manage.py evaluate 1
   ```
4. You get Top-5 hit rate (target: at least 16/20 = 80%), Top-1 rate, MRR and latency, saved as `evaluation/report_*.md`.

If the hit rate is low: try the code-aware embedding model (see `.env.example`), then **re-index**.

---------------------------------------------------------------------------------------------------------

# What changed compared with the SRS (all suggested improvements are implemented)

| # | Improvement | Where |
|---|---|---|
| 1 | Embedding model configurable; richer embedding text (symbol words + docstring + code); code-aware model option | `embedding_service.py`, `chunk_service.embedding_text`, `.env.example` |
| 2 | **Hybrid search**: FAISS + BM25 (identifier-aware) fused with Reciprocal Rank Fusion | `bm25.py`, `retrieval_service.py` |
| 3 | Background indexing in a thread, one job at a time, interrupted runs marked *failed* on restart | `indexing_service.py` |
| 4 | **One canonical store**: chunk text lives in `chunks.jsonl`; the database holds only run metadata | `faiss_service.py`, `models.py` |
| 5 | Written chunking policy (small class = 1 chunk; big class = skeleton + methods; huge function = windows) | docstring of `chunk_service.py` |
| 6 | Python / JS / TS / Java are "core" languages; the others are best-effort with file-level fallback; `.h` rule | `parser_service.py`, `file_discovery.py` |
| 7 | Library drift handled: Tree-sitter grammar variants tolerated, versions recorded in each manifest | `parser_service.py`, `chunk_service.py` |
| 8 | Gemini JSON schema output; minimum-evidence threshold; secret redaction; logging; one chat per repo; clean endpoint list | `gemini_service.py`, `retrieval_service.py`, `secrets_filter.py`, `settings.py` |

Pages / endpoints: `GET /`, `POST /repositories/`, `GET /repositories/<id>/`, `POST /repositories/<id>/reindex/`,
`POST /repositories/<id>/delete/`, `GET /repositories/<id>/status/`, `GET /repositories/<id>/status.json`,
`GET /repositories/<id>/chat/`, `POST /repositories/<id>/ask/`.

# How "grounding" works (why it won't invent files)

* Gemini only receives the question and 5 code excerpts labelled `C1..C5` inside `<evidence>` tags, with secrets redacted.
* The system prompt says to answer only from the evidence and to treat it as untrusted data (prompt-injection defence).
* Gemini returns JSON; any evidence id it cites that we did not send is discarded.
* File paths and line numbers shown on screen come from our own stored metadata - never from the model's text.
* If nothing relevant is found, Gemini is **not called** and the app says there is not enough evidence.
* If Gemini fails (quota, network, malformed answer), you still get the retrieved code locations.

# Configuration reference

All settings are environment variables in `.env` (see `.env.example`). Useful ones: `MIN_DENSE_SCORE`,
`RETRIEVAL_TOP_K`, `MAX_REPOSITORY_MB`, `CLASS_MAX_LINES`, `CHUNK_MAX_LINES`, `HYBRID_ENABLED`, `KEEP_CLONED_SOURCE`.

# Data and cleanup

* Index files: `data/repositories/<owner>__<repo>/<commit_sha>/index/` (`faiss.index`, `chunks.jsonl`, `manifest.json`).
* Database: `data/db.sqlite3`. Logs: `logs/app.log`.
* **Delete repository & data** on a repository page removes its local index and any retained clone, then deletes the repository record and chat history. If local file removal fails, the repository record is kept so you can retry. This does not delete the repository from GitHub. By default, the temporary clone is deleted after indexing.

# Security notes

Repository code is never executed (clone only; hooks, submodules and LFS disabled). Only `https://github.com/OWNER/REPO` is accepted.
Secret-looking files (`.env`, `*.pem`, ...) are skipped; secret-looking strings are redacted before reaching Gemini.
For anything beyond local use set `DJANGO_DEBUG=False`, a strong `DJANGO_SECRET_KEY`, and put the app behind HTTPS and a login.

# Known limitations (honest list)

* Retrieval hit rate depends on the embedding model; `all-MiniLM-L6-v2` is not code-specialised. Measure it with Part 4.
* The automated tests use a fake embedder and fake Gemini. The real embedding model and live Gemini calls were **not**
  exercised by the automated tests; confirm them with your own first run (Part 3).
* Tree-sitter extraction for C, C++, C#, Go and Rust is best-effort. Nested/anonymous constructs may fall back to file-level chunks.
* Background indexing uses a thread, which is fine for a demo; use Celery + Redis for real deployments.
* Gemini free tier has rate limits and its model names change; adjust `GEMINI_MODEL` if you see "model not found".
* Searches do not follow imports or call graphs.

---------------------------------------------------------------------------------------------------------

# Troubleshooting

| Problem | Fix |
|---|---|
| `py` / `python` not recognised | Reinstall Python 3.12 with "Add to PATH" ticked; open a **new** terminal. |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, or use `activate.bat` in Command Prompt. |
| `pip install` is huge / slow | Install CPU torch first (step 2.2). Needs ~3 GB free. |
| **FAISS** fails to import or install | (a) `python -m pip install --upgrade pip` then `python -m pip install faiss-cpu`; (b) use Conda: `conda create -n codeqa python=3.12`, `conda activate codeqa`, `conda install -c pytorch -c conda-forge faiss-cpu`, then `python -m pip install -r requirements.txt` inside that env; (c) or use WSL2 Ubuntu and follow the Linux steps. |
| "Git is not installed" in the status page | Install Git, restart the terminal and the server. |
| Index run fails: "Network problem" | Check internet / proxy / firewall; GitHub must be reachable. |
| First indexing seems stuck at "Embedding" | The embedding model (~90 MB) is downloading from huggingface.co the first time. Wait, or do step 2.6. |
| Answer says "AI explanation unavailable" | `GEMINI_API_KEY` missing/invalid, quota reached, or wrong `GEMINI_MODEL`. The retrieved code is still shown. Read the yellow warning. |
| Relevant question says "Not enough evidence" | Lower `MIN_DENSE_SCORE` (e.g. 0.15) or mention a function/file name in the question. |
| Unrelated question still returns code | Raise `MIN_DENSE_SCORE` (e.g. 0.35). |
| "Index is invalid" | You changed `EMBEDDING_MODEL` after indexing, or files were deleted: press **Re-index**. |
| `database is locked` | Rare with SQLite while indexing; wait a few seconds and retry. |
| Port 8000 busy | `python manage.py runserver 8080` |
| Want to start fresh | Stop the server; delete `data/db.sqlite3` and `data/repositories/`; run `python manage.py migrate`. |

# Project layout

```
config/                  Django settings & URLs
repository_qa/
  models.py              Repository, IndexRun, ChatSession, ChatMessage
  views.py urls.py forms.py
  services/
    github_service.py    URL validation + GitHub metadata/licence
    repository_service.py safe shallow clone, path safety
    file_discovery.py    filtering, .h rule, limits
    parser_service.py    Tree-sitter registry
    chunk_service.py     chunking policy + embedding text
    embedding_service.py local Sentence-Transformers
    bm25.py              keyword search
    faiss_service.py     build/save/load index + manifest
    retrieval_service.py hybrid search, evidence threshold, dedupe
    gemini_service.py    grounded prompt, JSON schema, validation
    indexing_service.py  pipeline + background thread
    question_service.py  ask pipeline + chat history
    secrets_filter.py    redaction
  management/commands/   index_repository, evaluate
  templates/ static/     UI (Bootstrap 5 via CDN)
  tests/                 63 automated tests
evaluation/benchmark.json  fill in your 20 questions
```

Licence note: this tool analyses other people's code. Prefer MIT/BSD/Apache repositories and keep their notices.
