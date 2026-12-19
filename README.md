# AI Research Paper Assistant

Upload a research paper (PDF) and get:

- **An instant section-by-section summary** built with RAG over each section of the paper.
- **Question answering** over the paper (hybrid keyword + semantic search, with cited sources).
- **Related papers from arXiv** and **related YouTube videos**, found with keywords taken from the paper itself.
  These lookups run only when you click for them.

The system keeps LLM use small and deterministic: retrieval, chunking, keyword scoring and citations are plain code;
the LLM only writes section summaries and answers (temperature 0, fixed seed).

## How it works

```
 Streamlit UI ──HTTP──▶ FastAPI backend ──▶ PostgreSQL (papers, sections, chunks, summaries, queries, Q&A log)
                           │   │
                           │   └──▶ RAG: PyMuPDF parse → section-aware semantic chunking → Chroma (dense) + BM25
                           │            → hybrid search (weighted RRF) → LLM (Ollama, or OpenAI as fallback)
                           │
                           └──▶ MCP clients ──▶ arXiv MCP server  (port 8080)
                                            └─▶ YouTube MCP server (port 8000)
```

- **Summary:** each section is retrieved separately with fixed queries, summarised, then stitched together in paper order.
- **Q&A:** a rule-based router picks the likely sections; the search widens to the whole paper when the match is weak.
  Quoted phrases and short lookups (numbers, acronyms) lean on keyword search. Citations `[n]` are attached in code,
  so they don't depend on the model following a format.
- **Related content:** candidate phrases are extracted from the paper, grouped into keyword sets (clustering plus one
  optional LLM call), scored by a Mamdani fuzzy inference system (salience, specificity, coherence, novelty), and the
  best 3–5 sets are each searched. Results are de-duplicated and ranked by how many queries found them.
- **Four routers**, one per task: `summary`, `query`, `arxiv`, `youtube`.

## Requirements

- Python 3.10+ (developed on 3.13) and Linux/macOS (Windows should work but is untested)
- [Ollama](https://ollama.com) with a small model (default `qwen2.5:1.5b`, about 1 GB), **or** an OpenAI-compatible API key
- A YouTube Data API v3 key, for the YouTube lookup ([how to get one](https://console.cloud.google.com/apis/library/youtube.googleapis.com))
- PostgreSQL, either your own server, Docker, or the embedded dev database included here (no install needed)
- About 3 GB of disk space (the CPU-only PyTorch build and the embedding model are the big parts)

## Setup (once)

```bash
# 1. Virtual environment
python3 -m venv .venv

# 2. CPU-only PyTorch first, then everything else
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# 3. Local model
ollama pull qwen2.5:1.5b

# 4. Configuration
cp .env.example .env
```

Edit `.env` and set at least `YT_API_KEY`. Everything else has a working default (see [Configuration](#configuration)).
Leave `DATABASE_URL` commented out unless you use your own Postgres.

The first time you upload a paper, the embedding model (`BAAI/bge-small-en-v1.5`, about 130 MB) is downloaded once.

## Run the app

Run everything from the project root, using the virtualenv's Python. You need **five terminals**.

**Terminal 1: database.** The embedded dev Postgres needs no Docker or root access:

```bash
.venv/bin/python scripts/dev_db.py
```

Leave it running. The app and Alembic find it automatically. (Prefer Docker? Run `docker compose up -d` instead;
its credentials match the default `localhost:5432` URL. If both are running, set `DATABASE_URL` explicitly.)

**Then, once**, create the tables:

```bash
.venv/bin/alembic upgrade head
```

**Terminal 2: arXiv search server (port 8080)**

```bash
.venv/bin/python mcp_servers/search_arxiv.py
```

**Terminal 3: YouTube search server (port 8000)**

```bash
.venv/bin/python mcp_servers/search_yt.py
```

**Terminal 4: backend (port 8001)**

```bash
.venv/bin/uvicorn backend.main:app --port 8001
```

**Terminal 5: web UI**

```bash
.venv/bin/streamlit run frontend/app.py
```

Open <http://localhost:8501>, upload a PDF in the sidebar, and read the summary or ask questions in the tabs.
The **Related papers** and **Related videos** buttons open separate pages that run the search when you arrive.

Quick checks: `curl localhost:8001/health` returns `{"status":"ok"}`, and <http://localhost:8001/docs> shows the API.

Ollama normally runs as a background service after install. If summaries fail, start it with `ollama serve`.

## Using OpenAI instead of Ollama

Set your own key in `.env` (never commit it; `.env` is git-ignored):

```
OPENAI_API_KEY=sk-...
LLM_BACKEND=openai        # or leave as "auto"
OPENAI_MODEL=gpt-4o-mini
```

`auto` (the default) uses Ollama when it is running with the model and falls back to OpenAI when `OPENAI_API_KEY` is set.
`OPENAI_BASE_URL` points the client at any OpenAI-compatible server. The client sends `max_completion_tokens` and retries
with `max_tokens` (or without `temperature`/`seed`) if a model or server rejects a parameter.

## Configuration

All settings are environment variables, read from `.env`. See `.env.example` for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `YT_API_KEY` | none | YouTube Data API key (required for `/youtube`) |
| `LLM_BACKEND` | `auto` | `auto`, `ollama` or `openai` |
| `OLLAMA_MODEL` / `OLLAMA_URL` | `qwen2.5:1.5b` / `http://127.0.0.1:11434` | Local model |
| `OPENAI_API_KEY` / `OPENAI_MODEL` / `OPENAI_BASE_URL` | none / `gpt-4o-mini` / OpenAI | Fallback LLM |
| `DATABASE_URL` | embedded dev DB if running, else `localhost:5432` | PostgreSQL (`postgresql+asyncpg://…`) |
| `BACKEND_URL` | `http://127.0.0.1:8001` | Where Streamlit finds the backend |
| `ARXIV_MCP_URL` / `YT_MCP_URL` | `http://127.0.0.1:8080/mcp` / `http://127.0.0.1:8000/mcp` | MCP servers |
| `LLM_CONCURRENCY` | `2` | Simultaneous LLM calls to Ollama |

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/summary/upload` | Upload a PDF: parse, index and store it, then generate the summary in the background |
| `GET` | `/summary/{paper_id}` | Summary status (`pending`/`ready`/`failed`) and text |
| `POST` | `/query/{paper_id}` | Ask a question: answer, cited sources, sections searched |
| `GET` | `/query/{paper_id}/history` | Past questions and answers |
| `GET` | `/arxiv/{paper_id}` | Related arXiv papers (add `?refresh=true` to search again) |
| `GET` | `/youtube/{paper_id}` | Related YouTube videos |

## Tests

```bash
.venv/bin/python -m pytest tests -q          # about 3.5 minutes
```

- **Retrieval quality** (`test_retrieval_real.py`): recall@5 and MRR for dense-only, keyword-only and hybrid search on
  24 labelled questions over three real arXiv papers in `tests/data/`.
- **LLM output quality** (`test_llm_quality.py`): answer accuracy, refusal of unanswerable questions, citation validity,
  and whether numbers in summaries appear in the paper. It runs when Ollama (with the model) or an OpenAI key is
  available and is skipped otherwise. To run it with OpenAI:
  `OPENAI_API_KEY=... LLM_BACKEND=openai .venv/bin/python -m pytest tests/test_llm_quality.py -s`.
- Also covered: the parser and chunker, the fuzzy inference system, citations, both LLM clients (HTTP mocked), the
  repository and API against a real embedded Postgres, and the Streamlit pages.

The quality bars are set for the default small model; raise them with `EVAL_MIN_ACCURACY`, `EVAL_MIN_NOT_FOUND`,
`EVAL_MIN_CITATION_RATE`, `EVAL_MIN_NUMBER_SUPPORT` and `EVAL_MIN_KEY_TERMS` when you try a stronger model.

## Project layout

```
backend/            FastAPI app
  routes/           summary, query, arxiv, youtube routers
  services/rag/     parser, chunker, hybrid index and retriever, summarizer, Q&A, citations, LLM clients
  services/keywords/ candidate phrases, fuzzy inference system, keyword-set selection
  mcp_clients/      thin clients that call the MCP servers
mcp_servers/        arXiv and YouTube MCP servers
database/           SQLAlchemy models, async session, repository
migrations/         Alembic (alembic.ini is not used for the URL; see Configuration)
frontend/           Streamlit app and the two lookup pages
scripts/dev_db.py   embedded PostgreSQL for development
tests/              unit, integration and quality tests (tests/data holds the evaluation PDFs)
```

## Troubleshooting

- **`alembic upgrade head` fails with "connection refused" on `localhost:5432`:** a `DATABASE_URL` line in your `.env`
  (often copied from an older `.env.example`) points at a Postgres that isn't running. Comment it out so the app uses
  the dev database, or start the server it names. Alembic prints which database it is using. `alembic.ini` is ignored.
- **Summary or answers fail with a connection error:** Ollama isn't running, or the model isn't pulled
  (`ollama list`). Run `ollama serve` and `ollama pull qwen2.5:1.5b`, or set `OPENAI_API_KEY`.
- **`/arxiv` or `/youtube` returns 502:** the matching MCP server (terminal 2 or 3) isn't running. YouTube also needs a
  valid `YT_API_KEY`.
- **Streamlit says "Backend unreachable":** start the backend, or set `BACKEND_URL` if you used another port.
- **Docker "permission denied":** add your user to the `docker` group, or use `scripts/dev_db.py` instead.
- **Refreshing the browser:** the loaded paper is kept in the URL (`?paper=…`), so a refresh restores it. Chat history
  is not restored.

## Known limitations

- Quality depends on the model: the default 1.5B model is accurate on the test set but occasionally answers a question
  the paper doesn't cover. Use a larger Ollama model or the OpenAI fallback for better results.
- Section detection is heuristic (font style, numbering, heading names). Unusual layouts fall back to fixed-size chunks.
- Scanned PDFs (no text layer) are not supported; there is no OCR.
- The evaluation set is small (24 questions, 3 papers) and was used while tuning, so its scores are best read as
  regression floors, not a general accuracy claim.
- Only the PDF text is indexed; figures and tables that are images are ignored.
