# PolicyPilot

A small **local-first** demo that showcases:

- **RAG** over a tiny policy corpus (FAISS + OpenAI embeddings)
- A **tool-using agent** (`LangChain` `create_agent` / LangGraph: `search_internal_docs`, `calculator`)
- **Follow-ups** in a Streamlit chat UI (sidebar: **Plain RAG** or **Agent (tools)**)
- **Local indexing** via `ingest.py` → `storage/faiss_index/`
- **Docker** deployment with secrets at runtime (no API keys in the image)

Development is optional in **Cursor** (rules, plan mode, indexing); the app runs with plain Python or Docker.

## Stack

| Layer | Choice |
|--------|--------|
| Dev (optional) | Cursor |
| Runtime | Python **3.11** |
| Agent & retrieval | **LangChain** + **LangGraph** (`create_agent`) |
| Chat model | OpenAI **`gpt-5.4-mini`** (default; override in `.env`) |
| Embeddings | OpenAI **`text-embedding-3-small`** |
| Vector store | **FAISS** (`faiss-cpu`), on disk under `storage/faiss_index/` |
| UI | **Streamlit** |
| Packaging | **Docker** (`python:3.11-slim`) |

Pinned versions: `requirements.txt` (includes `openai` per pins).

## Quickstart

Run everything from the **`policypilot/`** directory (this folder).

```bash
cd policypilot

python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Set OPENAI_API_KEY in .env (see .env.example for all optional vars). From repo root: cp .env.example policypilot/.env

python ingest.py
streamlit run app.py
```

Open **http://localhost:8501**

The first app load can build the index if it is missing; **`python ingest.py`** is recommended so retrieval is deterministic before demos.

**`config.py`** loads **`.env`** from this directory (`load_dotenv`), so paths work even if the process cwd differs.

## Example prompts

- What is the domestic meal cap?
- How fast must Severity 1 incidents be paged?
- I spent $143 over two days; how much is reimbursable? *(use **Agent (tools)** for calculator-style follow-ups)*

## Docker

From **`policypilot/`**:

```bash
docker build -t policypilot .
docker run --rm -p 8501:8501 --env-file .env policypilot
```

Do **not** bake API keys into the image. Pass **`OPENAI_API_KEY`** via **`--env-file`** or **`-e`**. The container runs Streamlit on **`0.0.0.0:8501`**.

## Project structure

```text
policypilot/
├── app.py              # Streamlit UI
├── config.py           # load_dotenv + env paths
├── ingest.py           # corpus → chunks → embeddings → FAISS on disk
├── rag.py              # retriever, plain RAG answer, create_agent wiring
├── tools.py            # search_internal_docs, calculator
├── eval.py             # retrieval precision/latency + calculator checks
├── data/               # travel_policy.md, security_incident.md, pto_policy.md (+ optional .pdf)
├── storage/
│   └── faiss_index/    # generated (gitignored)
├── .cursor/
│   └── rules/
│       └── policypilot.mdc
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

Repo root may also contain **`.cursorignore`** / **`.cursorindexingignore`** so sample `data/*.md` stays indexed; secrets and venv are excluded.

## Evaluation

```bash
python eval.py                      # calculator + retrieval metrics (needs API + index)
python eval.py --calculator-only    # offline calculator only
python eval.py --e2e-latency        # also measure one plain-RAG end-to-end latency
python eval.py --strict-targets     # fail if metrics miss documented targets
```

Track at least:

- **Precision@3** for retrieval (expected source in top-3 chunks; 12 handwritten cases in `eval.py`)
- **P50 retrieval latency** (local, after index exists; target **under 300 ms** in `eval.py`)
- **End-to-end** plain-RAG latency (optional `--e2e-latency`; typical broadband target **under 4 s**)

Optional **LangSmith** tracing: see **`.env.example`**.

## Operations (short)

- Keep **secrets out of git**; use **environment variables** (see OpenAI quickstart).
- **Cursor:** Privacy Mode for sensitive work; use **`.cursorignore`** / **`.cursorindexingignore`** for secrets, artifacts, and bulky paths — not the sample corpus under `data/`.
- Future **MCP** or web tools: use **trusted** servers only.

## Primary sources

| Topic | Where to read |
|--------|----------------|
| Cursor | Product, CLI, rules, MCP, plan mode, indexing, @ context, ignore files, privacy |
| LangChain | Agents, retrieval, semantic search, FAISS, `ChatOpenAI`, LangGraph |
| OpenAI | Quickstart, function calling, models, embeddings, rate limits |
| Docker | Containers, Python images, Streamlit in Docker, engine notes |
| Microsoft AutoGen | Comparison only (maintenance mode; greenfield agents often use **Agent Framework**) |
