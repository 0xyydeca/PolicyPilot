# PolicyPilot

Small **local-first** RAG + tool-agent demo. All application code lives in **[`policypilot/`](policypilot/README.md)**.

## Quickstart

```bash
cd policypilot

python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example policypilot/.env
# Or: cd policypilot && cp .env.example .env
# Set OPENAI_API_KEY (see policypilot/.env.example for every option)

python ingest.py
streamlit run app.py
```

Open **http://localhost:8501**. Use **Docker** from `policypilot/` — see [`policypilot/README.md`](policypilot/README.md).
