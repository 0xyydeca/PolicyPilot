"""Load `.env` and expose typed settings. Shell exports (e.g. `OPENAI_API_KEY`) take precedence over `.env`."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent

# Explicit path so imports work regardless of cwd (Streamlit, Docker, eval).
load_dotenv(PACKAGE_ROOT / ".env")

DATA_DIR = Path(os.getenv("POLICY_DATA_DIR", str(PACKAGE_ROOT / "data"))).resolve()
FAISS_INDEX_DIR = Path(
    os.getenv("FAISS_INDEX_DIR", str(PACKAGE_ROOT / "storage" / "faiss_index"))
).resolve()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5.4-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def require_api_key() -> None:
    if not OPENAI_API_KEY.strip():
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it in the shell or add it to .env "
            "(see .env.example)."
        )


# LangSmith / LangChain tracing: optional; set LANGSMITH_TRACING=true when debugging.
# LangChain also respects LANGCHAIN_TRACING_V2 + LANGCHAIN_API_KEY if you prefer those names.
