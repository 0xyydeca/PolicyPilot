"""Build the local FAISS index: documents → splitters → embeddings → vector store → disk.

Follows LangChain’s retrieval pipeline (see LangChain retrieval + FAISS docs): explicit loading
for easy debugging in Cursor.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config  # noqa: F401
from config import DATA_DIR, FAISS_INDEX_DIR, require_api_key


def load_local_documents(data_dir: Path) -> list[Document]:
    """Load `.md`, `.txt`, and `.pdf` under ``data_dir`` (recursive)."""
    docs: list[Document] = []

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "path": str(path.resolve())},
                )
            )
        elif suffix == ".pdf":
            for page in PyPDFLoader(str(path)).load():
                page.metadata["source"] = path.name
                page.metadata["path"] = str(path.resolve())
                docs.append(page)

    if not docs:
        raise RuntimeError(
            f"No .md, .txt, or .pdf files found under {data_dir}. "
            "Add corpus files or set POLICY_DATA_DIR."
        )
    return docs


def build_index() -> None:
    """Chunk, embed with OpenAI, persist FAISS under ``storage/faiss_index/``."""
    from rag import get_embeddings

    require_api_key()
    raw_docs = load_local_documents(DATA_DIR)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_DIR))


def ingest_documents() -> None:
    """Backward-compatible name used by ``rag.load_vectorstore``."""
    build_index()


if __name__ == "__main__":
    build_index()
    print("FAISS index written to storage/faiss_index")
    print(f"(resolved: {FAISS_INDEX_DIR})")
