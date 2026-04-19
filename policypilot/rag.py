"""RAG utilities: plain retrieve-then-generate, plus LangChain `create_agent` for tools.

Plain RAG is the simple baseline for demos and debugging; the agent adds tools (retrieval + calculator).
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import (
    FAISS_INDEX_DIR,
    OPENAI_API_KEY,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
    require_api_key,
)


def get_embeddings() -> OpenAIEmbeddings:
    require_api_key()
    return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL, api_key=OPENAI_API_KEY)


def load_vectorstore() -> FAISS:
    """Load persisted FAISS under `storage/faiss_index/`; build if missing."""
    require_api_key()
    emb = get_embeddings()
    marker = FAISS_INDEX_DIR / "index.faiss"
    if not marker.is_file():
        from ingest import ingest_documents

        ingest_documents()
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        emb,
        allow_dangerous_deserialization=True,  # trusted local demo index only
    )


def get_retriever():
    """Top-k retriever over the local FAISS index (documents → embeddings → vector store → retriever)."""
    vectorstore = load_vectorstore()
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def answer_with_rag(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Two-step RAG: retrieve chunks, then one ChatOpenAI call. No tools — easy to explain and debug."""
    require_api_key()
    retriever = get_retriever()
    docs = retriever.invoke(question)

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in docs
    )

    history_block = ""
    if history:
        lines: list[str] = []
        for m in history:
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
        if lines:
            history_block = "Prior conversation:\n" + "\n".join(lines) + "\n\n"

    llm = ChatOpenAI(
        model=OPENAI_CHAT_MODEL,
        temperature=0,
        api_key=OPENAI_API_KEY,
    )
    human = f"{history_block}Question: {question}\n\nContext:\n{context}"
    msg = llm.invoke(
        [
            (
                "system",
                "Answer only from the provided context. If the context is insufficient, say so.",
            ),
            ("human", human),
        ]
    )
    content = msg.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts).strip()
    return str(content)


def coerce_dict_messages_to_messages(items: list[dict[str, Any]]) -> list:
    """Map simple OpenAI-style dicts to LangChain messages (user / assistant turns only)."""
    out: list = []
    for m in items:
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
    return out


def run_agent(agent, messages: list[dict[str, Any]]) -> str:
    """Invoke a compiled `create_agent` graph from simple chat dicts (client-side history)."""
    lc_messages = coerce_dict_messages_to_messages(messages)
    result = agent.invoke({"messages": lc_messages})
    return last_assistant_text(result["messages"]) or ""


SYSTEM_PROMPT = """You are PolicyPilot, a concise internal policy assistant. Answers must be grounded in the local corpus retrieved via `search_internal_docs`. The corpus includes files such as travel_policy.md, security_incident.md, and pto_policy.md.

Call `search_internal_docs` before stating policy facts, unless the user message is only arithmetic on numbers already provided and you need `calculator` alone.

For reimbursement math, per-diem totals, or differences (e.g., spend minus allowed amount), use `calculator` with one expression per call (examples: "59 * 2", "143 - 118").

Cite the relevant source filename when you rely on retrieved text. Keep replies short: a few sentences unless the user asks for more detail."""


def build_agent(vectorstore: FAISS):
    from tools import make_policy_tools

    require_api_key()
    tools = make_policy_tools(vectorstore)
    llm = ChatOpenAI(
        model=OPENAI_CHAT_MODEL,
        temperature=0,
        api_key=OPENAI_API_KEY,
    )
    return create_agent(llm, tools=tools, system_prompt=SYSTEM_PROMPT)


def last_assistant_text(messages: list) -> str:
    """Return the latest non-empty assistant string content."""
    for msg in reversed(messages):
        if not isinstance(msg, AIMessage):
            continue
        content = msg.content
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            text = "".join(parts).strip()
            if text:
                return text
    return ""
