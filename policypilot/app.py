"""PolicyPilot — Streamlit: plain RAG path or tool-using agent (create_agent)."""

from __future__ import annotations

import streamlit as st
from langchain_core.messages import HumanMessage

from config import DATA_DIR
from rag import (
    answer_with_rag,
    build_agent,
    last_assistant_text,
    load_vectorstore,
    require_api_key,
)


st.set_page_config(page_title="PolicyPilot", page_icon="📚", layout="centered")

st.title("PolicyPilot")
st.caption("Local RAG + optional tool-using agent — FAISS, OpenAI, LangChain.")

with st.sidebar:
    mode = st.radio(
        "Answer mode",
        ["Agent (tools)", "Plain RAG"],
        index=0,
        help="Plain RAG: retrieve → one LLM call (no tools). Agent: create_agent with search_internal_docs + calculator.",
    )
    st.markdown("**Demo**")
    st.markdown(
        "1. Ask: **What is the domestic meal cap?**\n\n"
        "2. Follow up: **I spent $143 over two days, how much is reimbursable?**"
    )
    st.divider()
    st.caption(f"Corpus: `{DATA_DIR}`")


@st.cache_resource(show_spinner=False)
def cached_vectorstore():
    return load_vectorstore()


@st.cache_resource(show_spinner=False)
def cached_agent():
    return build_agent(cached_vectorstore())


if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

try:
    require_api_key()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

_prev_mode = st.session_state.get("answer_mode")
if _prev_mode is not None and _prev_mode != mode:
    st.session_state.messages = []
    st.session_state.agent_messages = []
st.session_state.answer_mode = mode

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about travel, PTO, security, or reimbursement…"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if mode == "Plain RAG":
                    prior = st.session_state.messages[:-1]
                    reply = answer_with_rag(prompt, history=prior)
                else:
                    st.session_state.agent_messages.append(HumanMessage(content=prompt))
                    result = cached_agent().invoke(
                        {"messages": st.session_state.agent_messages}
                    )
                    st.session_state.agent_messages = list(result["messages"])
                    reply = (
                        last_assistant_text(st.session_state.agent_messages)
                        or "(No text reply.)"
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Request failed: {exc}")
                st.session_state.messages.pop()
                if mode == "Agent (tools)":
                    st.session_state.agent_messages.pop()
                st.stop()

        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
