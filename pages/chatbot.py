"""Grounded AI marketing assistant."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.llm import answer_question, is_configured
from utils.ui import empty_state, page_header


SUGGESTIONS = [
    "Which category needs more advertising?",
    "Which age group spends the most?",
    "Which customers should receive loyalty rewards?",
    "Suggest strategies to increase revenue without over-discounting.",
]


def render(data: pd.DataFrame, full_data: pd.DataFrame) -> None:
    page_header("AI Marketing Assistant", "Answers are constrained to computed evidence from the active filtered dataset")
    if empty_state(data):
        return
    if is_configured():
        st.success("Groq is connected. Responses use the configured Llama model.")
    else:
        st.info("Offline analysis mode. Add `GROQ_API_KEY` to `.env` for question-specific LLM narratives.")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [{"role": "assistant", "content": "Ask me about revenue, customers, segments, or campaign opportunities. I’ll only use the active data."}]
    with st.expander("Example questions"):
        st.write(" · ".join(SUGGESTIONS))
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a marketing question about this dataset")
    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Computing evidence and preparing an answer…"):
                result = answer_question(data, question)
            st.markdown(result.text)
            st.caption("Groq + grounded aggregates" if result.used_llm else "Deterministic offline analysis")
        st.session_state.chat_messages.append({"role": "assistant", "content": result.text})
    if len(st.session_state.chat_messages) > 1 and st.button("Clear conversation"):
        st.session_state.chat_messages = st.session_state.chat_messages[:1]
        st.rerun()

