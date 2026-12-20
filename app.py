
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

from mock_llm import FALLBACK, REFUSAL, hash_embed
from guards import guard
from rag import build_chunks, answer_question


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


@st.cache_resource
def load_care_resources():
    """Load the selected RAG configuration and build the chunk store once."""
    articles = pd.read_csv(DATA / "kb_articles.csv")
    articles = articles.loc[
        :, ~articles.columns.astype(str).str.startswith("Unnamed:")
    ]

    with open(OUTPUTS / "rag_choice.json", "r", encoding="utf-8") as file:
        choice = json.load(file)

    chunks = build_chunks(articles, choice["strategy"])
    embeddings = np.vstack(
        [hash_embed(chunk["text"]) for chunk in chunks]
    )

    return chunks, embeddings, choice


def main():
    st.title("Airtel Care and Retention Desk")

    if "history" not in st.session_state:
        st.session_state.history = []

    chunks, embeddings, choice = load_care_resources()

    question = st.text_input(
        "Ask the care desk",
        key="question"
    )

    if st.button("Ask", key="ask"):
        decision = guard(question)

        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:
            answer, _, _ = answer_question(
                question=question,
                chunks=chunks,
                embeddings=embeddings,
                k=int(choice["k"]),
                threshold=float(choice["threshold"])
            )

            outcome = answer

            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
            else:
                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    st.sidebar.title("Conversation History")

    for index, item in enumerate(st.session_state.history, start=1):
        st.sidebar.markdown(
            f"**{index}. Question:** {item['question']}"
        )
        st.sidebar.markdown(
            f"**Outcome:** {item['outcome']}"
        )
        st.sidebar.divider()


if __name__ == "__main__":
    main()
