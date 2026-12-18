import streamlit as st
from groq import APIError

from rag_assistant.answering import answer_question
from rag_assistant.config import GROQ_MODEL
from rag_assistant.retrieval import build_hybrid_retriever

st.set_page_config(
    page_title="Invest Telangana Summit 2026 — RAG Assistant",
    page_icon="📊",
    layout="centered",
)

st.title("Invest Telangana Global Summit 2026")
st.caption("Ask questions about the supplied three-page summit report.")
st.info(
    "This assistant searches only the provided PDF. Its reported figures describe "
    "commitments, MoUs, and proposals where stated; they are not proof that every "
    "pledge became a completed investment."
)


@st.cache_resource
def get_retriever():
    return build_hybrid_retriever()


try:
    with st.spinner(
        "Loading report search and embedding model; first use may download the model..."
    ):
        retriever = get_retriever()
except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
    st.error(f"Could not initialize report retrieval: {error}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved report excerpts"):
                for index, source in enumerate(message["sources"], start=1):
                    page = source.metadata.get("page")
                    page_text = f"Page {page + 1}" if isinstance(page, int) else "Page unknown"
                    st.markdown(f"**Excerpt {index} · {page_text}**")
                    st.write(source.page_content)

question = st.chat_input("Ask about the report")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the report and preparing an answer..."):
            try:
                source_documents = retriever.invoke(question)
                answer = answer_question(question, source_documents)
            except APIError as error:
                if getattr(error, "status_code", None) == 404:
                    st.error(
                        f"Groq could not access model '{GROQ_MODEL}'. Set "
                        "`GROQ_MODEL` in `.env` to a model available to your API key."
                    )
                else:
                    st.error(f"Groq request failed: {error}")
                st.stop()
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
                st.stop()
        st.markdown(answer)
        if source_documents:
            with st.expander("Retrieved report excerpts"):
                for index, source in enumerate(source_documents, start=1):
                    page = source.metadata.get("page")
                    page_text = f"Page {page + 1}" if isinstance(page, int) else "Page unknown"
                    st.markdown(f"**Excerpt {index} · {page_text}**")
                    st.write(source.page_content)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": source_documents}
    )
