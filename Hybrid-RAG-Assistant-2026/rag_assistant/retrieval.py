import json

from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from rag_assistant.config import (
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    TOP_K,
)


def build_hybrid_retriever() -> EnsembleRetriever:
    """Combine semantic vector search and lexical BM25 with rank fusion."""
    if not CHUNKS_PATH.is_file():
        raise FileNotFoundError(
            "The search index is missing. Build it first with "
            "`python -m rag_assistant.ingestion`."
        )
    documents = []
    with CHUNKS_PATH.open(encoding="utf-8") as chunks_file:
        for line_number, line in enumerate(chunks_file, start=1):
            try:
                record = json.loads(line)
                documents.append(
                    Document(
                        page_content=record["page_content"],
                        metadata=record["metadata"],
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(
                    f"Invalid chunk data at {CHUNKS_PATH.name}:{line_number}"
                ) from error
    if not documents:
        raise ValueError(f"No indexed chunks found in {CHUNKS_PATH}.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = InMemoryVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
    )
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    bm25_retriever = BM25Retriever.from_documents(documents, k=TOP_K)
    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.6, 0.4],
    )
