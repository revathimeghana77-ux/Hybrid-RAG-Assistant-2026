import json
import os
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_assistant.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_PATH,
    PDF_PATH,
)


def load_and_split_pdf(pdf_path: Path = PDF_PATH):
    """Load PDF pages and split them into fixed-size overlapping chunks."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path.name}")

    pages = PyPDFLoader(str(pdf_path)).load()
    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError(
            f"No extractable text found in {pdf_path.name}. "
            "The PDF may be image-only or empty."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"No text chunks could be created from {pdf_path.name}.")
    return chunks


def _write_chunks(chunks, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            delete=False,
            suffix=".tmp",
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for chunk in chunks:
                temporary_file.write(
                    json.dumps(
                        {
                            "page_content": chunk.page_content,
                            "metadata": chunk.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def ingest_pdf(pdf_path: Path = PDF_PATH) -> int:
    """Extract and save chunks used by the local hybrid retrieval pipeline."""
    chunks = load_and_split_pdf(pdf_path)
    _write_chunks(chunks, CHUNKS_PATH)
    return len(chunks)


if __name__ == "__main__":
    count = ingest_pdf()
    print(f"Indexed {count} chunks from {PDF_PATH.name}.")
