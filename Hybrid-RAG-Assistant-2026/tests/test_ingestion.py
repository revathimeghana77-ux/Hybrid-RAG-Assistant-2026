import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document

from rag_assistant.config import CHUNK_SIZE
from rag_assistant.ingestion import load_and_split_pdf


class IngestionTests(unittest.TestCase):
    def test_chunks_have_fixed_maximum_length_and_preserve_page_metadata(self):
        with TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "report.pdf"
            pdf_path.write_bytes(b"")
            page = Document(
                page_content="Investment commitments and projects. " * 100,
                metadata={"source": str(pdf_path), "page": 2},
            )

            class FakePdfLoader:
                def __init__(self, path: str):
                    self.path = path

                def load(self):
                    return [page]

            with patch("rag_assistant.ingestion.PyPDFLoader", FakePdfLoader):
                chunks = load_and_split_pdf(pdf_path)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks))
        self.assertTrue(all(chunk.metadata["page"] == 2 for chunk in chunks))
        self.assertLess(
            chunks[1].metadata["start_index"],
            len(chunks[0].page_content),
        )

    def test_missing_pdf_raises_a_clear_error(self):
        with TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.pdf"
            with self.assertRaisesRegex(FileNotFoundError, "PDF not found"):
                load_and_split_pdf(missing_path)


if __name__ == "__main__":
    unittest.main()
