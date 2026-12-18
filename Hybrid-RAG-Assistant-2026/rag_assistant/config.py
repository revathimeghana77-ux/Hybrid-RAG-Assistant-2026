import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

_pdf_path = Path(
    os.getenv(
        "PDF_PATH",
        "data/Invest Telangana Global Summit 2026 Report.pdf",
    )
)
PDF_PATH = _pdf_path if _pdf_path.is_absolute() else ROOT_DIR / _pdf_path

CHUNKS_PATH = ROOT_DIR / "data" / "chunks.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
