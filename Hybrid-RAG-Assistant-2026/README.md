# Invest Telangana Summit 2026 RAG Assistant

A Streamlit question-answering app that retrieves evidence from the supplied
**Invest Telangana Global Summit 2026 Report** and uses Groq to draft an answer.
The source PDF was provided for this project and is included in [`data/`](data/).

> **Scope:** This app searches only the supplied three-page report. It is not a
> complete database of Telangana investments. The report describes commitments,
> proposals, and MoUs; these should not be assumed to be completed investments.
> Answers summarize the report and are not independent fact-checking.

## Features

- PDF ingestion with page metadata and fixed chunking (1,000-character maximum,
  150-character overlap).
- Hybrid retrieval: Hugging Face sentence embeddings for semantic similarity
  and BM25 for keyword matching, combined with LangChain reciprocal-rank fusion.
- Groq-powered answers grounded in retrieved excerpts, with page citations.
- Streamlit chat interface that displays the supporting excerpts.
- Local PDF processing and local embeddings; only answer generation uses the
  Groq API.

## Architecture

```text
PDF
 └─ PyPDFLoader → RecursiveCharacterTextSplitter → JSONL chunks
                                                      │
Question → Hugging Face embeddings → vector search ───┤
        → BM25 keyword search ────────────────────────┴→ EnsembleRetriever
                                                           ↓
                                                retrieved excerpts + question
                                                           ↓
                                                Groq ChatGroq → cited answer
```

`rag_assistant/ingestion.py` builds the chunk file. At app startup,
`rag_assistant/retrieval.py` loads the chunks, builds an in-memory vector index
using `sentence-transformers/all-MiniLM-L6-v2`, and creates the BM25 retriever.
The model downloads from Hugging Face on first use and is cached locally.
`rag_assistant/answering.py` formats retrieved passages with page labels and
calls the configured Groq chat model. `app.py` provides the user interface.

## Requirements

- Python 3.13 (the current development environment is Python 3.13).
- A Groq API key for answer generation.
- Internet access on first use to install packages, download the embedding model,
  and contact Groq for generated answers.

## Setup on Windows

From the project directory, create and populate a virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create your local environment file and add your Groq key:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. The default model is
`openai/gpt-oss-20b`; set `GROQ_MODEL` to another model available to your Groq
account if needed. Never commit `.env` or paste API keys into source files.

## Ingest and run

The supplied PDF is in `data/`. Ingest it, then start Streamlit:

```powershell
python -m rag_assistant.ingestion
streamlit run app.py
```

Ingestion writes `data/chunks.jsonl`; it can be rerun after replacing the PDF.
The generated chunk file and local `.env` are excluded from Git. The app builds
the in-memory retrieval indexes at startup, so the ingestion command must be run
before the first launch.

## Example questions

- What were the summit's total investment commitments, and how did they compare
  with the December 2025 edition?
- How many investment MoUs and non-financial partnerships were reported?
- Which sector had the highest reported employment impact?
- What do the CURE, PURE, and RARE zones represent?

Answers should cite report pages. Open **Retrieved report excerpts** in the app
to check the supporting text.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Authentication for answer generation | Required |
| `GROQ_MODEL` | Groq chat model ID | `openai/gpt-oss-20b` |
| `PDF_PATH` | Path to the source PDF | `data/Invest Telangana Global Summit 2026 Report.pdf` |

`CHUNK_SIZE`, `CHUNK_OVERLAP`, and `TOP_K` are defined in
`rag_assistant/config.py`.

## Privacy and security

- PDF parsing, chunking, and question/document embeddings run locally. Hugging
  Face is contacted to download the embedding model, not to submit report text
  or questions for embedding.
- The question and retrieved excerpts are sent to Groq for answer generation.
- API keys belong in the ignored `.env` file or deployment secrets, never in
  committed files. `.env.example` contains placeholders only.
- Answers are constrained to retrieved excerpts. The UI shows those excerpts
  for verification, but generated answers can still be incomplete or wrong.

## Error handling and limitations

The app reports missing PDF/chunk files, PDFs without extractable text, invalid
chunk records, missing API keys, and Groq request/model errors. The supplied
report is short and text-based; image-only PDFs would need OCR. Retrieval quality
depends on the source report and retrieved passages, and this prototype does not
verify whether a reported MoU or commitment was later completed.

## Tests

Run the unit tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```

The tests cover fixed-size chunking, preservation of page metadata, and the
missing-PDF error path.

## Project layout

```text
app.py                  Streamlit interface
rag_assistant/
  answering.py           Groq answer generation and grounded prompt
  config.py              Paths and RAG settings
  ingestion.py           PDF loading, chunking, and JSONL output
  retrieval.py           Dense + BM25 hybrid retrieval
data/
  Invest Telangana Global Summit 2026 Report.pdf
tests/
  test_ingestion.py      Ingestion unit tests
requirements.txt         Python dependencies
.env.example             Safe environment-variable template
```
## Author
G.Revathi (https://github.com/revathimeghana77-ux/Hybrid-RAG-Assistant-2026)