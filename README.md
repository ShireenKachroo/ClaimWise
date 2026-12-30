# ClaimWise

ClaimWise is an AI-powered health insurance policy assistant. Upload a policy PDF, ask questions in plain language, and get answers grounded in the policy wording, with page references and supporting excerpts.

> ClaimWise explains policy wording. It is not insurance, legal or medical advice, and it cannot approve or predict a claim decision.

## Features

- **Chat interface** with streaming answers and suggested questions
- **Persistent conversations** that can be reopened, continued, renamed and deleted
- **Topic bookmarks** to jump to earlier parts of a long chat
- **PDF upload** with indexing progress and duplicate detection
- **Cited answers** with section names, physical PDF page numbers and excerpts copied from the policy
- **Grounding checks** on citation IDs, page numbers and figures
- **Guardrails** for off-topic, ambiguous and prompt injection inputs, and for claim guarantees
- **Redaction** of common personal identifiers such as phone, Aadhaar, PAN and policy numbers
- **Structured JSON logging** without question text or API keys

## Tech stack

Python, Streamlit, Google Gemini (`google-genai`), ChromaDB, SQLite, PyMuPDF, Pydantic and pytest.

## How it works

```text
Indexing:  PDF -> extract -> structure -> chunk -> embed -> ChromaDB

Question:  guardrails -> retrieve -> filter evidence -> stream answer
           -> validate citations -> save and display
```

## Getting started

### Prerequisites

- Python 3.12 or later
- A Gemini API key

### Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Configuration

Copy `.env.example` to `.env` and set your key:

```text
GEMINI_API_KEY=your_key_here
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_GENERATION_MODEL` | `gemini-helium` | Answer model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `CLAIMWISE_RELEVANCE_THRESHOLD` | `1.0` | Maximum retrieval distance (lower is stricter) |
| `CLAIMWISE_TOP_K` | `8` | Evidence passages per question |
| `CLAIMWISE_MAX_UPLOAD_MB` | `20` | Upload size limit |
| `CLAIMWISE_DB_PATH` | `data/claimwise.db` | Chat database |
| `CHROMA_PERSIST_DIRECTORY` | `chroma_db` | Vector database |
| `CLAIMWISE_LOG_FILE` | `data/logs/claimwise.log` | Log file |

If you change the embedding model, delete the vector database and chat database, then upload your policies again. This also removes chat history.

### Run

```bash
streamlit run streamlit_app.py
```

The app opens at `http://localhost:8501`.

## Testing

Automated tests mock the Gemini API, so they need no key and use no quota.

```bash
pytest
```

## Evaluation

```bash
python tests/evaluation/run_evaluation.py          # offline checks
python tests/evaluation/run_evaluation.py --live   # calls Gemini and uses quota
```

Offline mode checks guardrail routing and that expected facts appear on the expected pages. Live mode also checks retrieval, citations and answers. Its report is saved to `data/evaluation_report.json` and should be reviewed manually.

The live evaluation requires the sample PDFs in `policy_docs/`, which are not committed to Git.

## Project structure

```text
├── streamlit_app.py          # Entry point
├── .streamlit/config.toml    # Theme
├── src/claimwise/
│   ├── app.py                # User interface
│   ├── config.py             # Environment configuration
│   ├── schemas.py            # Pydantic models
│   ├── ingestion.py          # Upload validation and progress
│   ├── indexing.py           # Indexing pipeline
│   ├── documents.py          # PDF text extraction
│   ├── structure.py          # Document structure
│   ├── chunking.py           # Clause-aware chunking
│   ├── embeddings.py         # Gemini embeddings
│   ├── vector_store.py       # ChromaDB storage
│   ├── retrieval.py          # Evidence search
│   ├── service.py            # Streaming answers and validation
│   ├── generation.py         # Model instructions and citation checks
│   ├── rag.py                # Earlier non-streaming path, not used by the UI
│   ├── guardrails.py         # Input and output safeguards
│   ├── storage.py            # SQLite persistence
│   ├── topics.py             # Topic bookmarks
│   └── observability.py      # Structured logging
└── tests/                    # Automated tests and evaluation
```

## Deployment

On Streamlit Community Cloud, set the entry point to `streamlit_app.py`, select Python 3.12 and add `GEMINI_API_KEY` in Secrets.

- **The app has no login.** All visitors to a deployment share its chats and policies, so keep it private.
- **Storage is temporary.** Chats and indexes can be lost when the app restarts.

## Known limitations

- Tables can lose their column layout during extraction. Verify plan-specific figures on the cited page.
- Citation checks confirm that a source was retrieved, not that it supports every sentence.
- Guardrails, redaction and topic labels are pattern-based. Names and medical details are not redacted.
- Questions are stored locally and sent to Gemini.
- Scanned PDFs are not supported (no OCR).
- Policies cannot be deleted from the interface.