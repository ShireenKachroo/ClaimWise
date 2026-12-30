# ClaimWise

ClaimWise explains health insurance policy PDFs through a chat interface.
Answers come from clauses retrieved from the uploaded policy and cite physical
PDF pages. It is not insurance advice and cannot predict a claim decision.

## Run

Requires Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env               # then set GEMINI_API_KEY
streamlit run streamlit_app.py
```

## Test and evaluate

```bash
pytest
python tests/evaluation/run_evaluation.py          # offline
python tests/evaluation/run_evaluation.py --live   # uses Gemini quota
```

## Layout

| Module (`src/claimwise/`) | Responsibility |
| --- | --- |
| `app.py` | Streamlit interface |
| `ingestion.py` | Upload validation, progress, duplicates |
| `indexing.py` | PDF to ChromaDB pipeline |
| `service.py` | Retrieval, streaming generation, validation |
| `guardrails.py` | Input and output safeguards, PII redaction |
| `storage.py` | SQLite chats and policy list |
| `topics.py` | In-chat topic bookmarks |
| `observability.py` | JSON logs |
| `rag.py`, `generation.py` | Non-streaming pipeline |

## Deploying on Streamlit Community Cloud

Set the entry point to `streamlit_app.py`, choose Python 3.12 and add
`GEMINI_API_KEY` in Secrets.

**There is no login.** Everyone who can open the app sees the same chats and
policies, so keep a deployment private. The host's disk is temporary, so chats
and indexes are lost when the app restarts.