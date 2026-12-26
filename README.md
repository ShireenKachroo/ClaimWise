# ClaimWise

ClaimWise will explain health insurance policy documents and help users assess
claim readiness. This repository currently contains only the initial project
structure; application behavior and dependency setup are intentionally deferred.

## Project layout

```text
ClaimWise/
├── policy_docs/             # Existing local policy PDFs; not application source
├── src/
│   └── claimwise/
│       ├── __init__.py
│       ├── app.py            # Streamlit interface and application entry point
│       ├── config.py         # Application settings and environment configuration
│       ├── documents.py      # PDF text extraction and document preparation
│       ├── llm.py            # Gemini API integration
│       ├── schemas.py        # Pydantic models for structured data and responses
│       ├── structure.py      # Deterministic document hierarchy reconstruction
│       ├── chunking.py       # Clause-aware chunk creation
│       ├── embeddings.py     # Gemini embedding generation
│       ├── vector_store.py   # Persistent ChromaDB storage
│       ├── indexing.py       # End-to-end document indexing orchestration
│       ├── retrieval.py      # Query embedding and ChromaDB retrieval
│       ├── generation.py     # Grounded Gemini answer generation
│       └── rag.py            # Retrieval-to-generation orchestration
└── tests/                    # Automated tests, organized alongside future features
```

## Responsibilities and intended flow

- `app.py` owns Streamlit pages and user interaction. It should call application
  components rather than contain document-processing or model-integration code.
- `config.py` will centralize settings, including API credentials read from the
  environment. Secrets must not be committed.
- `documents.py` will extract and prepare policy text using PyMuPDF.
- `structure.py` converts extraction output into a JSON-friendly document
  hierarchy without re-extracting the PDF or using an LLM.
- `chunking.py` converts reconstructed documents into structured,
  JSON-serializable chunks without embeddings or vector storage.
- `embeddings.py` generates Gemini embeddings for chunk text using the
  document-oriented retrieval task type.
- `vector_store.py` persists chunk text, embeddings, and metadata in ChromaDB.
- `indexing.py` orchestrates extraction, reconstruction, chunking, embedding,
  artifact writing, and ChromaDB indexing.
- `retrieval.py` embeds user queries and retrieves relevant chunks from
  ChromaDB with document filtering and relevance thresholds.
- `generation.py` creates grounded, structured answers from retrieved policy
  evidence and validates citations against the supplied chunks.
- `rag.py` orchestrates retrieval and generation for a user question.
- `llm.py` will call Gemini through the official `google-genai` SDK and return
  model output for validation.
- `schemas.py` will define Pydantic models used to validate structured outputs.
- `tests/` will hold focused automated tests for these components as they are
  implemented.

The eventual request flow can stay straightforward: Streamlit accepts a policy
or question, document and retrieval components provide relevant policy text, the
Gemini integration produces an answer, and Pydantic validates its structure
before the UI presents it.

GitHub branches, pull requests, and CI workflows are repository practices rather
than application modules. Add automated checks under `.github/workflows/` when
the test and dependency setup is chosen.
