# RAG Knowledge Assistant — Sample Project

> **SAMPLE / DEMONSTRATION PROJECT** — built Dec 1, 2026 by Supraja Boppana
> to show her RAG skills. This is **not** production work from Gainwell,
> Elevance Health, or Amazon, and it contains no employer data, clients,
> or real metrics. All documents in `sample_docs/` are fictional, written
> for this demo.

A FastAPI knowledge assistant that answers questions **grounded in documents**,
with citations, a confidence score, and human escalation when confidence is low.

## What it demonstrates

- Document ingestion + chunking (markdown / plain text)
- Retrieval with a local TF-IDF retriever — **no API key needed to run**
- Grounded answers: every answer cites the chunk(s) it came from
- Confidence scoring + human escalation when confidence is below threshold
- Prompt-evaluation stub (`prompt_eval.py`) — the same idea as the LLM
  evaluation work in her production RAG systems
- Clean plug-in points for **Azure OpenAI + Azure AI Search** via env vars
  (see `config.py` / `app.py`): set `AZURE_OPENAI_ENDPOINT`,
  `AZURE_OPENAI_API_KEY`, `AZURE_AI_SEARCH_ENDPOINT`, `AZURE_AI_SEARCH_API_KEY`
  and the app swaps the local retriever / generator for the Azure ones.

## Tech

Python 3.10+, FastAPI, Uvicorn (API), TF-IDF retriever (stdlib, no key needed)

## Run it

```bash
cd rag-knowledge-assistant
pip install -r requirements.txt

# 1) Demo without any server / API key (stdlib only):
python3 demo.py "How do I reset my password?"

# 2) Full API (FastAPI):
python3 app.py
# then open http://127.0.0.1:8000/docs
# POST /ask  {"question": "How do I reset my password?"}
# GET  /health
```

## How it works

1. `ingest.py` loads `sample_docs/*.md`, splits each doc into overlapping
   chunks (~500 chars, 100-char overlap), and keeps `doc_id`, `title`,
   and chunk text with each chunk.
2. `retriever.py` builds a TF-IDF index over the chunks and returns the
   top-k chunks by cosine similarity, with a confidence score.
3. `app.py` / `demo.py` compose a grounded answer from the top chunks,
   attach citations (`[doc_id, chunk #]`), and if confidence < 0.25
   return an escalation message instead of guessing — the same
   human-in-the-loop pattern used in her production assistants.

## Files

| File | What it does |
|---|---|
| `app.py` | FastAPI app: `GET /health`, `POST /ask` |
| `demo.py` | Stdlib-only CLI demo (no FastAPI needed) |
| `ingest.py` | Document loading + chunking |
| `retriever.py` | TF-IDF retriever + confidence scoring |
| `prompt_eval.py` | Prompt-evaluation stub (groundedness + citation checks) |
| `config.py` | Env-var config, Azure plug-in points |
| `sample_docs/` | Fictional sample documents (demo data only) |
