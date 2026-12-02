"""FastAPI app for the RAG Knowledge Assistant (sample project).

Endpoints:
  GET  /health  -> {"status": "ok", ...}
  POST /ask     -> {"question": "..."} -> grounded answer + citations

Run:  python3 app.py   (then open http://127.0.0.1:8000/docs)

If Azure credentials are set (see config.py), the app *would* call
Azure OpenAI / Azure AI Search there — the local TF-IDF path is the
default and is what runs in this demo, so no key is needed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings
from ingest import ingest
from retriever import answer as grounded_answer

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - helpful error, not a crash
    raise SystemExit(
        "FastAPI is not installed. Run: pip install -r requirements.txt\n"
        "Or try the stdlib-only demo instead: python3 demo.py \"your question\""
    ) from exc

app = FastAPI(title="RAG Knowledge Assistant (Sample)",
              description="Sample RAG demo — grounded answers with citations.")
CHUNKS = ingest(settings.DOCS_DIR, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: float
    escalated: bool


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(CHUNKS),
            "azure_configured": settings.use_azure}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return grounded_answer(req.question, CHUNKS,
                           top_k=settings.TOP_K,
                           escalation_threshold=settings.ESCALATION_THRESHOLD)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
