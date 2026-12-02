"""Stdlib-only CLI demo for the RAG Knowledge Assistant (sample project).

Runs the exact same retrieval + grounded-answer logic as app.py, with no
FastAPI / API key needed.

Usage:
    python3 demo.py "How do I reset my password?"
    python3 demo.py            # asks a default sample question
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings
from ingest import ingest
from prompt_eval import evaluate
from retriever import answer as grounded_answer


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "How do I reset my password?"
    chunks = ingest(settings.DOCS_DIR, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    result = grounded_answer(question, chunks,
                             top_k=settings.TOP_K,
                             escalation_threshold=settings.ESCALATION_THRESHOLD)
    print(f"Q: {question}\n")
    print(result["answer"])
    print(f"\nConfidence: {result['confidence']}  |  Escalated: {result['escalated']}")
    if result["citations"]:
        cited_text = [c.text for c in chunks
                      if c.citation() in result["citations"]]
        print("Eval:", evaluate(result["answer"], result["citations"], cited_text))


if __name__ == "__main__":
    main()
