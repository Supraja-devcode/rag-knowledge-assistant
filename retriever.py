"""Local TF-IDF retriever (sample project, stdlib only — no API key needed).

This is the *local* retriever used for the demo. In production, the same
interface is backed by Azure AI Search: `search(query, top_k)` returns
ranked chunks with a confidence score. Swapping in Azure AI Search means
replacing this class, not the code that calls it.
"""
import math
import re
from collections import Counter

from ingest import Chunk

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "how", "what", "when", "where", "who", "why", "can", "i", "my", "me",
    "to", "of", "in", "on", "for", "and", "or", "with", "by", "it", "its",
    "this", "that", "please", "you", "your", "we", "our", "be", "as", "at",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


class TFIDFRetriever:
    """TF-IDF over ingested chunks, cosine similarity, confidence = top score."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_freq: Counter = Counter()
        self.vectors: list[dict[str, float]] = []
        self.norms: list[float] = []
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            for token in counts:
                self.doc_freq[token] += 1
            self.vectors.append(dict(counts))
        n = len(chunks) or 1
        self.idf = {
            token: math.log((1 + n) / (1 + df)) + 1.0
            for token, df in self.doc_freq.items()
        }
        for vec in self.vectors:
            weighted = {t: c * self.idf.get(t, 1.0) for t, c in vec.items()}
            self.vectors[self.vectors.index(vec)] = weighted
            self.norms.append(math.sqrt(sum(v * v for v in weighted.values())) or 1.0)

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Return [(chunk, confidence)] ranked by cosine similarity."""
        q_counts = Counter(tokenize(query))
        q_vec = {t: c * self.idf.get(t, 1.0) for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored = []
        for chunk, vec, norm in zip(self.chunks, self.vectors, self.norms):
            dot = sum(q_vec.get(t, 0.0) * w for t, w in vec.items())
            scored.append((chunk, dot / (q_norm * norm)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def answer(question: str, chunks: list[Chunk], top_k: int = 3,
           escalation_threshold: float = 0.25) -> dict:
    """Compose a grounded answer from retrieved chunks.

    Returns a dict with `answer`, `citations`, `confidence`, and
    `escalated`. When confidence is below the threshold we do NOT guess —
    we escalate to a human, the same pattern used in production assistants.
    """
    retriever = TFIDFRetriever(chunks)
    results = retriever.search(question, top_k=top_k)
    confidence = results[0][1] if results else 0.0
    if confidence < escalation_threshold or not results:
        return {
            "answer": ("I could not find a reliable answer in the available "
                       "documents, so I am escalating this to a human "
                       "support agent instead of guessing."),
            "citations": [],
            "confidence": round(confidence, 3),
            "escalated": True,
        }
    top = [c for c, _ in results if _ > 0]
    answer_text = (
        "Based on the documents, here is what I found:\n\n"
        + "\n\n".join(
            f"- {c.text.strip()} {c.citation()}" for c in top
        )
    )
    return {
        "answer": answer_text,
        "citations": [c.citation() for c in top],
        "confidence": round(confidence, 3),
        "escalated": False,
    }
