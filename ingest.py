"""Document ingestion + chunking (sample project).

Loads plain-text / markdown files, splits them into overlapping chunks,
and keeps provenance (doc_id, title, chunk number) on every chunk so
answers can cite their source.
"""
import os
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    doc_id: str
    title: str
    chunk_no: int
    text: str

    def citation(self) -> str:
        return f"[{self.doc_id}, chunk {self.chunk_no}]"


def load_documents(docs_dir: str) -> list[dict]:
    """Load *.md / *.txt files from a folder. Returns [{doc_id, title, text}]."""
    docs = []
    for fname in sorted(os.listdir(docs_dir)):
        if not fname.endswith((".md", ".txt")):
            continue
        path = os.path.join(docs_dir, fname)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        # First markdown heading (or first line) is the title.
        title = fname
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("# "):
                title = line[2:].strip()
                break
            if line:
                title = line
                break
        docs.append({"doc_id": fname, "title": title, "text": text})
    return docs


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks on whitespace boundaries."""
    words = text.split()
    chunks, current, length = [], [], 0
    for word in words:
        if length + len(word) + 1 > size and current:
            chunks.append(" ".join(current))
            # Keep the last `overlap` chars worth of words for the next chunk.
            keep, kept_len = [], 0
            for w in reversed(current):
                if kept_len + len(w) > overlap:
                    break
                keep.append(w)
                kept_len += len(w) + 1
            current, length = list(reversed(keep)), kept_len
        current.append(word)
        length += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def ingest(docs_dir: str, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Load + chunk every document in `docs_dir`."""
    chunks: list[Chunk] = []
    for doc in load_documents(docs_dir):
        for i, piece in enumerate(chunk_text(doc["text"], size, overlap)):
            chunks.append(Chunk(doc["doc_id"], doc["title"], i + 1, piece))
    return chunks


if __name__ == "__main__":
    import sys
    chunks = ingest(sys.argv[1] if len(sys.argv) > 1 else "sample_docs")
    print(f"{len(chunks)} chunks ingested")
    for c in chunks[:3]:
        print("-", c.citation(), c.text[:120], "...")
