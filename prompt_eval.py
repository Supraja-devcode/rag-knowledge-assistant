"""Prompt-evaluation stub (sample project).

In production, LLM answers are evaluated for groundedness (does the answer
actually come from the cited chunks?), citation coverage, and refusal
quality. This stub implements those checks with plain string matching so
it runs without an LLM — the same checks, just without a judge model.
"""
import re


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def evaluate(answer: str, citations: list[str], chunks_text: list[str]) -> dict:
    """Return groundedness / citation scores in [0, 1] plus a pass flag."""
    if not answer.strip():
        return {"groundedness": 0.0, "citation_coverage": 0.0, "passed": False}
    answer_words = _words(answer)
    cited_words = set()
    for text in chunks_text:
        cited_words |= _words(text)
    # Groundedness: share of (non-trivial) answer words that appear in the
    # cited chunks. A grounded answer scores high; a hallucinated one low.
    overlap = answer_words & cited_words
    groundedness = round(len(overlap) / max(len(answer_words), 1), 3)
    # Citation coverage: does the answer actually carry citations?
    has_citations = bool(citations) and bool(re.search(r"\[.+, chunk \d+\]", answer))
    citation_coverage = 1.0 if has_citations else 0.0
    passed = groundedness >= 0.5 and citation_coverage == 1.0
    return {
        "groundedness": groundedness,
        "citation_coverage": citation_coverage,
        "passed": passed,
    }


if __name__ == "__main__":
    print(evaluate(
        "Reset it in Settings [sample-doc.md, chunk 1]",
        ["[sample-doc.md, chunk 1]"],
        ["Go to Settings and choose Reset Password."],
    ))
