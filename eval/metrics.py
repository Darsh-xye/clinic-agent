"""Metric functions for the evaluations: plain Python, unit-tested in tests/test_eval.py."""

import statistics


def doc_ranking(chunk_doc_ids: list[str]) -> list[str]:
    """Chunks are ranked; metrics are per document. Keep each document's best rank."""
    return list(dict.fromkeys(chunk_doc_ids))


def recall_at_k(ranked_chunk_docs: list[str], relevant: list[str], k: int = 5) -> float:
    """Share of the relevant documents found in the top k retrieved chunks."""
    if not relevant:
        raise ValueError("recall needs at least one relevant document")
    found = set(ranked_chunk_docs[:k])
    return sum(doc in found for doc in relevant) / len(relevant)


def reciprocal_rank(ranked_chunk_docs: list[str], relevant: list[str]) -> float:
    """1 / rank of the first relevant document (ranked by documents), 0 if none."""
    for rank, doc in enumerate(doc_ranking(ranked_chunk_docs), start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * p // 100))  # ceil(n * p / 100)
    return ordered[int(rank) - 1]


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def cost_usd(tokens_in: int, tokens_out: int, price: dict) -> float:
    """price: {"input": usd per million tokens, "output": usd per million tokens}."""
    return (tokens_in * price["input"] + tokens_out * price["output"]) / 1_000_000


CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Raw agreement and Cohen's kappa between two raters' labels."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    observed = sum(a == b for a, b in pairs) / n
    labels = {x for pair in pairs for x in pair}
    expected = sum(
        (sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n)
        for lab in labels
    )
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {"n": n, "agreement": observed, "kappa": kappa}
