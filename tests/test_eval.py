"""The evaluation's metric functions and its question file. No LLM, no database."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from metrics import (  # noqa: E402
    agreement,
    cost_usd,
    doc_ranking,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def test_doc_ranking_keeps_each_documents_best_rank():
    assert doc_ranking(["a", "b", "a", "c"]) == ["a", "b", "c"]


def test_recall_at_k_counts_relevant_documents_in_the_top_k_chunks():
    ranked = ["a", "a", "b", "c", "d", "e"]
    assert recall_at_k(ranked, ["b"], 5) == 1.0
    assert recall_at_k(ranked, ["e"], 5) == 0.0  # 6th chunk
    assert recall_at_k(ranked, ["b", "z"], 5) == 0.5
    with pytest.raises(ValueError):
        recall_at_k(ranked, [], 5)


def test_reciprocal_rank_is_by_document():
    assert reciprocal_rank(["a", "a", "b"], ["b"]) == 0.5  # 2nd document, 3rd chunk
    assert reciprocal_rank(["a", "b"], ["a", "b"]) == 1.0
    assert reciprocal_rank(["a"], ["z"]) == 0.0


def test_percentile_nearest_rank():
    values = list(range(1, 21))  # 1..20
    assert percentile(values, 50) == 10
    assert percentile(values, 95) == 19
    assert percentile(values, 100) == 20
    assert percentile([7], 95) == 7
    assert percentile([], 95) is None


def test_cost():
    assert cost_usd(1_000_000, 0, {"input": 0.33, "output": 0.71}) == pytest.approx(0.33)
    assert cost_usd(1000, 500, {"input": 0.33, "output": 0.71}) == pytest.approx(0.000685)


def test_agreement_and_kappa():
    same = agreement([("a", "a"), ("b", "b"), ("a", "a"), ("b", "b")])
    assert same["agreement"] == 1.0 and same["kappa"] == 1.0
    half = agreement([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")])
    assert half["agreement"] == 0.5 and half["kappa"] == pytest.approx(0.0)
    assert agreement([])["n"] == 0


def test_question_file_is_well_formed():
    rows = [json.loads(x) for x in (ROOT / "eval" / "rag_questions.jsonl").read_text().splitlines()]
    doc_ids = {p.stem for p in (ROOT / "data" / "docs").glob("*.md")} | {"clinic-records"}

    assert len(rows) >= 60
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["language"] for r in rows} == {"en", "hi", "hinglish"}
    assert {r["split"] for r in rows} == {"dev", "test"}
    assert 8 <= sum(not r["answerable"] for r in rows) <= 14
    for r in rows:
        assert set(r["relevant_sources"]) <= doc_ids, r["id"]
        assert bool(r["relevant_sources"]) == r["answerable"], r["id"]
        assert r["question"].strip() and r["expected_answer"].strip(), r["id"]
    # dev and test never share a question
    dev = {r["question"].lower() for r in rows if r["split"] == "dev"}
    assert not dev & {r["question"].lower() for r in rows if r["split"] == "test"}
