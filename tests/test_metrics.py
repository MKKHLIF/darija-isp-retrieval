"""Tests for ranking metrics, bootstrap CIs, paired tests, and stratified breakdowns."""

import math

import pytest

from darija_retrieval.metrics import (
    EvaluationRecord,
    bootstrap_confidence_interval,
    evaluate_predictions,
    hit_at_k,
    ndcg_at_k,
    paired_bootstrap_test,
    recall_at_k,
    reciprocal_rank,
)


def test_ranking_metrics_exact_hand_checked_values() -> None:
    ranked = ["d1", "d2", "d3", "d4"]
    relevant = {"d3"}

    # Relevant item at rank 3 -> DCG = 1 / log2(3 + 1) = 1 / 2 = 0.5, IDCG = 1.0
    assert ndcg_at_k(ranked, relevant, k=10) == pytest.approx(0.5)
    assert ndcg_at_k(ranked, relevant, k=2) == pytest.approx(0.0)
    assert recall_at_k(ranked, relevant, k=3) == pytest.approx(1.0)
    assert recall_at_k(ranked, relevant, k=2) == pytest.approx(0.0)
    assert hit_at_k(ranked, relevant, k=3) == pytest.approx(1.0)
    assert reciprocal_rank(ranked, relevant) == pytest.approx(1.0 / 3.0)

    # Two relevant documents at ranks 1 and 4 -> DCG = 1/log2(2) + 1/log2(5)
    two_rel = {"d1", "d4"}
    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(ranked, two_rel, k=5) == pytest.approx(expected_dcg / expected_idcg)


def test_bootstrap_ci_is_reproducible_and_bounded() -> None:
    scores = [0.2, 0.4, 0.6, 0.8, 1.0, 0.5, 0.9, 0.7]
    ci_a = bootstrap_confidence_interval(scores, n_resamples=1000, seed=42)
    ci_b = bootstrap_confidence_interval(scores, n_resamples=1000, seed=42)

    assert ci_a == ci_b
    assert ci_a["ci_low"] <= ci_a["mean"] <= ci_a["ci_high"]


def test_paired_bootstrap_distinguishes_real_gain_from_no_difference() -> None:
    base = [0.1, 0.2, 0.0, 0.3, 0.1, 0.2, 0.0, 0.2, 0.1, 0.3]
    better = [0.8, 0.9, 0.7, 1.0, 0.8, 0.9, 0.6, 0.9, 0.8, 1.0]

    gain_res = paired_bootstrap_test(base, better, n_resamples=2000, seed=42)
    assert gain_res["mean_diff"] > 0.6
    assert gain_res["ci_low"] > 0.0
    assert gain_res["p_value"] < 0.01

    same_res = paired_bootstrap_test(base, base, n_resamples=1000, seed=42)
    assert same_res["mean_diff"] == 0.0
    assert same_res["p_value"] == 1.0


def test_evaluate_predictions_stratifies_by_script_and_doc_language() -> None:
    records = [
        EvaluationRecord("q1", ("a1",), query_script="arabizi", doc_language="fr"),
        EvaluationRecord("q2", ("a2",), query_script="arabic", doc_language="ar"),
        EvaluationRecord("q3", ("a3",), query_script="mixed", doc_language="fr"),
    ]
    rankings = {
        "q1": ["a1", "a2", "a3"],  # rank 1
        "q2": ["a1", "a2", "a3"],  # rank 2
        "q3": ["a1", "a2", "a4"],  # missed
    }

    report = evaluate_predictions(records, rankings, ks=(1, 3, 10), bootstrap_samples=200, seed=7)
    assert report["n_queries"] == 3
    assert report["overall"]["hit@3"]["mean"] == pytest.approx(2.0 / 3.0)
    assert set(report["by_query_script"].keys()) == {"arabizi", "arabic", "mixed"}
    assert set(report["by_doc_language"].keys()) == {"fr", "ar"}
    assert report["by_doc_language"]["ar"]["metrics"]["hit@3"]["mean"] == pytest.approx(1.0)
    assert report["by_doc_language"]["fr"]["metrics"]["hit@3"]["mean"] == pytest.approx(0.5)
