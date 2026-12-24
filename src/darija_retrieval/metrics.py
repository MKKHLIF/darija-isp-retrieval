"""Ranking metrics, bootstrap confidence intervals, and paired significance tests.

Implements all evaluation requirements from Section 5 of the project proposal:
- Primary metric: nDCG@10
- Supporting metrics: Recall@k, MRR, and Hit@3 (the business indicator: share of
  queries where a relevant article appears in the top three results)
- Uncertainty quantification: bootstrap confidence intervals over queries
- System comparison: paired bootstrap test so small noise differences are never
  over-claimed as improvements
- Stratified breakdowns: results split by query script and by document language
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def _normalize_relevance(relevant: set[str] | Sequence[str] | Mapping[str, float]) -> dict[str, float]:
    """Convert binary sets/lists or graded dicts into {article_id: positive_gain}."""
    if isinstance(relevant, Mapping):
        return {doc_id: float(grade) for doc_id, grade in relevant.items() if float(grade) > 0.0}
    return {doc_id: 1.0 for doc_id in relevant}


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant: set[str] | Sequence[str] | Mapping[str, float],
    k: int = 10,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank k (nDCG@k)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    rel_map = _normalize_relevance(relevant)
    if not rel_map:
        return 0.0

    # Standard logarithmic discount: gain / log2(rank + 1), with 1-indexed ranks.
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        gain = rel_map.get(doc_id, 0.0)
        if gain > 0.0:
            dcg += (2.0**gain - 1.0) / math.log2(rank + 1.0)

    ideal_gains = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum((2.0**gain - 1.0) / math.log2(rank + 1.0) for rank, gain in enumerate(ideal_gains, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant: set[str] | Sequence[str] | Mapping[str, float],
    k: int = 10,
) -> float:
    """Fraction of all relevant documents retrieved within the top k results."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    rel_map = _normalize_relevance(relevant)
    if not rel_map:
        return 0.0

    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in rel_map)
    return hits / len(rel_map)


def hit_at_k(
    ranked_ids: Sequence[str],
    relevant: set[str] | Sequence[str] | Mapping[str, float],
    k: int = 3,
) -> float:
    """Return 1.0 if at least one relevant document appears in top k, else 0.0.

    At k=3, this is the project's business indicator: the share of searches where
    the right help article appears among the first three results.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    rel_map = _normalize_relevance(relevant)
    if not rel_map:
        return 0.0

    return 1.0 if any(doc_id in rel_map for doc_id in ranked_ids[:k]) else 0.0


def reciprocal_rank(
    ranked_ids: Sequence[str],
    relevant: set[str] | Sequence[str] | Mapping[str, float],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (1 / rank of the first relevant document)."""
    rel_map = _normalize_relevance(relevant)
    if not rel_map:
        return 0.0

    candidates = ranked_ids if k is None else ranked_ids[:k]
    for rank, doc_id in enumerate(candidates, start=1):
        if doc_id in rel_map:
            return 1.0 / rank
    return 0.0


def bootstrap_confidence_interval(
    values: Sequence[float],
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate mean and percentile bootstrap confidence interval over per-query scores."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0}

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    sample_means = arr[indices].mean(axis=1)

    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(sample_means, [alpha, 1.0 - alpha])

    return {
        "mean": float(arr.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def paired_bootstrap_test(
    scores_baseline: Sequence[float],
    scores_candidate: Sequence[float],
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compare two retrieval systems evaluated on the exact same queries.

    Returns:
        - mean_baseline, mean_candidate, mean_diff (candidate - baseline)
        - ci_low, ci_high: bootstrap confidence interval for mean_diff
        - p_value: two-sided paired randomization/sign-flip p-value
    """
    base = np.asarray(scores_baseline, dtype=np.float64)
    cand = np.asarray(scores_candidate, dtype=np.float64)
    if base.shape != cand.shape or base.size == 0:
        raise ValueError("Baseline and candidate score arrays must be non-empty and aligned.")

    diffs = cand - base
    observed_diff = float(diffs.mean())

    rng = np.random.default_rng(seed)

    # 1. Bootstrap confidence interval for the mean paired improvement.
    boot_indices = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_diffs = diffs[boot_indices].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    ci_low, ci_high = np.quantile(boot_diffs, [alpha, 1.0 - alpha])

    # 2. Exact-style paired sign-flip permutation test (Dror et al., ACL 2018).
    # Under the null hypothesis (systems are equivalent), flipping the sign of
    # each query's difference is equally likely.
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, diffs.size))
    perm_diffs = (signs * diffs).mean(axis=1)
    extreme_count = int(np.sum(np.abs(perm_diffs) >= abs(observed_diff) - 1e-12))
    p_value = (extreme_count + 1.0) / (n_resamples + 1.0)

    return {
        "n_queries": int(diffs.size),
        "mean_baseline": float(base.mean()),
        "mean_candidate": float(cand.mean()),
        "mean_diff": observed_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
    }


@dataclass(frozen=True)
class EvaluationRecord:
    """Minimal query metadata required to score and slice retrieval outputs."""

    query_id: str
    relevant_article_ids: tuple[str, ...]
    query_script: str = "unknown"
    doc_language: str = "unknown"


def compute_query_metrics(
    ranked_ids: Sequence[str],
    relevant_ids: Sequence[str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute all ranking metrics for a single query."""
    # Deduplicate ranked IDs while keeping their first (highest-ranked) position.
    seen: set[str] = set()
    unique_ranked: list[str] = []
    for doc_id in ranked_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_ranked.append(doc_id)

    metrics: dict[str, float] = {
        "mrr": reciprocal_rank(unique_ranked, relevant_ids),
        "mrr@10": reciprocal_rank(unique_ranked, relevant_ids, k=10),
    }
    for k in ks:
        metrics[f"ndcg@{k}"] = ndcg_at_k(unique_ranked, relevant_ids, k=k)
        metrics[f"recall@{k}"] = recall_at_k(unique_ranked, relevant_ids, k=k)
        metrics[f"hit@{k}"] = hit_at_k(unique_ranked, relevant_ids, k=k)
    return metrics


def evaluate_predictions(
    records: Sequence[EvaluationRecord],
    rankings_by_query_id: Mapping[str, Sequence[str]],
    ks: Sequence[int] = (1, 3, 5, 10),
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a retrieval system overall and split by script and doc language.

    Args:
        records: Evaluation queries with ground-truth relevant article IDs.
        rankings_by_query_id: Mapping query_id -> ranked list of article_ids.
        ks: Cutoffs for nDCG@k, Recall@k, and Hit@k.
        bootstrap_samples: Number of bootstrap resamples for CIs.
        confidence_level: Confidence level (default 0.95).
        seed: Random seed for reproducible confidence intervals.

    Returns:
        Dictionary containing:
        - 'n_queries'
        - 'overall': metric -> {mean, ci_low, ci_high, std}
        - 'by_query_script': script -> {n_queries, metrics}
        - 'by_doc_language': language -> {n_queries, metrics}
        - 'per_query': list of per-query metric dictionaries (for paired tests & error analysis)
    """
    per_query_rows: list[dict[str, Any]] = []
    metric_lists: dict[str, list[float]] = defaultdict(list)
    by_script: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_lang: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for record in records:
        ranked_ids = rankings_by_query_id.get(record.query_id, [])
        q_metrics = compute_query_metrics(ranked_ids, record.relevant_article_ids, ks=ks)

        for name, value in q_metrics.items():
            metric_lists[name].append(value)
            by_script[record.query_script][name].append(value)
            by_lang[record.doc_language][name].append(value)

        # Find the first rank where a relevant article appears (None if missed).
        rel_set = set(record.relevant_article_ids)
        first_hit_rank: int | None = None
        for rank, doc_id in enumerate(ranked_ids, start=1):
            if doc_id in rel_set:
                first_hit_rank = rank
                break

        per_query_rows.append(
            {
                "query_id": record.query_id,
                "query_script": record.query_script,
                "doc_language": record.doc_language,
                "relevant_article_ids": list(record.relevant_article_ids),
                "first_relevant_rank": first_hit_rank,
                "metrics": q_metrics,
            }
        )

    def _summarize(group_metrics: Mapping[str, Sequence[float]], group_seed: int) -> dict[str, Any]:
        return {
            name: bootstrap_confidence_interval(
                vals,
                n_resamples=bootstrap_samples,
                confidence_level=confidence_level,
                seed=group_seed,
            )
            for name, vals in sorted(group_metrics.items())
        }

    overall_summary = _summarize(metric_lists, seed)

    script_summary = {
        script: {
            "n_queries": len(next(iter(m_dict.values()), [])),
            "metrics": _summarize(m_dict, seed + idx + 1),
        }
        for idx, (script, m_dict) in enumerate(sorted(by_script.items()))
    }

    lang_summary = {
        lang: {
            "n_queries": len(next(iter(m_dict.values()), [])),
            "metrics": _summarize(m_dict, seed + 100 + idx),
        }
        for idx, (lang, m_dict) in enumerate(sorted(by_lang.items()))
    }

    return {
        "n_queries": len(records),
        "overall": overall_summary,
        "by_query_script": script_summary,
        "by_doc_language": lang_summary,
        "per_query": per_query_rows,
    }
