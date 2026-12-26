"""Strict data separation, leakage detection, and generalization splits.

Directly enforces Section 10 of the course specifications and Section 5 of the
project proposal:
1. Dev and test sets contain ONLY human-written queries (never LLM-generated).
2. Near-duplicates between training queries and human dev/test queries are
   detected and removed from training before any model touches them.
3. Supports a secondary held-out-articles split where selected articles are
   excluded from training queries so we can test generalization to unseen content.
"""

from __future__ import annotations

import difflib
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from darija_retrieval.data import Article, QueryExample, resolve_target_language
from darija_retrieval.text import clean_whitespace, fold_latin_accents, normalize_arabic_light


def normalize_for_dedup(text: str) -> str:
    """Produce a canonical lowercase string for duplicate/near-duplicate matching."""
    cleaned = clean_whitespace(text)
    cleaned = normalize_arabic_light(cleaned, normalize_ta_marbuta=True)
    cleaned = fold_latin_accents(cleaned).lower()
    return cleaned


def assert_human_only(queries: Sequence[QueryExample], split_name: str) -> None:
    """Raise ValueError if any non-human query appears in a dev or test split."""
    non_human = [q.query_id for q in queries if q.origin != "human"]
    if non_human:
        raise ValueError(
            f"Split '{split_name}' must contain only human-written queries, "
            f"but found {len(non_human)} non-human query IDs: {non_human[:5]}"
        )


@dataclass(frozen=True)
class LeakageMatch:
    """One detected duplicate or near-duplicate pair across train and eval splits."""

    train_query_id: str
    eval_query_id: str
    train_query: str
    eval_query: str
    similarity: float
    match_type: str  # "exact" or "char_ngram_cosine"


def find_near_duplicate_queries(
    train_queries: Sequence[QueryExample],
    eval_queries: Sequence[QueryExample],
    similarity_threshold: float = 0.80,
) -> list[LeakageMatch]:
    """Identify exact and character n-gram near-duplicates between train and eval.

    Character 3-5-grams work well for Darija/Arabizi because small spelling
    changes (e.g. 'kifech nbadel wifi' vs 'kifach nbaddel wifi') still produce
    high cosine similarity.
    """
    if not train_queries or not eval_queries:
        return []

    norm_train = [normalize_for_dedup(q.query) for q in train_queries]
    norm_eval = [normalize_for_dedup(q.query) for q in eval_queries]

    matches: list[LeakageMatch] = []
    matched_train_indices: set[int] = set()

    # 1. Fast exact-match pass first.
    eval_by_norm: dict[str, int] = {}
    for eval_idx, text in enumerate(norm_eval):
        eval_by_norm.setdefault(text, eval_idx)

    for train_idx, text in enumerate(norm_train):
        if text in eval_by_norm:
            eval_idx = eval_by_norm[text]
            matched_train_indices.add(train_idx)
            matches.append(
                LeakageMatch(
                    train_query_id=train_queries[train_idx].query_id,
                    eval_query_id=eval_queries[eval_idx].query_id,
                    train_query=train_queries[train_idx].query,
                    eval_query=eval_queries[eval_idx].query,
                    similarity=1.0,
                    match_type="exact",
                )
            )

    # 2. Unweighted character n-gram cosine similarity (use_idf=False keeps scores
    # independent of corpus size) combined with edit-based sequence similarity.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), use_idf=False, norm="l2")
    combined = norm_train + norm_eval
    char_matrix = vectorizer.fit_transform(combined)
    train_vecs = char_matrix[: len(norm_train)]
    eval_vecs = char_matrix[len(norm_train) :]

    # Cosine similarity matrix of shape (n_train, n_eval) because rows are L2-normalized.
    sim_matrix = (train_vecs @ eval_vecs.T).toarray()

    for train_idx in range(len(train_queries)):
        if train_idx in matched_train_indices:
            continue
        best_eval_idx = int(np.argmax(sim_matrix[train_idx]))
        ngram_sim = float(sim_matrix[train_idx, best_eval_idx])
        seq_sim = difflib.SequenceMatcher(None, norm_train[train_idx], norm_eval[best_eval_idx]).ratio()
        best_sim = max(ngram_sim, seq_sim)
        if best_sim >= similarity_threshold:
            matches.append(
                LeakageMatch(
                    train_query_id=train_queries[train_idx].query_id,
                    eval_query_id=eval_queries[best_eval_idx].query_id,
                    train_query=train_queries[train_idx].query,
                    eval_query=eval_queries[best_eval_idx].query,
                    similarity=best_sim,
                    match_type="near_duplicate",
                )
            )

    return sorted(matches, key=lambda item: item.similarity, reverse=True)


def filter_leaking_train_queries(
    train_queries: Sequence[QueryExample],
    eval_queries: Sequence[QueryExample],
    similarity_threshold: float = 0.80,
) -> tuple[list[QueryExample], list[LeakageMatch]]:
    """Remove any training queries that are duplicates or near-duplicates of eval queries.

    The human evaluation queries are never modified; only colliding training
    queries are filtered out, and all removed pairs are returned for reporting.
    """
    matches = find_near_duplicate_queries(
        train_queries=train_queries,
        eval_queries=eval_queries,
        similarity_threshold=similarity_threshold,
    )
    leaking_ids = {match.train_query_id for match in matches}
    clean_train = [q for q in train_queries if q.query_id not in leaking_ids]
    return clean_train, matches


def split_human_queries_dev_test(
    human_queries: Sequence[QueryExample],
    articles: Sequence[Article],
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> tuple[list[QueryExample], list[QueryExample]]:
    """Split human queries into stratified dev and test sets with zero overlap.

    Stratification balances (query_script, target_doc_language) across dev and
    test so neither split is skewed toward one script or one language.
    """
    assert_human_only(human_queries, split_name="human_pool")
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError(f"dev_ratio must be in (0, 1), got {dev_ratio}.")

    articles_by_id = {article.article_id: article for article in articles}
    strata: dict[tuple[str, str], list[QueryExample]] = defaultdict(list)

    for query in human_queries:
        lang = resolve_target_language(query.relevant_article_ids, articles_by_id)
        strata[(query.query_script, lang)].append(query)

    rng = random.Random(seed)
    dev_queries: list[QueryExample] = []
    test_queries: list[QueryExample] = []

    for key in sorted(strata.keys()):
        group = list(strata[key])
        rng.shuffle(group)
        # Keep at least 1 test example if a stratum has >= 2 examples.
        n_dev = int(round(len(group) * dev_ratio))
        if len(group) >= 2:
            n_dev = max(1, min(n_dev, len(group) - 1))
        dev_queries.extend(group[:n_dev])
        test_queries.extend(group[n_dev:])

    return dev_queries, test_queries


def create_held_out_article_split(
    articles: Sequence[Article],
    train_queries: Sequence[QueryExample],
    human_queries: Sequence[QueryExample],
    held_out_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, object]:
    """Create the secondary 'unseen articles' generalization check from Section 5.

    A subset of articles (that have human queries) is excluded from all training
    queries. We then train on the remaining articles' queries and evaluate on
    human queries targeting the excluded articles — while still retrieving over
    the FULL knowledge base of all articles.
    """
    assert_human_only(human_queries, split_name="held_out_human_eval")
    if not 0.0 < held_out_ratio < 1.0:
        raise ValueError(f"held_out_ratio must be in (0, 1), got {held_out_ratio}.")

    articles_by_id = {a.article_id: a for a in articles}
    human_covered_ids = sorted(
        {aid for q in human_queries for aid in q.relevant_article_ids if aid in articles_by_id}
    )

    by_lang: dict[str, list[str]] = defaultdict(list)
    for aid in human_covered_ids:
        by_lang[articles_by_id[aid].language].append(aid)

    rng = random.Random(seed)
    held_out_ids: set[str] = set()
    for lang in sorted(by_lang.keys()):
        ids = list(by_lang[lang])
        rng.shuffle(ids)
        count = max(1, int(round(len(ids) * held_out_ratio))) if len(ids) >= 2 else 0
        held_out_ids.update(ids[:count])

    # Training queries must NOT touch any held-out article.
    filtered_train = [
        q for q in train_queries if not any(aid in held_out_ids for aid in q.relevant_article_ids)
    ]
    # Evaluation queries are human queries whose target is a held-out article.
    unseen_eval = [
        q for q in human_queries if any(aid in held_out_ids for aid in q.relevant_article_ids)
    ]

    return {
        "held_out_article_ids": sorted(held_out_ids),
        "train_queries": filtered_train,
        "unseen_eval_queries": unseen_eval,
    }
