"""Hard-negative mining with near-duplicate false-negative filtering.

Why hard negatives matter in contrastive retrieval:
- Random in-batch negatives are often easy to reject (e.g., billing vs. Wi-Fi setup).
- Hard negatives are articles ranked highly by the pretrained retriever that are
  NOT the target article — forcing the fine-tuned encoder to learn finer distinctions.

Why false-negative filtering is critical (proposal Section 4c & Risk 3):
- Two FAQ pages (e.g. from different ISPs or overlapping help topics) can be
  near-duplicates that both validly answer the query.
- Treating a near-duplicate as a hard negative hurts training. We therefore skip
  candidates whose embedding cosine similarity OR lexical Jaccard overlap with
  the positive article is above a conservative threshold, and export a random
  sample to CSV for manual verification.
"""

from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from darija_retrieval.data import Article, QueryExample
from darija_retrieval.text import tokenize_for_bm25


@dataclass(frozen=True)
class HardNegativeRecord:
    """Training query paired with its positive article and mined hard negatives."""

    query_id: str
    query: str
    positive_article_id: str
    hard_negative_ids: tuple[str, ...]
    candidate_scores: tuple[float, ...]
    max_pos_sim_filtered: int  # How many near-duplicate candidates were skipped.

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["hard_negative_ids"] = list(self.hard_negative_ids)
        payload["candidate_scores"] = list(self.candidate_scores)
        return payload


def _lexical_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def mine_hard_negatives(
    train_queries: Sequence[QueryExample],
    articles: Sequence[Article],
    rankings_by_query_id: Mapping[str, Sequence[tuple[str, float]]],
    passage_embeddings: np.ndarray | None = None,
    num_negatives: int = 4,
    max_embedding_similarity_to_positive: float = 0.88,
    max_lexical_jaccard_to_positive: float = 0.70,
) -> list[HardNegativeRecord]:
    """Select hard negatives from pretrained rankings while filtering near-duplicates.

    Args:
        train_queries: Training queries only (never dev or test!).
        articles: Full corpus of articles aligned with `passage_embeddings`.
        rankings_by_query_id: Pretrained model rankings: query_id -> [(article_id, score), ...].
        passage_embeddings: Optional L2-normalized embedding matrix of shape (n_articles, dim).
        num_negatives: Maximum number of hard negatives to keep per query.
        max_embedding_similarity_to_positive: Drop candidates too close in embedding space.
        max_lexical_jaccard_to_positive: Drop candidates too close lexically.
    """
    article_index = {article.article_id: idx for idx, article in enumerate(articles)}
    token_sets = {
        article.article_id: set(tokenize_for_bm25(article.full_text())) for article in articles
    }

    records: list[HardNegativeRecord] = []
    for item in train_queries:
        positive_set = set(item.relevant_article_ids)
        primary_pos_id = item.relevant_article_ids[0]
        pos_idx = article_index.get(primary_pos_id)
        pos_tokens = token_sets.get(primary_pos_id, set())

        candidates = rankings_by_query_id.get(item.query_id, [])
        chosen_ids: list[str] = []
        chosen_scores: list[float] = []
        filtered_count = 0

        for cand_id, score in candidates:
            if len(chosen_ids) >= num_negatives:
                break
            if cand_id in positive_set or cand_id not in article_index:
                continue

            # Filter 1: Semantic near-duplicate to the positive article.
            if passage_embeddings is not None and pos_idx is not None:
                cand_idx = article_index[cand_id]
                pos_cand_sim = float(passage_embeddings[pos_idx] @ passage_embeddings[cand_idx])
                if pos_cand_sim >= max_embedding_similarity_to_positive:
                    filtered_count += 1
                    continue

            # Filter 2: Lexical near-duplicate to the positive article.
            jaccard = _lexical_jaccard(pos_tokens, token_sets[cand_id])
            if jaccard >= max_lexical_jaccard_to_positive:
                filtered_count += 1
                continue

            chosen_ids.append(cand_id)
            chosen_scores.append(float(score))

        records.append(
            HardNegativeRecord(
                query_id=item.query_id,
                query=item.query,
                positive_article_id=primary_pos_id,
                hard_negative_ids=tuple(chosen_ids),
                candidate_scores=tuple(chosen_scores),
                max_pos_sim_filtered=filtered_count,
            )
        )

    return records


def export_manual_review_csv(
    hard_negative_records: Sequence[HardNegativeRecord],
    articles: Sequence[Article],
    output_csv: str | Path,
    sample_size: int = 50,
    seed: int = 42,
) -> Path:
    """Export a random sample of (query, positive, hard_negative) triples for human audit.

    The resulting CSV includes a blank `is_false_negative` column (0 or 1) and
    `notes` column so you can inspect a sample by hand and report the observed
    false-negative rate in the final paper.
    """
    articles_by_id = {article.article_id: article for article in articles}
    triples: list[dict[str, str]] = []

    for rec in hard_negative_records:
        pos_art = articles_by_id.get(rec.positive_article_id)
        if not pos_art:
            continue
        for neg_id, neg_score in zip(rec.hard_negative_ids, rec.candidate_scores):
            neg_art = articles_by_id.get(neg_id)
            if not neg_art:
                continue
            triples.append(
                {
                    "query_id": rec.query_id,
                    "query": rec.query,
                    "positive_article_id": pos_art.article_id,
                    "positive_title": pos_art.title,
                    "hard_negative_id": neg_art.article_id,
                    "hard_negative_title": neg_art.title,
                    "hard_negative_snippet": neg_art.text[:220],
                    "miner_score": f"{neg_score:.4f}",
                    "is_false_negative": "",
                    "notes": "",
                }
            )

    rng = random.Random(seed)
    sampled = rng.sample(triples, min(sample_size, len(triples)))

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "query",
        "positive_article_id",
        "positive_title",
        "hard_negative_id",
        "hard_negative_title",
        "hard_negative_snippet",
        "miner_score",
        "is_false_negative",
        "notes",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sampled)

    return out_path
