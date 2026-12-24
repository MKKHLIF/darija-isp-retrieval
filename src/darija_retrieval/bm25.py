"""From-scratch Okapi BM25 implementation for lexical retrieval.

Built directly with Python and NumPy (and unit-tested against `rank_bm25.BM25Okapi`
to verify mathematical equivalence).

Formula for query Q and document d:
    score(Q, d) = sum_{t in Q} IDF(t) * (tf(t, d) * (k1 + 1))
                                       / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

where:
    - tf(t, d) is the count of term t in document d
    - |d| is the token length of document d, and avgdl is the mean length
    - k1 controls term-frequency saturation (default 1.5)
    - b controls document-length normalization (default 0.75)
    - IDF(t) follows Robertson-Sparck Jones with epsilon floor (matching rank_bm25)
      so very common terms never receive negative weights.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from darija_retrieval.text import tokenize_for_bm25
from darija_retrieval.transliteration import expand_query_with_transliteration, transliterate_text


class OkapiBM25:
    """Clean, transparent Okapi BM25 index backed by an inverted index."""

    def __init__(
        self,
        corpus_tokens: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be non-negative, got {k1}.")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be between 0 and 1, got {b}.")

        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)

        self.num_docs = len(corpus_tokens)
        self.doc_lengths = np.array([len(doc) for doc in corpus_tokens], dtype=np.float64)
        self.avg_doc_length = float(self.doc_lengths.mean()) if self.num_docs > 0 else 0.0

        # Inverted index: term -> list of (document_index, term_frequency).
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_freqs: Counter[str] = Counter()

        for doc_idx, tokens in enumerate(corpus_tokens):
            term_counts = Counter(tokens)
            for term, count in term_counts.items():
                self.postings[term].append((doc_idx, count))
                doc_freqs[term] += 1

        self.idf = self._compute_idf(doc_freqs)

    def _compute_idf(self, doc_freqs: Counter[str]) -> dict[str, float]:
        """Compute Robertson-Sparck Jones IDF with an epsilon floor for frequent terms."""
        if self.num_docs == 0:
            return {}

        raw_idf: dict[str, float] = {}
        negative_terms: list[str] = []
        idf_sum = 0.0

        for term, df in doc_freqs.items():
            score = math.log((self.num_docs - df + 0.5) / (df + 0.5))
            raw_idf[term] = score
            idf_sum += score
            if score < 0.0:
                negative_terms.append(term)

        average_idf = idf_sum / len(doc_freqs) if doc_freqs else 0.0
        floor_value = self.epsilon * average_idf
        for term in negative_terms:
            raw_idf[term] = floor_value

        return raw_idf

    def score_all(self, query_tokens: Sequence[str]) -> np.ndarray:
        """Compute BM25 scores for every document in the corpus."""
        scores = np.zeros(self.num_docs, dtype=np.float64)
        if self.num_docs == 0 or not query_tokens or self.avg_doc_length == 0.0:
            return scores

        for term in query_tokens:
            term_idf = self.idf.get(term)
            if term_idf is None:
                continue

            for doc_idx, tf in self.postings[term]:
                length_norm = 1.0 - self.b + self.b * (self.doc_lengths[doc_idx] / self.avg_doc_length)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * length_norm
                scores[doc_idx] += term_idf * (numerator / denominator)

        return scores


@dataclass
class BM25SearchResult:
    """Single ranked document returned by BM25Retriever."""

    article_id: str
    score: float


class BM25Retriever:
    """End-to-end BM25 retriever with optional Arabizi transliteration."""

    def __init__(
        self,
        article_ids: Sequence[str],
        article_texts: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
        query_mode: str = "raw",
        transliteration_mode: str = "arabizi_only",
        tokenizer: Callable[[str], list[str]] = tokenize_for_bm25,
    ) -> None:
        if len(article_ids) != len(article_texts):
            raise ValueError("article_ids and article_texts must have the same length.")
        if query_mode not in {"raw", "transliterate", "expand"}:
            raise ValueError(f"Unsupported query_mode: {query_mode!r}")

        self.article_ids = list(article_ids)
        self.query_mode = query_mode
        self.transliteration_mode = transliteration_mode
        self.tokenizer = tokenizer

        tokenized_corpus = [self.tokenizer(text) for text in article_texts]
        self.index = OkapiBM25(tokenized_corpus, k1=k1, b=b)

    def prepare_query(self, query: str) -> str:
        """Transform a query according to the configured lexical strategy."""
        if self.query_mode == "raw":
            return query
        if self.query_mode == "transliterate":
            return transliterate_text(query, mode=self.transliteration_mode)
        return expand_query_with_transliteration(query, mode=self.transliteration_mode)

    def search(self, query: str, top_k: int = 10) -> list[BM25SearchResult]:
        """Rank corpus articles for a single query and return the top-k results."""
        if not self.article_ids or top_k <= 0:
            return []

        processed_query = self.prepare_query(query)
        query_tokens = self.tokenizer(processed_query)
        scores = self.index.score_all(query_tokens)

        # Deterministic tie-breaking: highest score first, then original corpus order.
        limit = min(top_k, len(self.article_ids))
        ranked_indices = np.argsort(-scores, kind="mergesort")[:limit]

        return [
            BM25SearchResult(article_id=self.article_ids[idx], score=float(scores[idx]))
            for idx in ranked_indices
        ]

    def search_batch(
        self,
        queries: Sequence[str],
        top_k: int = 10,
    ) -> list[list[tuple[str, float]]]:
        """Search a list of queries and return (article_id, score) rankings."""
        rankings: list[list[tuple[str, float]]] = []
        for query in queries:
            hits = self.search(query, top_k=top_k)
            rankings.append([(hit.article_id, hit.score) for hit in hits])
        return rankings
