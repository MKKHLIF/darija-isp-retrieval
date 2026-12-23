"""Data models, JSONL I/O, validation, and exploratory statistics.

All corpus articles and queries follow simple, human-readable JSONL schemas so
that every dataset can be inspected with a text editor and verified easily.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from darija_retrieval.metrics import EvaluationRecord
from darija_retrieval.text import clean_whitespace, tokenize_for_bm25

VALID_LANGUAGES = frozenset({"fr", "ar"})
VALID_QUERY_SCRIPTS = frozenset({"arabizi", "arabic", "mixed"})
VALID_QUERY_ORIGINS = frozenset({"human", "llm_synthetic"})


@dataclass(frozen=True)
class Article:
    """One cleaned FAQ or help article in the ISP knowledge base."""

    article_id: str
    title: str
    text: str
    language: str
    source: str
    url: str
    category: str = "general"
    fetched_at: str = ""

    def __post_init__(self) -> None:
        if not self.article_id.strip():
            raise ValueError("Article article_id cannot be empty.")
        if self.language not in VALID_LANGUAGES:
            raise ValueError(
                f"Article {self.article_id}: language must be one of {sorted(VALID_LANGUAGES)}, "
                f"got {self.language!r}."
            )
        if not (self.title.strip() or self.text.strip()):
            raise ValueError(f"Article {self.article_id} has both empty title and empty text.")

    def full_text(self) -> str:
        """Combine title and body into a single searchable passage."""
        title = clean_whitespace(self.title)
        body = clean_whitespace(self.text)
        if title and body:
            return f"{title}\n{body}"
        return title or body

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Article:
        return cls(
            article_id=str(raw["article_id"]),
            title=str(raw.get("title", "")),
            text=str(raw.get("text", "")),
            language=str(raw["language"]).lower(),
            source=str(raw.get("source", "unknown")),
            url=str(raw.get("url", "")),
            category=str(raw.get("category", "general")),
            fetched_at=str(raw.get("fetched_at", "")),
        )


@dataclass(frozen=True)
class QueryExample:
    """One labeled search query (human-written or LLM-generated for training)."""

    query_id: str
    query: str
    relevant_article_ids: tuple[str, ...]
    query_script: str
    origin: str = "human"
    writer_id: str = "anonymous"
    generation_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.query_id.strip():
            raise ValueError("QueryExample query_id cannot be empty.")
        if not self.query.strip():
            raise ValueError(f"Query {self.query_id}: query text cannot be empty.")
        if not self.relevant_article_ids:
            raise ValueError(f"Query {self.query_id}: must reference at least one relevant article.")
        if self.query_script not in VALID_QUERY_SCRIPTS:
            raise ValueError(
                f"Query {self.query_id}: query_script must be one of {sorted(VALID_QUERY_SCRIPTS)}, "
                f"got {self.query_script!r}."
            )
        if self.origin not in VALID_QUERY_ORIGINS:
            raise ValueError(
                f"Query {self.query_id}: origin must be one of {sorted(VALID_QUERY_ORIGINS)}, "
                f"got {self.origin!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["relevant_article_ids"] = list(self.relevant_article_ids)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> QueryExample:
        rel_ids = raw.get("relevant_article_ids")
        if rel_ids is None and "article_id" in raw:
            rel_ids = [raw["article_id"]]
        if not rel_ids:
            raise ValueError(f"Query record {raw.get('query_id')} is missing relevant_article_ids.")

        return cls(
            query_id=str(raw["query_id"]),
            query=str(raw["query"]),
            relevant_article_ids=tuple(str(x) for x in rel_ids),
            query_script=str(raw["query_script"]).lower(),
            origin=str(raw.get("origin", "human")).lower(),
            writer_id=str(raw.get("writer_id", "anonymous")),
            generation_metadata=dict(raw.get("generation_metadata") or {}),
        )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file, ignoring blank lines."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {file_path}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a sequence of dictionaries to a UTF-8 JSONL file (keeps Arabic readable)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_articles(path: str | Path) -> list[Article]:
    """Load and validate corpus articles, rejecting duplicate article IDs."""
    articles = [Article.from_dict(row) for row in read_jsonl(path)]
    seen: set[str] = set()
    for article in articles:
        if article.article_id in seen:
            raise ValueError(f"Duplicate article_id found in {path}: {article.article_id}")
        seen.add(article.article_id)
    return articles


def save_articles(path: str | Path, articles: Sequence[Article]) -> None:
    write_jsonl(path, [article.to_dict() for article in articles])


def load_queries(
    path: str | Path,
    valid_article_ids: set[str] | None = None,
) -> list[QueryExample]:
    """Load and validate queries, optionally checking that every target article exists."""
    queries = [QueryExample.from_dict(row) for row in read_jsonl(path)]
    seen: set[str] = set()
    for item in queries:
        if item.query_id in seen:
            raise ValueError(f"Duplicate query_id found in {path}: {item.query_id}")
        seen.add(item.query_id)
        if valid_article_ids is not None:
            missing = [aid for aid in item.relevant_article_ids if aid not in valid_article_ids]
            if missing:
                raise ValueError(
                    f"Query {item.query_id} points to unknown article_id(s): {missing}"
                )
    return queries


def save_queries(path: str | Path, queries: Sequence[QueryExample]) -> None:
    write_jsonl(path, [query.to_dict() for query in queries])


def resolve_target_language(
    relevant_article_ids: Sequence[str],
    articles_by_id: Mapping[str, Article],
) -> str:
    """Determine the language of a query's target article(s) ('fr', 'ar', or 'mixed')."""
    languages = {
        articles_by_id[aid].language
        for aid in relevant_article_ids
        if aid in articles_by_id
    }
    if not languages:
        return "unknown"
    if len(languages) == 1:
        return next(iter(languages))
    return "bilingual"


def build_evaluation_records(
    queries: Sequence[QueryExample],
    articles: Sequence[Article],
) -> list[EvaluationRecord]:
    """Build EvaluationRecord instances ready for `evaluate_predictions`."""
    articles_by_id = {article.article_id: article for article in articles}
    return [
        EvaluationRecord(
            query_id=query.query_id,
            relevant_article_ids=query.relevant_article_ids,
            query_script=query.query_script,
            doc_language=resolve_target_language(query.relevant_article_ids, articles_by_id),
        )
        for query in queries
    ]


def summarize_corpus(articles: Sequence[Article]) -> dict[str, Any]:
    """Compute exploratory statistics about the FAQ corpus for EDA reporting."""
    token_lengths = [len(tokenize_for_bm25(article.full_text())) for article in articles]
    char_lengths = [len(article.full_text()) for article in articles]

    def _length_stats(values: list[int]) -> dict[str, float]:
        if not values:
            return {"min": 0, "median": 0, "mean": 0, "p90": 0, "max": 0}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "p90": float(np.percentile(arr, 90)),
            "max": float(arr.max()),
        }

    return {
        "n_articles": len(articles),
        "by_language": dict(Counter(article.language for article in articles)),
        "by_source": dict(Counter(article.source for article in articles)),
        "by_category": dict(Counter(article.category for article in articles)),
        "token_length": _length_stats(token_lengths),
        "char_length": _length_stats(char_lengths),
    }


def summarize_queries(
    queries: Sequence[QueryExample],
    articles: Sequence[Article],
) -> dict[str, Any]:
    """Compute exploratory statistics about a query split."""
    articles_by_id = {article.article_id: article for article in articles}
    covered_articles = {
        aid for query in queries for aid in query.relevant_article_ids if aid in articles_by_id
    }
    token_lengths = [len(tokenize_for_bm25(query.query)) for query in queries]
    arr = np.asarray(token_lengths, dtype=np.float64) if token_lengths else np.array([0.0])

    return {
        "n_queries": len(queries),
        "unique_articles_covered": len(covered_articles),
        "total_articles_in_corpus": len(articles),
        "by_origin": dict(Counter(query.origin for query in queries)),
        "by_script": dict(Counter(query.query_script for query in queries)),
        "by_target_language": dict(
            Counter(
                resolve_target_language(query.relevant_article_ids, articles_by_id)
                for query in queries
            )
        ),
        "by_writer_count": len({query.writer_id for query in queries}),
        "token_length": {
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "max": float(arr.max()),
        },
    }
