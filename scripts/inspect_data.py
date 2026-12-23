"""Inspect corpus/query EDA statistics and audit train/eval data leakage.

Usage:
    python scripts/inspect_data.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles, load_queries, summarize_corpus, summarize_queries
from darija_retrieval.splits import assert_human_only, find_near_duplicate_queries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA and leakage checks on project datasets.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--output", default="", help="Optional path to save the JSON audit report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]

    corpus_path = Path(paths["corpus_file"])
    articles = load_articles(corpus_path)
    article_ids = {article.article_id for article in articles}

    report: dict[str, object] = {
        "corpus_summary": summarize_corpus(articles),
        "splits": {},
        "leakage_audit": {},
    }

    loaded_splits = {}
    for split_key, label in [
        ("train_queries_file", "train"),
        ("dev_queries_file", "dev"),
        ("test_queries_file", "test"),
    ]:
        split_path = Path(paths[split_key])
        if not split_path.exists():
            print(f"[info] Split '{label}' not found yet at {split_path}; skipping.")
            continue

        queries = load_queries(split_path, valid_article_ids=article_ids)
        if label in {"dev", "test"}:
            assert_human_only(queries, split_name=label)

        loaded_splits[label] = queries
        report["splits"][label] = summarize_queries(queries, articles)  # type: ignore[index]

    threshold = float(cfg["evaluation"]["near_duplicate_threshold"])
    if "train" in loaded_splits:
        for eval_name in ("dev", "test"):
            if eval_name not in loaded_splits:
                continue
            matches = find_near_duplicate_queries(
                train_queries=loaded_splits["train"],
                eval_queries=loaded_splits[eval_name],
                similarity_threshold=threshold,
            )
            report["leakage_audit"][f"train_vs_{eval_name}"] = {  # type: ignore[index]
                "threshold": threshold,
                "num_flagged_pairs": len(matches),
                "examples": [
                    {
                        "train_query_id": m.train_query_id,
                        "eval_query_id": m.eval_query_id,
                        "train_query": m.train_query,
                        "eval_query": m.eval_query,
                        "similarity": round(m.similarity, 4),
                        "match_type": m.match_type,
                    }
                    for m in matches[:10]
                ],
            }

    formatted = json.dumps(report, indent=2, ensure_ascii=False)
    print(formatted)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted, encoding="utf-8")
        print(f"\nSaved audit report to {out_path}")


if __name__ == "__main__":
    main()
