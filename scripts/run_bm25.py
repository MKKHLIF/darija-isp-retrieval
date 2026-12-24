"""Evaluate custom Okapi BM25 baselines (raw, transliterated, expanded).

Usage:
    python scripts/run_bm25.py --config configs/default.yaml --split dev
    python scripts/run_bm25.py --config configs/default.yaml --split test --modes raw transliterate expand
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from darija_retrieval.bm25 import BM25Retriever
from darija_retrieval.config import load_config
from darija_retrieval.data import build_evaluation_records, load_articles, load_queries
from darija_retrieval.metrics import evaluate_predictions
from darija_retrieval.splits import assert_human_only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run custom BM25 retrieval baselines.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Evaluation split.")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["raw", "transliterate", "expand"],
        default=["raw", "transliterate", "expand"],
        help="BM25 query modes to evaluate.",
    )
    parser.add_argument(
        "--transliteration-mode",
        choices=["arabizi_only", "all_latin"],
        default="arabizi_only",
        help="Transliteration strategy for non-raw modes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    bm25_cfg = cfg["bm25"]
    eval_cfg = cfg["evaluation"]

    articles = load_articles(paths["corpus_file"])
    article_ids = [a.article_id for a in articles]
    article_texts = [a.full_text() for a in articles]

    query_file = paths["dev_queries_file"] if args.split == "dev" else paths["test_queries_file"]
    queries = load_queries(query_file, valid_article_ids=set(article_ids))
    assert_human_only(queries, split_name=args.split)

    records = build_evaluation_records(queries, articles)
    results_dir = Path(paths["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nBM25 evaluation on '{args.split}' ({len(queries)} queries, {len(articles)} articles)")
    print("-" * 78)
    print(f"{'System':<24} {'nDCG@10':>10} {'Hit@3':>10} {'MRR':>10} {'Recall@10':>10}")
    print("-" * 78)

    for mode in args.modes:
        retriever = BM25Retriever(
            article_ids=article_ids,
            article_texts=article_texts,
            k1=float(bm25_cfg["k1"]),
            b=float(bm25_cfg["b"]),
            query_mode=mode,
            transliteration_mode=args.transliteration_mode,
        )
        ranked_lists = retriever.search_batch(
            [q.query for q in queries],
            top_k=int(bm25_cfg["top_k"]),
        )
        rankings_with_scores = {
            q.query_id: ranked for q, ranked in zip(queries, ranked_lists)
        }
        rankings_ids_only = {
            qid: [aid for aid, _ in items] for qid, items in rankings_with_scores.items()
        }

        report = evaluate_predictions(
            records=records,
            rankings_by_query_id=rankings_ids_only,
            ks=tuple(eval_cfg["ks"]),
            bootstrap_samples=int(eval_cfg["bootstrap_samples"]),
            confidence_level=float(eval_cfg["confidence_level"]),
            seed=int(cfg["project"]["seed"]),
        )

        system_name = f"bm25_{mode}"
        payload = {
            "system_name": system_name,
            "split": args.split,
            "config": {
                "k1": bm25_cfg["k1"],
                "b": bm25_cfg["b"],
                "query_mode": mode,
                "transliteration_mode": args.transliteration_mode,
            },
            "evaluation": report,
            "rankings": rankings_with_scores,
        }

        out_file = results_dir / f"{system_name}_{args.split}.json"
        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        overall = report["overall"]
        print(
            f"{system_name:<24} "
            f"{overall['ndcg@10']['mean']:>10.4f} "
            f"{overall['hit@3']['mean']:>10.4f} "
            f"{overall['mrr']['mean']:>10.4f} "
            f"{overall['recall@10']['mean']:>10.4f}"
        )


if __name__ == "__main__":
    main()
