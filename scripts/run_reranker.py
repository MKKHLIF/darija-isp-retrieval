"""Rerank top-k stage-1 retrieval results with a pretrained multilingual cross-encoder.

Usage:
    python scripts/run_reranker.py --stage1-results results/e5_ft_seed42_dev.json --split dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from darija_retrieval.config import load_config
from darija_retrieval.data import build_evaluation_records, load_articles, load_queries
from darija_retrieval.metrics import evaluate_predictions
from darija_retrieval.reranker import CrossEncoderReranker
from darija_retrieval.splits import assert_human_only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerank stage-1 retrieval results with BGE cross-encoder.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--stage1-results", required=True, help="Path to stage-1 JSON output.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Evaluation split.")
    parser.add_argument("--top-k", type=int, default=0, help="Override top-k candidates to rerank.")
    parser.add_argument("--batch-size", type=int, default=0, help="Override cross-encoder batch size.")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    rr_cfg = cfg["reranker"]
    eval_cfg = cfg["evaluation"]

    stage1_path = Path(args.stage1_results)
    stage1_data = json.loads(stage1_path.read_text(encoding="utf-8"))
    stage1_rankings: dict[str, list[list[object]]] = stage1_data["rankings"]

    articles = load_articles(paths["corpus_file"])
    article_texts = {a.article_id: a.full_text() for a in articles}

    query_file = paths["dev_queries_file"] if args.split == "dev" else paths["test_queries_file"]
    queries = load_queries(query_file, valid_article_ids=set(article_texts.keys()))
    assert_human_only(queries, split_name=args.split)

    reranker = CrossEncoderReranker(
        model_id=rr_cfg["model_id"],
        max_length=int(rr_cfg["max_length"]),
        precision=args.precision,
        normalize_arabic=bool(cfg["preprocessing"]["normalize_arabic"]),
    )
    print(f"Loaded reranker {rr_cfg['model_id']} on {reranker.device} ({reranker.dtype})")

    top_k = args.top_k or int(rr_cfg["top_k_candidates"])
    batch_size = args.batch_size or int(rr_cfg["batch_size"])

    reranked_with_scores: dict[str, list[tuple[str, float]]] = {}
    for item in tqdm(queries, desc="Reranking queries"):
        raw_cands = stage1_rankings.get(item.query_id, [])
        candidates = [(str(aid), float(score)) for aid, score in raw_cands]
        reranked_with_scores[item.query_id] = reranker.rerank(
            query=item.query,
            candidates=candidates,
            article_texts_by_id=article_texts,
            top_k=top_k,
            batch_size=batch_size,
        )

    rankings_ids_only = {
        qid: [aid for aid, _ in items] for qid, items in reranked_with_scores.items()
    }
    records = build_evaluation_records(queries, articles)
    report = evaluate_predictions(
        records=records,
        rankings_by_query_id=rankings_ids_only,
        ks=tuple(eval_cfg["ks"]),
        bootstrap_samples=int(eval_cfg["bootstrap_samples"]),
        confidence_level=float(eval_cfg["confidence_level"]),
        seed=int(cfg["project"]["seed"]),
    )

    system_name = f"{stage1_data['system_name']}_reranked"
    out_file = Path(paths["results_dir"]) / f"{system_name}_{args.split}.json"
    payload = {
        "system_name": system_name,
        "split": args.split,
        "stage1_source": str(stage1_path),
        "reranker_model_id": rr_cfg["model_id"],
        "top_k_reranked": top_k,
        "evaluation": report,
        "rankings": reranked_with_scores,
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    overall = report["overall"]
    print(
        f"[{system_name} | {args.split}] "
        f"nDCG@10={overall['ndcg@10']['mean']:.4f} "
        f"[{overall['ndcg@10']['ci_low']:.4f}, {overall['ndcg@10']['ci_high']:.4f}] | "
        f"Hit@3={overall['hit@3']['mean']:.4f} | "
        f"MRR={overall['mrr']['mean']:.4f} | "
        f"Recall@10={overall['recall@10']['mean']:.4f}"
    )
    print(f"Saved reranked results -> {out_file}")


if __name__ == "__main__":
    main()
