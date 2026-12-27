"""Evaluate a pretrained or fine-tuned dense bi-encoder on dev or test.

Usage:
    # Pretrained zero-shot baseline (e5_base, e5_large, or bge_m3 from config)
    python scripts/run_dense.py --model-preset e5_base --split dev

    # Fine-tuned checkpoint saved by scripts/train_biencoder.py
    python scripts/run_dense.py --checkpoint checkpoints/e5_base_seed42 --run-name e5_ft_seed42 --split dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import build_evaluation_records, load_articles, load_queries
from darija_retrieval.dense import DenseBiEncoder, DenseModelSpec, rank_by_cosine_similarity
from darija_retrieval.metrics import evaluate_predictions
from darija_retrieval.splits import assert_human_only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate dense bi-encoder retrieval.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Evaluation split.")
    parser.add_argument("--model-preset", default="", help="Preset name from config (e.g. e5_base, e5_large, bge_m3).")
    parser.add_argument("--checkpoint", default="", help="Local fine-tuned checkpoint directory.")
    parser.add_argument("--run-name", default="", help="Name for the saved result JSON.")
    parser.add_argument("--query-prefix", default="query: ", help="Query prefix when using --checkpoint.")
    parser.add_argument("--passage-prefix", default="passage: ", help="Passage prefix when using --checkpoint.")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean", help="Pooling when using --checkpoint.")
    parser.add_argument("--batch-size", type=int, default=32, help="Encoding batch size.")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    return parser.parse_args()


def _resolve_model_spec(args: argparse.Namespace, cfg: dict) -> tuple[str, DenseModelSpec]:
    if args.model_preset:
        for entry in cfg["dense"]["pretrained_models"]:
            if entry["name"] == args.model_preset:
                spec = DenseModelSpec(
                    model_id=entry["model_id"],
                    query_prefix=entry["query_prefix"],
                    passage_prefix=entry["passage_prefix"],
                    pooling=entry["pooling"],
                    max_length=int(entry["max_length"]),
                )
                return args.run_name or f"pretrained_{entry['name']}", spec
        raise ValueError(f"Unknown --model-preset: {args.model_preset}")

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        spec = DenseModelSpec(
            model_id=str(ckpt_path),
            query_prefix=args.query_prefix,
            passage_prefix=args.passage_prefix,
            pooling=args.pooling,
            max_length=512,
        )
        return args.run_name or ckpt_path.name, spec

    raise ValueError("Specify either --model-preset or --checkpoint.")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    eval_cfg = cfg["evaluation"]

    run_name, spec = _resolve_model_spec(args, cfg)

    articles = load_articles(paths["corpus_file"])
    article_ids = [a.article_id for a in articles]

    query_file = paths["dev_queries_file"] if args.split == "dev" else paths["test_queries_file"]
    queries = load_queries(query_file, valid_article_ids=set(article_ids))
    assert_human_only(queries, split_name=args.split)

    encoder = DenseBiEncoder(
        spec=spec,
        precision=args.precision,
        normalize_arabic=bool(cfg["preprocessing"]["normalize_arabic"]),
    )
    print(f"Loaded {spec.model_id} on {encoder.device} ({encoder.dtype})")

    passage_embs = encoder.encode_passages([a.full_text() for a in articles], batch_size=args.batch_size)
    query_embs = encoder.encode_queries([q.query for q in queries], batch_size=args.batch_size)

    ranked_lists = rank_by_cosine_similarity(
        query_embeddings=query_embs,
        passage_embeddings=passage_embs,
        article_ids=article_ids,
        top_k=int(cfg["dense"]["top_k"]),
    )
    rankings_with_scores = {q.query_id: ranked for q, ranked in zip(queries, ranked_lists)}
    rankings_ids_only = {qid: [aid for aid, _ in items] for qid, items in rankings_with_scores.items()}

    records = build_evaluation_records(queries, articles)
    report = evaluate_predictions(
        records=records,
        rankings_by_query_id=rankings_ids_only,
        ks=tuple(eval_cfg["ks"]),
        bootstrap_samples=int(eval_cfg["bootstrap_samples"]),
        confidence_level=float(eval_cfg["confidence_level"]),
        seed=int(cfg["project"]["seed"]),
    )

    results_dir = Path(paths["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{run_name}_{args.split}.json"

    payload = {
        "system_name": run_name,
        "split": args.split,
        "model_spec": {
            "model_id": spec.model_id,
            "query_prefix": spec.query_prefix,
            "passage_prefix": spec.passage_prefix,
            "pooling": spec.pooling,
            "max_length": spec.max_length,
        },
        "evaluation": report,
        "rankings": rankings_with_scores,
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    overall = report["overall"]
    print(
        f"[{run_name} | {args.split}] "
        f"nDCG@10={overall['ndcg@10']['mean']:.4f} "
        f"[{overall['ndcg@10']['ci_low']:.4f}, {overall['ndcg@10']['ci_high']:.4f}] | "
        f"Hit@3={overall['hit@3']['mean']:.4f} | "
        f"MRR={overall['mrr']['mean']:.4f} | "
        f"Recall@10={overall['recall@10']['mean']:.4f}"
    )
    print(f"Saved results -> {out_file}")


if __name__ == "__main__":
    main()
