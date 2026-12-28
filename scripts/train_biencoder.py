"""Train a multilingual bi-encoder with our custom PyTorch contrastive loop.

Automatically filters any near-duplicate leakage between training queries and
human dev/test queries before training starts.

Usage:
    # Standard run with mined hard negatives (Colab Pro A100/L4)
    python scripts/train_biencoder.py --seed 42 --output-dir checkpoints/e5_base_hn_seed42

    # Ablation: in-batch negatives only (no mined hard negatives)
    python scripts/train_biencoder.py --seed 42 --no-hard-negatives --output-dir checkpoints/e5_base_inbatch_seed42

    # Extension: larger backbone with LoRA
    python scripts/train_biencoder.py --model-id BAAI/bge-m3 --pooling cls --query-prefix "" --passage-prefix "" --use-lora --output-dir checkpoints/bge_m3_lora_seed42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles, load_queries, read_jsonl
from darija_retrieval.splits import (
    assert_human_only,
    create_held_out_article_split,
    filter_leaking_train_queries,
)
from darija_retrieval.train_biencoder import ContrastiveTrainConfig, train_contrastive_biencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a bi-encoder with InfoNCE contrastive loss.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", required=True, help="Directory where the best checkpoint is saved.")
    parser.add_argument("--model-id", default="", help="Override Hugging Face model ID from config.")
    parser.add_argument("--query-prefix", default=None, help="Override query prefix.")
    parser.add_argument("--passage-prefix", default=None, help="Override passage prefix.")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="", help="Override pooling.")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size.")
    parser.add_argument("--grad-accum", type=int, default=0, help="Override gradient accumulation steps.")
    parser.add_argument("--epochs", type=int, default=0, help="Override epoch count.")
    parser.add_argument("--lr", type=float, default=0.0, help="Override learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--no-hard-negatives", action="store_true", help="Ablation: disable mined hard negatives.")
    parser.add_argument("--use-lora", action="store_true", help="Fine-tune with LoRA adapters.")
    parser.add_argument(
        "--held-out-articles",
        action="store_true",
        help="Secondary check: exclude a stratified slice of articles from training queries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    tr_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    articles = load_articles(paths["corpus_file"])
    valid_ids = {a.article_id for a in articles}

    train_queries = load_queries(paths["train_queries_file"], valid_article_ids=valid_ids)
    dev_queries = load_queries(paths["dev_queries_file"], valid_article_ids=valid_ids)
    assert_human_only(dev_queries, split_name="dev")

    # Audit and filter leakage against dev (and test if present) WITHOUT ever touching test metrics.
    eval_guard_pool = list(dev_queries)
    test_path = Path(paths["test_queries_file"])
    if test_path.exists():
        test_queries = load_queries(test_path, valid_article_ids=valid_ids)
        assert_human_only(test_queries, split_name="test")
        eval_guard_pool.extend(test_queries)

    clean_train, dropped_leaks = filter_leaking_train_queries(
        train_queries=train_queries,
        eval_queries=eval_guard_pool,
        similarity_threshold=float(eval_cfg["near_duplicate_threshold"]),
    )
    if dropped_leaks:
        print(f"[leakage guard] Removed {len(dropped_leaks)} near-duplicate training queries.")

    # Optional secondary check: hold out unseen articles from training.
    if args.held_out_articles:
        split_bundle = create_held_out_article_split(
            articles=articles,
            train_queries=clean_train,
            human_queries=dev_queries,
            held_out_ratio=float(eval_cfg["held_out_article_ratio"]),
            seed=args.seed,
        )
        clean_train = split_bundle["train_queries"]  # type: ignore[assignment]
        dev_queries = split_bundle["unseen_eval_queries"]  # type: ignore[assignment]
        held_out_path = Path(args.output_dir) / "held_out_article_ids.json"
        held_out_path.parent.mkdir(parents=True, exist_ok=True)
        held_out_path.write_text(
            json.dumps(split_bundle["held_out_article_ids"], indent=2),
            encoding="utf-8",
        )
        print(
            f"[held-out check] Excluded {len(split_bundle['held_out_article_ids'])} articles; "
            f"training on {len(clean_train)} queries, validating on {len(dev_queries)} unseen-article queries."
        )

    use_hard_negatives = bool(tr_cfg["use_hard_negatives"]) and not args.no_hard_negatives
    hard_neg_map: dict[str, list[str]] = {}
    hn_path = Path(paths["hard_negatives_file"])
    if use_hard_negatives and hn_path.exists():
        for row in read_jsonl(hn_path):
            hard_neg_map[str(row["query_id"])] = [str(x) for x in row.get("hard_negative_ids", [])]
    elif use_hard_negatives:
        print(f"[warning] Hard negatives file {hn_path} not found; falling back to in-batch negatives.")
        use_hard_negatives = False

    train_config = ContrastiveTrainConfig(
        model_id=args.model_id or tr_cfg["model_id"],
        query_prefix=tr_cfg["query_prefix"] if args.query_prefix is None else args.query_prefix,
        passage_prefix=tr_cfg["passage_prefix"] if args.passage_prefix is None else args.passage_prefix,
        pooling=args.pooling or tr_cfg["pooling"],
        max_query_length=int(tr_cfg["max_query_length"]),
        max_passage_length=int(tr_cfg["max_passage_length"]),
        batch_size=args.batch_size or int(tr_cfg["batch_size"]),
        gradient_accumulation_steps=args.grad_accum or int(tr_cfg["gradient_accumulation_steps"]),
        epochs=args.epochs or int(tr_cfg["epochs"]),
        learning_rate=args.lr or float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        warmup_ratio=float(tr_cfg["warmup_ratio"]),
        temperature=float(tr_cfg["temperature"]),
        max_grad_norm=float(tr_cfg["max_grad_norm"]),
        num_hard_negatives=int(tr_cfg["num_hard_negatives"]),
        use_hard_negatives=use_hard_negatives,
        use_lora=args.use_lora,
        precision=args.precision,
        normalize_arabic=bool(cfg["preprocessing"]["normalize_arabic"]),
        seed=args.seed,
    )

    summary = train_contrastive_biencoder(
        train_queries=clean_train,
        dev_queries=dev_queries,
        articles=articles,
        output_dir=args.output_dir,
        cfg=train_config,
        hard_negatives_by_query_id=hard_neg_map,
    )

    print(
        f"Training complete (seed={args.seed}, best_epoch={summary['best_epoch']}, "
        f"best_dev_ndcg@10={summary['best_dev_ndcg@10']:.4f}) -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
