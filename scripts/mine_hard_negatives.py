"""Mine filtered hard negatives from a pretrained bi-encoder for training queries.

Also exports a random sample of (query, positive, hard_negative) triples to CSV
for manual false-negative inspection (Proposal Section 4c & Risk 3).

Usage:
    python scripts/mine_hard_negatives.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles, load_queries, write_jsonl
from darija_retrieval.dense import DenseBiEncoder, DenseModelSpec, rank_by_cosine_similarity
from darija_retrieval.hard_negatives import export_manual_review_csv, mine_hard_negatives


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine hard negatives using pretrained bi-encoder.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--batch-size", type=int, default=32, help="Encoding batch size.")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    hn_cfg = cfg["hard_negatives"]

    articles = load_articles(paths["corpus_file"])
    article_ids = [a.article_id for a in articles]
    train_queries = load_queries(paths["train_queries_file"], valid_article_ids=set(article_ids))

    miner_id = hn_cfg["miner_model_id"]
    is_e5 = "e5" in miner_id.lower()
    spec = DenseModelSpec(
        model_id=miner_id,
        query_prefix="query: " if is_e5 else "",
        passage_prefix="passage: " if is_e5 else "",
        pooling="mean" if is_e5 else "cls",
        max_length=512,
    )
    encoder = DenseBiEncoder(
        spec=spec,
        precision=args.precision,
        normalize_arabic=bool(cfg["preprocessing"]["normalize_arabic"]),
    )
    print(f"Mining hard negatives with {miner_id} on {encoder.device} ({encoder.dtype})")

    passage_embs = encoder.encode_passages([a.full_text() for a in articles], batch_size=args.batch_size)
    query_embs = encoder.encode_queries([q.query for q in train_queries], batch_size=args.batch_size)

    ranked_lists = rank_by_cosine_similarity(
        query_embeddings=query_embs,
        passage_embeddings=passage_embs,
        article_ids=article_ids,
        top_k=int(hn_cfg["top_k_candidates"]),
    )
    rankings_by_qid = {q.query_id: ranked for q, ranked in zip(train_queries, ranked_lists)}

    records = mine_hard_negatives(
        train_queries=train_queries,
        articles=articles,
        rankings_by_query_id=rankings_by_qid,
        passage_embeddings=passage_embs,
        num_negatives=int(hn_cfg["num_negatives_per_query"]),
        max_embedding_similarity_to_positive=float(hn_cfg["max_similarity_to_positive"]),
    )

    out_jsonl = Path(paths["hard_negatives_file"])
    write_jsonl(out_jsonl, [rec.to_dict() for rec in records])

    review_csv = Path(paths["results_dir"]) / "manual_check_hard_negatives.csv"
    export_manual_review_csv(
        hard_negative_records=records,
        articles=articles,
        output_csv=review_csv,
        sample_size=int(hn_cfg["manual_review_sample_size"]),
        seed=int(cfg["project"]["seed"]),
    )

    total_negs = sum(len(rec.hard_negative_ids) for rec in records)
    total_filtered = sum(rec.max_pos_sim_filtered for rec in records)
    print(f"Mined {total_negs} hard negatives across {len(records)} training queries.")
    print(f"Filtered out {total_filtered} near-duplicate candidates to prevent false negatives.")
    print(f"Saved hard negatives -> {out_jsonl}")
    print(f"Saved manual review sample -> {review_csv}")


if __name__ == "__main__":
    main()
