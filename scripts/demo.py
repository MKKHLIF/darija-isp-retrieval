"""Interactive live demo for the project defence (works locally on CPU or RTX 3050).

Supports BM25 (raw or transliterated) and any saved fine-tuned dense checkpoint,
displaying the top-k help articles along with script detection and transliteration.

Usage:
    python scripts/demo.py --mode bm25_transliterate
    python scripts/demo.py --mode dense --checkpoint checkpoints/e5_base_hn_seed42
"""

from __future__ import annotations

import argparse

from darija_retrieval.bm25 import BM25Retriever
from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles
from darija_retrieval.text import detect_query_script
from darija_retrieval.transliteration import transliterate_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Darija ISP Help Search Demo.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--mode",
        choices=["bm25_raw", "bm25_transliterate", "bm25_expand", "dense"],
        default="bm25_transliterate",
        help="Retriever backend to demonstrate.",
    )
    parser.add_argument("--checkpoint", default="", help="Checkpoint or HF model ID when --mode dense.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top articles to display.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    articles = load_articles(cfg["paths"]["corpus_file"])
    articles_by_id = {a.article_id: a for a in articles}
    article_ids = [a.article_id for a in articles]
    article_texts = [a.full_text() for a in articles]

    if args.mode.startswith("bm25_"):
        q_mode = args.mode.replace("bm25_", "")
        bm25 = BM25Retriever(article_ids=article_ids, article_texts=article_texts, query_mode=q_mode)

        def retrieve(query: str) -> list[tuple[str, float]]:
            return [(hit.article_id, hit.score) for hit in bm25.search(query, top_k=args.top_k)]

    else:
        from darija_retrieval.dense import DenseBiEncoder, DenseModelSpec, rank_by_cosine_similarity

        model_id = args.checkpoint or cfg["training"]["model_id"]
        is_e5 = "e5" in model_id.lower()
        spec = DenseModelSpec(
            model_id=model_id,
            query_prefix="query: " if is_e5 else "",
            passage_prefix="passage: " if is_e5 else "",
            pooling="mean" if is_e5 else "cls",
        )
        encoder = DenseBiEncoder(spec=spec, precision="auto")
        print(f"Encoding {len(articles)} help articles on {encoder.device}...")
        passage_embs = encoder.encode_passages(article_texts, batch_size=32)

        def retrieve(query: str) -> list[tuple[str, float]]:
            q_emb = encoder.encode_queries([query], batch_size=1)
            return rank_by_cosine_similarity(q_emb, passage_embs, article_ids, top_k=args.top_k)[0]

    print(f"\n=== Darija ISP Retrieval Demo ({args.mode}, {len(articles)} articles) ===")
    print("Type a Tunisian Darija / Arabizi / mixed query (or 'quit' to exit).\n")

    while True:
        try:
            query = input("Query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting demo.")
            break

        if not query or query.lower() in {"quit", "exit", "q"}:
            print("Exiting demo.")
            break

        script = detect_query_script(query)
        translit = transliterate_text(query)
        print(f"  Detected script : {script}")
        if translit != query:
            print(f"  Transliterated  : {translit}")

        hits = retrieve(query)
        print(f"  Top-{len(hits)} results:")
        for rank, (aid, score) in enumerate(hits, start=1):
            art = articles_by_id[aid]
            snippet = art.text[:160].replace("\n", " ")
            print(f"    {rank}. [{art.source} | {art.language.upper()}] {art.title}  (score={score:.4f})")
            print(f"       {snippet}...")
        print()


if __name__ == "__main__":
    main()
