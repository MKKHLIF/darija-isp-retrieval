"""Convert volunteer human-query CSV into validated, stratified dev/test JSONL splits.

Volunteers can collect queries in a simple UTF-8 CSV with columns:
    article_id,query,query_script,writer_id

This script:
1. Validates every row against the corpus (`articles.jsonl`).
2. Checks for duplicate human queries inside the pool.
3. Splits into stratified `dev_human.jsonl` and `test_human.jsonl` (zero overlap).
4. If `train_synthetic.jsonl` exists, checks and filters any near-duplicate leakage
   out of training so dev and test stay strictly clean.

Usage:
    # Create a blank volunteer spreadsheet template
    python scripts/prepare_splits.py --init-template data/queries/human_queries_template.csv

    # Build validated dev/test splits from completed CSV
    python scripts/prepare_splits.py --human-csv data/queries/human_queries.csv --dev-ratio 0.30
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import (
    QueryExample,
    load_articles,
    load_queries,
    save_queries,
    summarize_queries,
)
from darija_retrieval.splits import (
    filter_leaking_train_queries,
    normalize_for_dedup,
    split_human_queries_dev_test,
)
from darija_retrieval.text import clean_whitespace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate human queries and build dev/test splits.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--init-template", default="", help="Write a blank volunteer CSV template and exit.")
    parser.add_argument("--human-csv", default="", help="Input CSV with human-written queries.")
    parser.add_argument("--dev-ratio", type=float, default=0.30, help="Fraction of human queries for dev.")
    parser.add_argument("--clean-train", action="store_true", help="Remove leaking queries from train_synthetic.jsonl.")
    return parser.parse_args()


def _write_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["article_id", "query", "query_script", "writer_id"])
        writer.writerow(["example_article_id", "kifech nbadel mot de passe wifi", "mixed", "w1"])
        writer.writerow(["example_article_id", "كيفاش نبدل كلمة السر متاع الويفي", "arabic", "w1"])
    print(f"Created human query annotation template -> {path}")


def main() -> None:
    args = parse_args()
    if args.init_template:
        _write_template(Path(args.init_template))
        return

    if not args.human_csv:
        raise ValueError("Provide --human-csv or --init-template.")

    cfg = load_config(args.config)
    paths = cfg["paths"]
    seed = int(cfg["project"]["seed"])

    articles = load_articles(paths["corpus_file"])
    valid_article_ids = {a.article_id for a in articles}

    human_queries: list[QueryExample] = []
    seen_texts: set[str] = set()
    skipped_dups = 0
    skipped_unreviewed = 0

    with Path(args.human_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        has_review_gate = reader.fieldnames is not None and "human_reviewed" in reader.fieldnames
        for idx, row in enumerate(reader, start=1):
            if has_review_gate:
                flag = clean_whitespace(row.get("human_reviewed", "")).upper()
                if flag not in {"YES", "Y", "1", "TRUE", "OK"}:
                    skipped_unreviewed += 1
                    continue

            raw_query = clean_whitespace(row.get("query", ""))
            raw_articles = [x.strip() for x in row.get("article_id", "").split("|") if x.strip()]
            script = clean_whitespace(row.get("query_script", "")).lower()
            writer_id = clean_whitespace(row.get("writer_id", "anonymous")) or "anonymous"

            if not raw_query or not raw_articles:
                continue

            missing = [aid for aid in raw_articles if aid not in valid_article_ids]
            if missing:
                raise ValueError(f"Row {idx} references unknown article_id(s): {missing}")

            norm_key = normalize_for_dedup(raw_query)
            if norm_key in seen_texts:
                skipped_dups += 1
                continue
            seen_texts.add(norm_key)

            human_queries.append(
                QueryExample(
                    query_id=f"hq_{idx:04d}",
                    query=raw_query,
                    relevant_article_ids=tuple(raw_articles),
                    query_script=script,
                    origin="human",
                    writer_id=writer_id,
                )
            )

    if not human_queries:
        raise ValueError(
            "No reviewed human queries found! If using the draft review sheet, rewrite "
            "each query in your own words and set `human_reviewed` to `YES`."
        )

    dev_queries, test_queries = split_human_queries_dev_test(
        human_queries=human_queries,
        articles=articles,
        dev_ratio=args.dev_ratio,
        seed=seed,
    )

    save_queries(paths["dev_queries_file"], dev_queries)
    save_queries(paths["test_queries_file"], test_queries)

    print(
        f"Loaded {len(human_queries)} reviewed human queries "
        f"(skipped {skipped_dups} exact duplicates, {skipped_unreviewed} unreviewed rows)."
    )
    print(f"Saved DEV  ({len(dev_queries)} queries) -> {paths['dev_queries_file']}")
    print(f"Saved TEST ({len(test_queries)} queries) -> {paths['test_queries_file']}")
    print("DEV summary :", summarize_queries(dev_queries, articles)["by_script"])
    print("TEST summary:", summarize_queries(test_queries, articles)["by_script"])

    train_path = Path(paths["train_queries_file"])
    if args.clean_train and train_path.exists():
        train_queries = load_queries(train_path, valid_article_ids=valid_article_ids)
        threshold = float(cfg["evaluation"]["near_duplicate_threshold"])
        clean_train, leaks = filter_leaking_train_queries(
            train_queries=train_queries,
            eval_queries=dev_queries + test_queries,
            similarity_threshold=threshold,
        )
        save_queries(train_path, clean_train)
        print(f"Filtered {len(leaks)} leaking training queries from {train_path} (kept {len(clean_train)}).")


if __name__ == "__main__":
    main()
