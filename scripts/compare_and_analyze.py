"""Compare saved retrieval runs with paired significance tests and export failed queries.

Usage:
    python scripts/compare_and_analyze.py \
        --results results/bm25_raw_dev.json results/bm25_transliterate_dev.json results/pretrained_e5_base_dev.json \
        --baseline bm25_raw \
        --split dev
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles, load_queries
from darija_retrieval.metrics import paired_bootstrap_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare systems statistically and export error cases.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--results", nargs="+", required=True, help="Result JSON files to compare.")
    parser.add_argument("--baseline", default="", help="System name to use as reference in paired tests.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Split used in these files.")
    parser.add_argument("--metric", default="ndcg@10", help="Metric for paired significance tests.")
    parser.add_argument(
        "--export-errors",
        default="results/error_analysis_template.csv",
        help="CSV path for side-by-side failed queries (target not in top 3).",
    )
    return parser.parse_args()


def _extract_per_query_metric(run_data: dict, metric_name: str) -> dict[str, float]:
    return {
        row["query_id"]: float(row["metrics"][metric_name])
        for row in run_data["evaluation"]["per_query"]
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]

    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.results]
    runs_by_name = {run["system_name"]: run for run in runs}

    print("\n## Overall Comparison (mean [95% bootstrap CI])\n")
    header = "| System | nDCG@10 | Hit@3 (Business) | MRR | Recall@10 |"
    sep = "| :--- | :---: | :---: | :---: | :---: |"
    print(header)
    print(sep)

    for run in runs:
        ov = run["evaluation"]["overall"]

        def fmt(metric: str) -> str:
            m = ov[metric]
            return f"{m['mean']:.4f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"

        print(
            f"| {run['system_name']} | {fmt('ndcg@10')} | {fmt('hit@3')} | "
            f"{fmt('mrr')} | {fmt('recall@10')} |"
        )

    # Paired bootstrap comparison against the baseline system.
    baseline_name = args.baseline or runs[0]["system_name"]
    if baseline_name not in runs_by_name:
        raise ValueError(f"Baseline '{baseline_name}' not found among loaded systems: {list(runs_by_name)}")

    base_scores_map = _extract_per_query_metric(runs_by_name[baseline_name], args.metric)
    query_order = sorted(base_scores_map.keys())
    base_vec = [base_scores_map[qid] for qid in query_order]

    print(f"\n## Paired Comparison vs. `{baseline_name}` on `{args.metric}`\n")
    print("| Candidate | Mean Diff | 95% CI of Diff | Two-Sided p-value |")
    print("| :--- | :---: | :---: | :---: |")

    for run in runs:
        name = run["system_name"]
        if name == baseline_name:
            continue
        cand_map = _extract_per_query_metric(run, args.metric)
        cand_vec = [cand_map[qid] for qid in query_order]
        stats = paired_bootstrap_test(base_vec, cand_vec, seed=int(cfg["project"]["seed"]))
        print(
            f"| {name} | {stats['mean_diff']:+.4f} | "
            f"[{stats['ci_low']:+.4f}, {stats['ci_high']:+.4f}] | "
            f"{stats['p_value']:.4f} |"
        )

    # Export failed queries (first relevant rank > 3 or missing in the LAST / main system).
    if args.export_errors:
        articles = load_articles(paths["corpus_file"])
        articles_by_id = {a.article_id: a for a in articles}
        q_file = paths["dev_queries_file"] if args.split == "dev" else paths["test_queries_file"]
        queries = load_queries(q_file)
        queries_by_id = {q.query_id: q for q in queries}

        primary_run = runs[-1]
        error_rows: list[dict[str, object]] = []
        for row in primary_run["evaluation"]["per_query"]:
            first_rank = row["first_relevant_rank"]
            if first_rank is not None and first_rank <= 3:
                continue

            qid = row["query_id"]
            q_obj = queries_by_id[qid]
            target_id = row["relevant_article_ids"][0]
            target_title = articles_by_id[target_id].title if target_id in articles_by_id else target_id
            top_pred = primary_run["rankings"].get(qid, [])
            top1_id = top_pred[0][0] if top_pred else ""
            top1_title = articles_by_id[top1_id].title if top1_id in articles_by_id else top1_id

            entry: dict[str, object] = {
                "query_id": qid,
                "query": q_obj.query,
                "query_script": row["query_script"],
                "doc_language": row["doc_language"],
                "target_article_id": target_id,
                "target_title": target_title,
                "primary_system": primary_run["system_name"],
                "primary_rank_of_target": first_rank if first_rank is not None else "missed",
                "primary_top1_id": top1_id,
                "primary_top1_title": top1_title,
                "error_category": "",
                "likely_cause": "",
            }
            for other in runs:
                other_rank_map = {
                    r["query_id"]: r["first_relevant_rank"] for r in other["evaluation"]["per_query"]
                }
                val = other_rank_map.get(qid)
                entry[f"rank_{other['system_name']}"] = val if val is not None else "missed"
            error_rows.append(entry)

        out_csv = Path(args.export_errors)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        if error_rows:
            with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(error_rows[0].keys()))
                writer.writeheader()
                writer.writerows(error_rows)
            print(f"\nExported {len(error_rows)} failed queries (rank > 3) -> {out_csv}")
        else:
            print("\nNo failed queries (all targets appeared in top 3).")


if __name__ == "__main__":
    main()
