"""Generate monochrome, publication-ready EDA, evaluation, and diagnostic figures.

All figures use a clean black-and-white academic style (solid black, grayscale
fills, and hatching patterns with crisp black borders and serif typography) so
they print sharply and match monochrome engineering reports.

Usage:
    python scripts/plot_eda_and_results.py \
        --config configs/default.yaml \
        --results results/bm25_raw_test.json results/bm25_expand_test.json ... \
        --out-dir results/figures --tag test --diagnostics
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles
from darija_retrieval.text import tokenize_for_bm25

# Clean academic monochrome typography & styling.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Georgia", "DejaVu Serif", "Times New Roman"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "hatch.linewidth": 0.7,
    }
)

# Distinct monochrome fills + hatching patterns (zero color).
MONO_STYLES: list[tuple[str, str]] = [
    ("#ffffff", "///"),
    ("#e6e6e6", "..."),
    ("#cccccc", "\\\\\\"),
    ("#a6a6a6", ""),
    ("#111111", ""),
    ("#666666", "xxx"),
    ("#d9d9d9", "---"),
    ("#444444", "///"),
    ("#8c8c8c", "..."),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate monochrome EDA, evaluation, and diagnostic charts.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--results", nargs="*", default=[], help="Saved evaluation JSON files to plot.")
    parser.add_argument("--out-dir", default="results/figures", help="Output folder for PNG charts.")
    parser.add_argument("--tag", default="dev", help="Filename suffix tag (e.g. dev or test).")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Also generate Fig 4 (multi-seed ablation + error taxonomy) and Fig 5 (reranker script trade-off).",
    )
    return parser.parse_args()


def plot_corpus_eda(corpus_path: Path, out_path: Path) -> None:
    """Plot corpus source distribution (left) and token length distribution (right)."""
    articles = load_articles(corpus_path)
    source_counts: dict[str, int] = {}
    for art in articles:
        source_counts[art.source] = source_counts.get(art.source, 0) + 1

    sorted_sources = sorted(source_counts.items(), key=lambda pair: pair[1], reverse=True)
    labels = [s for s, _ in sorted_sources]
    counts = [c for _, c in sorted_sources]
    lengths = [len(tokenize_for_bm25(a.full_text())) for a in articles]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9), dpi=200)

    y_pos = np.arange(len(labels))
    bar_colors = ["#1a1a1a" if c >= 100 else "#d9d9d9" for c in counts]
    axes[0].barh(y_pos, counts, color=bar_colors, edgecolor="#000000", linewidth=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    axes[0].set_xlim(1, 6000)
    axes[0].set_xlabel("Number of articles (log scale)", fontsize=9)
    axes[0].set_title(f"Corpus by Source (N = {len(articles):,})", fontsize=10, fontweight="bold")
    for idx, val in enumerate(counts):
        axes[0].text(val * 1.15, idx, f"{val:,}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle=":", color="#888888", alpha=0.55)
    axes[0].spines[["top", "right"]].set_visible(False)

    p99 = int(np.percentile(lengths, 99))
    clipped = [min(x, p99) for x in lengths]
    axes[1].hist(clipped, bins=28, color="#cfcfcf", edgecolor="#000000", linewidth=0.7)
    median_len = float(np.median(lengths))
    axes[1].axvline(median_len, color="#000000", linestyle="--", linewidth=1.6, label=f"Median = {median_len:.0f} tokens")
    axes[1].set_xlabel(f"Article length in tokens (clipped at p99 = {p99})", fontsize=9)
    axes[1].set_ylabel("Articles", fontsize=9)
    axes[1].set_title("Article Token-Length Distribution", fontsize=10, fontweight="bold")
    axes[1].legend(frameon=True, facecolor="#ffffff", edgecolor="#000000", fontsize=8.5)
    axes[1].grid(axis="y", linestyle=":", color="#888888", alpha=0.55)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_overall_comparison(runs: list[dict], out_path: Path, tag: str) -> None:
    """Plot nDCG@10, Hit@3 (business metric), and MRR with 95% bootstrap CI error bars."""
    metrics = [
        ("ndcg@10", "nDCG@10 (Primary)", "#111111", ""),
        ("hit@3", "Hit@3 (Business)", "#ffffff", "///"),
        ("mrr", "MRR", "#b3b3b3", ""),
    ]
    systems = [run["system_name"] for run in runs]
    x = np.arange(len(systems))
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(9.0, 1.25 * len(systems)), 4.4), dpi=200)
    for m_idx, (m_key, m_label, color, hatch) in enumerate(metrics):
        means = [run["evaluation"]["overall"][m_key]["mean"] for run in runs]
        lows = [max(0.0, m - run["evaluation"]["overall"][m_key]["ci_low"]) for m, run in zip(means, runs)]
        highs = [max(0.0, run["evaluation"]["overall"][m_key]["ci_high"] - m) for m, run in zip(means, runs)]
        offset = (m_idx - 1) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width,
            yerr=[lows, highs],
            capsize=2.5,
            label=m_label,
            color=color,
            edgecolor="#000000",
            linewidth=0.85,
            hatch=hatch,
            error_kw={"elinewidth": 0.9, "ecolor": "#000000"},
        )
        for bar, val, hi in zip(bars, means, highs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + hi + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if m_idx == 0 else "normal",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=22, ha="right", fontsize=8.2)
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Score", fontsize=9)
    ax.set_title(f"Retrieval Performance with 95% Bootstrap CIs ({tag.upper()})", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#000000", loc="upper left", fontsize=8.3)
    ax.grid(axis="y", linestyle=":", color="#888888", alpha=0.55)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_stratified_breakdown(runs: list[dict], out_path: Path, tag: str) -> None:
    """Plot nDCG@10 broken down by query script (left) and target document language (right)."""
    systems = [run["system_name"] for run in runs]
    scripts = ["arabizi", "arabic", "mixed"]
    langs = ["fr", "ar"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=200)
    bar_w = 0.80 / max(1, len(systems))

    xs = np.arange(len(scripts))
    for idx, run in enumerate(runs):
        color, hatch = MONO_STYLES[idx % len(MONO_STYLES)]
        vals = [
            run["evaluation"]["by_query_script"].get(s, {}).get("metrics", {}).get("ndcg@10", {}).get("mean", 0.0)
            for s in scripts
        ]
        offset = (idx - (len(systems) - 1) / 2.0) * bar_w
        axes[0].bar(
            xs + offset,
            vals,
            width=bar_w,
            label=run["system_name"],
            color=color,
            edgecolor="#000000",
            linewidth=0.75,
            hatch=hatch,
        )
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(["Arabizi", "Arabic Script", "Mixed (FR+Darija)"], fontsize=9)
    axes[0].set_ylim(0.0, 0.90)
    axes[0].set_ylabel("nDCG@10", fontsize=9)
    axes[0].set_title(f"nDCG@10 by Query Script ({tag.upper()})", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", color="#888888", alpha=0.55)
    axes[0].spines[["top", "right"]].set_visible(False)

    xl = np.arange(len(langs))
    for idx, run in enumerate(runs):
        color, hatch = MONO_STYLES[idx % len(MONO_STYLES)]
        vals = [
            run["evaluation"]["by_doc_language"].get(l, {}).get("metrics", {}).get("ndcg@10", {}).get("mean", 0.0)
            for l in langs
        ]
        offset = (idx - (len(systems) - 1) / 2.0) * bar_w
        axes[1].bar(
            xl + offset,
            vals,
            width=bar_w,
            label=run["system_name"],
            color=color,
            edgecolor="#000000",
            linewidth=0.75,
            hatch=hatch,
        )
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(["French Articles (FR)", "Arabic Articles (AR)"], fontsize=9)
    axes[1].set_ylim(0.0, 0.85)
    axes[1].set_ylabel("nDCG@10", fontsize=9)
    axes[1].set_title(f"nDCG@10 by Document Language ({tag.upper()})", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", color="#888888", alpha=0.55)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0.0, 0.85)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#000000",
        fontsize=8.0,
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_ablation_and_error_taxonomy(results_dir: Path, out_path: Path, tag: str) -> None:
    """Plot 3-seed in-batch vs. hard-negative ablation (left) and winning-model error taxonomy (right)."""
    seeds = [42, 123, 2026]
    groups = [
        ("e5_base_inbatch", "In-Batch Negatives Only", "#111111", ""),
        ("e5_base_hn", "With Mined Hard Negatives", "#ffffff", "///"),
    ]
    slices = [("overall", "Overall"), ("fr", "French Docs (FR)"), ("ar", "Arabic Docs (AR)")]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=200)
    x = np.arange(len(slices))
    width = 0.34

    for g_idx, (prefix, label, color, hatch) in enumerate(groups):
        means, stds, all_pts = [], [], []
        for s_key, _ in slices:
            vals = []
            for seed in seeds:
                p = results_dir / f"{prefix}_seed{seed}_{tag}.json"
                if not p.exists():
                    continue
                ev = json.loads(p.read_text(encoding="utf-8"))["evaluation"]
                if s_key == "overall":
                    vals.append(ev["overall"]["ndcg@10"]["mean"])
                else:
                    vals.append(ev["by_doc_language"][s_key]["metrics"]["ndcg@10"]["mean"])
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            all_pts.append(vals)

        offset = (g_idx - 0.5) * width
        bars = axes[0].bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=3.5,
            label=label,
            color=color,
            edgecolor="#000000",
            linewidth=0.9,
            hatch=hatch,
            error_kw={"elinewidth": 1.1, "ecolor": "#000000"},
        )
        for i, pts in enumerate(all_pts):
            jitter = np.linspace(-0.06, 0.06, len(pts))
            axes[0].scatter(
                np.full(len(pts), x[i] + offset) + jitter,
                pts,
                facecolor="#ffffff" if g_idx == 0 else "#000000",
                edgecolor="#000000",
                linewidth=0.9,
                s=24,
                zorder=5,
            )
        for bar, val, sd in zip(bars, means, stds):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.020,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in slices], fontsize=9)
    axes[0].set_ylim(0.0, 0.82)
    axes[0].set_ylabel("nDCG@10 (3-seed mean ± std)", fontsize=9)
    axes[0].set_title(f"Negative-Sampling Ablation Across 3 Seeds ({tag.upper()})", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="#ffffff", edgecolor="#000000", loc="upper left", fontsize=8.2)
    axes[0].grid(axis="y", linestyle=":", color="#888888", alpha=0.55)
    axes[0].spines[["top", "right"]].set_visible(False)

    err_csv = results_dir / f"error_analysis_inbatch_{tag}.csv"
    if err_csv.exists():
        rows = list(csv.DictReader(err_csv.open(encoding="utf-8-sig")))
        counts = Counter(r["error_category"] for r in rows)
        pretty = {
            "same_domain_sibling_topic": "Same-Domain Sibling Subtopic\n(incl. formal INTT Arabizi)",
            "cross_operator_confusion": "Cross-Operator Confusion\n(Orange/Ooredoo vs. Topnet)",
            "near_duplicate_valid_answer": "Valid Near-Duplicate at Rank 1\n(strict single-label penalty)",
            "noisy_forum_title_mismatch": "Noisy Forum Title Mismatch",
        }
        ordered = counts.most_common()
        y_labels = [pretty.get(k, k) for k, _ in ordered]
        y_vals = [v for _, v in ordered]
        bar_styles = [("#111111", ""), ("#808080", ""), ("#ffffff", "///"), ("#d9d9d9", "...")][: len(ordered)]

        y_pos = np.arange(len(ordered))
        for idx, (val, (col, h)) in enumerate(zip(y_vals, bar_styles)):
            axes[1].barh(idx, val, color=col, edgecolor="#000000", linewidth=0.9, hatch=h)
            axes[1].text(val + 0.45, idx, f"{val} ({val / len(rows):.1%})", va="center", fontsize=8.4, fontweight="bold")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(y_labels, fontsize=8.4)
        axes[1].invert_yaxis()
        axes[1].set_xlabel(f"Hit@3 misses (total = {len(rows)} / 140 queries)", fontsize=9)
        axes[1].set_title(f"Failure Taxonomy: e5_base_inbatch_seed42 ({tag.upper()})", fontsize=10, fontweight="bold")
        axes[1].set_xlim(0, max(y_vals) + 7)
        axes[1].grid(axis="x", linestyle=":", color="#888888", alpha=0.55)
        axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_reranker_script_tradeoff(results_dir: Path, out_path: Path, tag: str) -> None:
    """Visualize how zero-shot bge-reranker-v2-m3 helps Arabic/Mixed but hurts pure Arabizi."""
    pairs = [
        ("e5_base_hn_seed42", "e5_base_hn_seed42_reranked", "E5-Base (HN) + Reranker"),
        ("e5_large_lora_seed42", "e5_large_lora_seed42_reranked", "E5-Large (LoRA) + Reranker"),
    ]
    scripts = [("arabizi", "Arabizi"), ("arabic", "Arabic Script"), ("mixed", "Mixed (FR+Darija)")]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), dpi=200, sharey=True)
    x = np.arange(len(scripts))
    width = 0.34

    for ax, (before_name, after_name, title) in zip(axes, pairs):
        before_ev = json.loads((results_dir / f"{before_name}_{tag}.json").read_text(encoding="utf-8"))["evaluation"]
        after_ev = json.loads((results_dir / f"{after_name}_{tag}.json").read_text(encoding="utf-8"))["evaluation"]

        b_vals = [before_ev["by_query_script"][s]["metrics"]["ndcg@10"]["mean"] for s, _ in scripts]
        a_vals = [after_ev["by_query_script"][s]["metrics"]["ndcg@10"]["mean"] for s, _ in scripts]

        ax.bar(
            x - width / 2,
            b_vals,
            width=width,
            label="Stage-1 Bi-Encoder",
            color="#ffffff",
            edgecolor="#000000",
            linewidth=0.9,
            hatch="///",
        )
        ax.bar(
            x + width / 2,
            a_vals,
            width=width,
            label="+ Zero-Shot BGE Reranker",
            color="#111111",
            edgecolor="#000000",
            linewidth=0.9,
        )

        for i, (bv, av) in enumerate(zip(b_vals, a_vals)):
            delta = av - bv
            marker = f"{delta:+.3f}"
            ax.text(
                x[i] + width / 2,
                av + 0.018,
                marker,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                bbox={"boxstyle": "square,pad=0.15", "facecolor": "#ffffff", "edgecolor": "#000000", "linewidth": 0.6}
                if delta < 0
                else None,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in scripts], fontsize=9)
        ax.set_ylim(0.0, 0.84)
        ax.set_title(f"{title} ({tag.upper()})", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", color="#888888", alpha=0.55)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("nDCG@10", fontsize=9)
    axes[0].legend(frameon=True, facecolor="#ffffff", edgecolor="#000000", loc="upper left", fontsize=8.3)
    fig.suptitle(
        "Stage-2 Zero-Shot Reranker Trade-Off: Gains on Arabic/Mixed vs. Drop on Arabizi (boxed)",
        y=1.02,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(cfg["paths"]["results_dir"])

    corpus_path = Path(cfg["paths"]["corpus_file"])
    if corpus_path.exists():
        eda_fig = out_dir / "fig1_corpus_eda.png"
        plot_corpus_eda(corpus_path, eda_fig)
        print(f"Saved EDA chart -> {eda_fig}")

    if args.results:
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results]
        comp_fig = out_dir / f"fig2_model_comparison_{args.tag}.png"
        strat_fig = out_dir / f"fig3_script_lang_breakdown_{args.tag}.png"
        plot_overall_comparison(runs, comp_fig, tag=args.tag)
        plot_stratified_breakdown(runs, strat_fig, tag=args.tag)
        print(f"Saved model comparison chart -> {comp_fig}")
        print(f"Saved script/language breakdown chart -> {strat_fig}")

    if args.diagnostics:
        fig4 = out_dir / f"fig4_ablation_and_errors_{args.tag}.png"
        fig5 = out_dir / f"fig5_reranker_script_tradeoff_{args.tag}.png"
        plot_ablation_and_error_taxonomy(results_dir, fig4, tag=args.tag)
        plot_reranker_script_tradeoff(results_dir, fig5, tag=args.tag)
        print(f"Saved ablation + error taxonomy chart -> {fig4}")
        print(f"Saved reranker script trade-off chart -> {fig5}")


if __name__ == "__main__":
    main()
