"""Export a browsable full corpus catalog + stratified volunteer query annotation sheet.

When the corpus contains thousands of articles (e.g. 4,500+), volunteers do not
annotate every single article — instead they write natural Tunisian Darija queries
for a balanced, stratified sample of target articles covering every ISP, language
(French & Arabic), and support category, while retrieval searches the FULL corpus.

Usage:
    python scripts/export_annotation_pack.py --config configs/default.yaml --template-size 250
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import Article, load_articles

# Exclude vague or incomplete agent replies from the human evaluation target pool
# (they remain in the corpus as distractors if not removed earlier, but should not
# be chosen as ground-truth targets for human evaluation queries).
_VAGUE_TARGET_RE = re.compile(
    r"(?:passons\s+votre\s+demande|d[ée]tailler\s+davantage|plus\s+de\s+d[ée]tails\s+concernant|"
    r"communiquer\s+plus\s+de\s+d[ée]tails|reformuler\s+diff[ée]remment|plus\s+explicite|"
    r"quel\s+est\s+le\s+type\s+et\s+le\s+mod[èe]le|vers\s+quelle\s+offre|"
    r"لحماية\s+معطياتك|معاك\s+أيمن|pr[ée]ciser\s+l['’]heure|pr[ée]ciser\s+si\s+la\s+portabilit[ée]|"
    r"indiquer\s+votre\s+adresse|votre\s+satisfaction\s+est\s+notre\s+priorit[ée]|"
    r"nous\s+faisons\s+de\s+notre\s+mieux|contact[ée]s\s+demain|nous\s+sommes\s+navr[ée]s|"
    r"pr[ée]sentons\s+nos\s+excuses|cela\s+d[ée]pend\s+de\s+la\s+marque|"
    r"suivez\s+les\s+[ée]tapes\s+de\s+d[ée]sinstallation\s+d[ée]crites|"
    r"avez-vous\s+contact[ée]\s+le\s+service|souhaitez-vous\s+le\s+d[ée]sactiver)",
    re.IGNORECASE,
)


def _is_informative_eval_target(article: Article) -> bool:
    """Return True if an article contains a concrete, self-contained help answer."""
    return len(article.text) >= 75 and not _VAGUE_TARGET_RE.search(article.text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export corpus catalog and stratified annotation CSV.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--out-dir", default="data/queries", help="Output directory for CSV files.")
    parser.add_argument(
        "--template-size",
        type=int,
        default=250,
        help="Number of diverse target articles to include in the volunteer template.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified sampling.")
    return parser.parse_args()


def _select_stratified_targets(
    articles: list[Article],
    target_size: int,
    seed: int,
) -> list[Article]:
    """Select a balanced set of informative target articles across (language, source, category)."""
    eligible = [a for a in articles if _is_informative_eval_target(a)]
    if len(eligible) <= target_size:
        return list(eligible)

    rng = random.Random(seed)
    ar_articles = [a for a in eligible if a.language == "ar"]
    fr_articles = [a for a in eligible if a.language == "fr"]

    # Reserve ~30% of the template for Arabic documents so the 'ar' evaluation slice has strong power.
    ar_quota = min(len(ar_articles), max(40, int(target_size * 0.30)))
    fr_quota = target_size - ar_quota

    def _sample_balanced(pool: list[Article], quota: int) -> list[Article]:
        by_group: dict[tuple[str, str], list[Article]] = defaultdict(list)
        for art in pool:
            by_group[(art.source, art.category)].append(art)
        for group_list in by_group.values():
            rng.shuffle(group_list)

        chosen: list[Article] = []
        keys = sorted(by_group.keys())
        while len(chosen) < quota:
            progressed = False
            for key in keys:
                if by_group[key] and len(chosen) < quota:
                    chosen.append(by_group[key].pop())
                    progressed = True
            if not progressed:
                break
        return chosen

    selected = _sample_balanced(ar_articles, ar_quota) + _sample_balanced(fr_articles, fr_quota)
    rng.shuffle(selected)
    return selected


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    articles = load_articles(cfg["paths"]["corpus_file"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full browsable catalog of all corpus articles.
    catalog_path = out_dir / "corpus_catalog.csv"
    with catalog_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["article_id", "source", "language", "category", "title", "text_preview"])
        for art in articles:
            preview = art.text[:240].replace("\n", " ")
            writer.writerow([art.article_id, art.source, art.language, art.category, art.title, preview])

    # 2. Stratified volunteer annotation sheet (balanced across French & Arabic and all ISPs).
    selected = _select_stratified_targets(articles, target_size=args.template_size, seed=args.seed)
    template_path = out_dir / "human_queries_template.csv"
    with template_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "article_id",
                "source",
                "article_language",
                "category",
                "article_title_reference",
                "article_preview",
                "query",
                "query_script",
                "writer_id",
            ]
        )
        for art in selected:
            preview = art.text[:200].replace("\n", " ")
            writer.writerow(
                [art.article_id, art.source, art.language, art.category, art.title, preview, "", "", ""]
            )

    n_ar = sum(1 for a in selected if a.language == "ar")
    n_fr = sum(1 for a in selected if a.language == "fr")
    print(f"Exported full corpus catalog ({len(articles)} articles) -> {catalog_path}")
    print(
        f"Exported stratified annotation sheet ({len(selected)} target articles: "
        f"{n_fr} FR, {n_ar} AR) -> {template_path}"
    )


if __name__ == "__main__":
    main()
