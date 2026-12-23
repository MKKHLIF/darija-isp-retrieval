"""Politely collect verified public Tunisian ISP & telecom FAQ/support articles.

Supports both direct FAQ pages (Topnet, Topnet Mobile, Hexabyte, INTT, Khadamet)
and high-volume official-agent-answered support portals (Ooredoo Assistance,
Orange Assistance) with strict PII, DM/email-stub, greeting-name anonymization,
and answer-level deduplication.

Usage:
    # Step 1: check robots.txt compliance without scraping any content
    python scripts/collect_corpus.py --sources configs/sources.yaml --check-robots-only

    # Step 2: collect 4,000+ clean, unique-answer articles (supports --resume)
    python scripts/collect_corpus.py --sources configs/sources.yaml --output data/processed/articles.jsonl --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import Article, load_articles, save_articles, summarize_corpus
from darija_retrieval.scraper import (
    RobotsComplianceChecker,
    collect_dimelo_sitemap_articles,
    contains_customer_pii,
    deduplicate_articles,
    fetch_and_extract_urls,
    is_private_message_stub,
    strip_support_greetings_and_signoffs,
)
from darija_retrieval.text import clean_whitespace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect public Tunisian ISP FAQ articles ethically.")
    parser.add_argument("--sources", default="configs/sources.yaml", help="YAML file listing FAQ URLs.")
    parser.add_argument("--output", default="data/processed/articles.jsonl", help="Output JSONL path.")
    parser.add_argument("--audit-log", default="data/raw/collection_audit.json", help="Audit JSON path.")
    parser.add_argument("--delay", type=float, default=0.6, help="Seconds between direct page requests.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Clean/keep existing articles in --output and only fetch remaining articles needed.",
    )
    parser.add_argument(
        "--skip-sitemaps",
        action="store_true",
        help="Skip Ooredoo/Orange sitemap harvests and collect direct pages only.",
    )
    parser.add_argument(
        "--check-robots-only",
        action="store_true",
        help="Only check robots.txt for each URL without downloading pages.",
    )
    return parser.parse_args()


def _clean_existing_corpus(articles: list[Article]) -> tuple[list[Article], dict[str, int]]:
    """Apply the latest stub filter, greeting anonymizer, and answer deduplicator."""
    dimelo_sources = {"ooredoo", "orange"}
    cleaned: list[Article] = []
    dropped_stubs = 0
    dropped_short = 0

    for art in articles:
        if art.source in dimelo_sources:
            if is_private_message_stub(art.text) or contains_customer_pii(art.title, art.text):
                dropped_stubs += 1
                continue
            body = strip_support_greetings_and_signoffs(art.text)
            if len(body) < 80:
                dropped_short += 1
                continue
            cleaned.append(
                Article(
                    article_id=art.article_id,
                    title=art.title,
                    text=body,
                    language=art.language,
                    source=art.source,
                    url=art.url,
                    category=art.category,
                    fetched_at=art.fetched_at,
                )
            )
        else:
            cleaned.append(art)

    deduped = deduplicate_articles(cleaned)
    stats = {
        "input_count": len(articles),
        "dropped_stubs": dropped_stubs,
        "dropped_short_after_strip": dropped_short,
        "dropped_duplicate_answers": len(cleaned) - len(deduped),
        "kept_clean": len(deduped),
    }
    return deduped, stats


def main() -> None:
    args = parse_args()
    source_cfg = load_config(args.sources)
    sources = source_cfg.get("sources", [])
    dimelo_sites = source_cfg.get("dimelo_sitemaps", [])

    if not sources:
        raise ValueError(f"No sources found in {args.sources}")

    if args.check_robots_only:
        checker = RobotsComplianceChecker()
        for entry in sources:
            allowed = checker.is_allowed(entry["url"])
            status = "ALLOWED" if allowed else "DISALLOWED / UNREACHABLE"
            print(f"[{status}] ({entry['source']}, {entry['language']}) {entry['url']}")
        for site in dimelo_sites:
            for sm_url in site.get("sitemap_urls", []):
                allowed = checker.is_allowed(sm_url)
                status = "ALLOWED" if allowed else "DISALLOWED / UNREACHABLE"
                print(f"[{status}] ({site['source']}_sitemap) {sm_url}")
        return

    out_path = Path(args.output)
    audit_payload: dict[str, object] = {"dimelo_sitemaps": []}

    if args.resume and out_path.exists():
        raw_existing = load_articles(out_path)
        articles, clean_stats = _clean_existing_corpus(raw_existing)
        save_articles(out_path, articles)
        audit_payload["resume_cleaning"] = clean_stats
        print(f"Resumed & cleaned existing corpus: {clean_stats}", flush=True)
    else:
        print("1. Collecting direct official FAQ pages...")
        articles, direct_audit = fetch_and_extract_urls(sources, delay_seconds=args.delay)
        audit_payload["direct_pages"] = direct_audit
        print(f"   Collected {len(articles)} unique articles from direct pages.", flush=True)

    if not args.skip_sitemaps:
        for site in dimelo_sites:
            if not site.get("enabled", True):
                continue
            name = site["source"]
            target_total = int(site.get("target_articles", 2000))
            existing_for_site = [a for a in articles if a.source == name]
            needed = max(0, target_total - len(existing_for_site))
            if needed == 0:
                print(f"\n[{name}] Already have {len(existing_for_site)}/{target_total} clean articles; skipping.")
                continue

            skip_urls = {a.url for a in existing_for_site}
            existing_titles = {clean_whitespace(a.title).lower() for a in existing_for_site}
            existing_hashes = {
                hashlib.sha256(clean_whitespace(a.text).lower().encode("utf-8")).hexdigest()
                for a in articles
            }

            print(
                f"\nCollecting {needed} more clean unique articles from {name} "
                f"(already have {len(existing_for_site)}, target={target_total})...",
                flush=True,
            )
            site_articles, site_audit = collect_dimelo_sitemap_articles(
                source=name,
                sitemap_urls=site.get("sitemap_urls", []),
                official_author_keywords=site.get("official_author_keywords", [name]),
                target_articles=needed,
                max_pages_to_scan=int(site.get("max_pages_to_scan", 10000)),
                max_workers=int(site.get("max_workers", 10)),
                skip_urls=skip_urls,
                existing_answer_hashes=existing_hashes,
                existing_titles=existing_titles,
            )
            articles = deduplicate_articles(list(articles) + list(site_articles))
            audit_payload["dimelo_sitemaps"].append(site_audit)  # type: ignore[union-attr]
            save_articles(out_path, articles)
            print(f"   Saved intermediate corpus ({len(articles)} clean unique articles total).", flush=True)

    save_articles(out_path, articles)
    summary = summarize_corpus(articles)
    audit_payload["corpus_summary"] = summary

    audit_path = Path(args.audit_log)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone! Final clean corpus: {len(articles)} unique articles -> {out_path}")
    print(f"By language: {summary['by_language']}")
    print(f"By source  : {summary['by_source']}")
    print(f"Saved collection audit log -> {audit_path}")


if __name__ == "__main__":
    main()
