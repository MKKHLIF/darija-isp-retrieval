"""Generate validated synthetic Tunisian Darija TRAINING queries.

Supports two CLI backends (plus `run_colab_ai_generation` for Google Colab's
built-in Gemini inside notebook cells):

1. OpenAI-compatible API (`--backend openai_compat`):
   - xAI Grok:  set XAI_API_KEY, run `--backend openai_compat --provider xai`
   - Groq:      set GROQ_API_KEY, run `--backend openai_compat --provider groq`
   - Packs 5 articles per request (~400 calls for 2,000 articles).

2. Open-weights Hugging Face GPU (`--backend hf`):
   - Default: `Qwen/Qwen3-14B` (supports `--load-in-4bit` on A100/L4).

ALWAYS run with `--preview-only 5` first to inspect ~20 real generated Tunisian
Darija queries in ~15 seconds before generating the full 2,000-article dataset!

Examples:
    # Preview 5 articles with xAI Grok:
    python scripts/generate_train_queries.py --backend openai_compat --provider xai --preview-only 5

    # Preview 5 articles with Groq (Llama-3.3-70B or GPT-OSS-120B):
    python scripts/generate_train_queries.py --backend openai_compat --provider groq --preview-only 5

    # Full run with local open-weights Qwen3-14B (4-bit on Colab Pro L4/A100):
    python scripts/generate_train_queries.py --backend hf --model-id Qwen/Qwen3-14B --load-in-4bit
"""

from __future__ import annotations

import argparse
from pathlib import Path

from darija_retrieval.config import load_config
from darija_retrieval.data import load_articles
from darija_retrieval.synthetic_gen import (
    run_hf_generation,
    run_openai_compat_generation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate validated synthetic Tunisian Darija training queries."
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--backend",
        default="openai_compat",
        choices=["openai_compat", "hf"],
        help="Generation backend: 'openai_compat' (xAI Grok / Groq) or 'hf' (local GPU).",
    )
    parser.add_argument(
        "--provider",
        default="xai",
        choices=["xai", "groq", "custom"],
        help="Preset for --backend openai_compat ('xai' for Grok, 'groq' for GroqCloud).",
    )
    parser.add_argument("--api-base-url", default="", help="Custom OpenAI-compatible base URL.")
    parser.add_argument(
        "--model-id",
        default="",
        help="Model ID (defaults: grok-4.20-0309-non-reasoning / openai/gpt-oss-120b / Qwen/Qwen3-14B).",
    )
    parser.add_argument("--output", default="", help="Override output JSONL path.")
    parser.add_argument(
        "--max-articles",
        type=int,
        default=2000,
        help="Number of corpus articles to generate queries for (0 = all articles).",
    )
    parser.add_argument("--queries-per-article", type=int, default=4, help="Target queries per article.")
    parser.add_argument(
        "--articles-per-call",
        type=int,
        default=5,
        help="Articles packed per API call for openai_compat backend (default: 5).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="GPU batch size for hf backend.")
    parser.add_argument("--max-new-tokens", type=int, default=360, help="Max new tokens for hf backend.")
    parser.add_argument("--temperature", type=float, default=0.45, help="Sampling temperature.")
    parser.add_argument("--delay", type=float, default=0.3, help="Pause (seconds) between API batches.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load HF model in 4-bit NF4 (lets 14B–32B models run cleanly on L4/A100).",
    )
    parser.add_argument(
        "--preview-only",
        type=int,
        default=0,
        help="If > 0, generate and print queries for N sample articles WITHOUT writing to disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    articles = load_articles(cfg["paths"]["corpus_file"])
    output_path = Path(args.output or cfg["paths"]["train_queries_file"])

    if args.backend == "openai_compat":
        run_openai_compat_generation(
            articles=articles,
            output_path=output_path,
            provider=args.provider,
            model_id=args.model_id,
            base_url=args.api_base_url,
            max_articles=args.max_articles,
            queries_per_article=args.queries_per_article,
            articles_per_call=args.articles_per_call,
            temperature=args.temperature,
            seed=args.seed,
            delay_seconds=args.delay,
            preview_only=args.preview_only,
        )
        return

    run_hf_generation(
        articles=articles,
        output_path=output_path,
        model_id=args.model_id or "Qwen/Qwen3-14B",
        max_articles=args.max_articles,
        queries_per_article=args.queries_per_article,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        precision=args.precision,
        load_in_4bit=args.load_in_4bit,
        preview_only=args.preview_only,
    )


if __name__ == "__main__":
    main()
