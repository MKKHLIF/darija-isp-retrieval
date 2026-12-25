"""Multi-backend synthetic Tunisian Darija training query generation engine.

Supports three clean backends sharing the EXACT same v2.0 prompt, strict Tunisian
quality filter (`validate_tunisian_query`), deterministic script labeler, and
auto-resuming JSONL writer:

1. `colab_ai`: Google Colab Pro's built-in `google.colab.ai` (Gemini Flash) — zero
   API key required, runs inside a Colab notebook cell, packs 5 articles per call.
2. `openai_compat`: Any OpenAI-compatible Chat Completions endpoint — works out of
   the box for xAI Grok (`https://api.x.ai/v1`) and Groq (`https://api.groq.com/openai/v1`)
   using Python's standard library (no extra SDK, API key read from env var only).
3. `hf`: Self-hosted open-weights Hugging Face model on a Colab Pro GPU (default:
   `Qwen/Qwen3-14B`, with optional 4-bit quantization via `bitsandbytes`).

Every backend supports `preview_only=5` so you can inspect real generated Tunisian
Darija queries in ~10–20 seconds BEFORE generating the full 2,000-article dataset.
"""

from __future__ import annotations

import inspect
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from darija_retrieval.config import set_global_seed
from darija_retrieval.data import Article, QueryExample, read_jsonl
from darija_retrieval.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_batch_training_query_prompt,
    build_training_query_prompt,
)
from darija_retrieval.query_parsing import (
    parse_batch_generated_queries,
    parse_generated_queries,
)

# Ready-to-use OpenAI-compatible API presets (keys are ALWAYS read from environment).
API_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-4.20-0309-non-reasoning",
        "env_var": "XAI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-120b",
        "env_var": "GROQ_API_KEY",
    },
}


def select_articles_for_generation(
    articles: list[Article],
    max_articles: int,
    seed: int = 42,
) -> list[Article]:
    """Select all articles (if max_articles <= 0) or a stratified balanced subset.

    Always keeps ALL Arabic articles and ALL direct official ISP FAQ articles
    (Topnet, Topnet Mobile, Hexabyte, INTT, Khadamet), then fills the remaining
    budget evenly across Ooredoo and Orange categories.
    """
    if max_articles <= 0 or len(articles) <= max_articles:
        return list(articles)

    rng = random.Random(seed)
    priority_sources = {"topnet", "topnet_mobile", "hexabyte", "intt", "khadamet"}
    priority = [a for a in articles if a.language == "ar" or a.source in priority_sources]
    priority_ids = {a.article_id for a in priority}

    remaining_budget = max(0, max_articles - len(priority))
    pool = [a for a in articles if a.article_id not in priority_ids]

    by_group: dict[tuple[str, str], list[Article]] = defaultdict(list)
    for art in pool:
        by_group[(art.source, art.category)].append(art)
    for group in by_group.values():
        rng.shuffle(group)

    sampled: list[Article] = []
    keys = sorted(by_group.keys())
    while len(sampled) < remaining_budget:
        progressed = False
        for key in keys:
            if by_group[key] and len(sampled) < remaining_budget:
                sampled.append(by_group[key].pop())
                progressed = True
        if not progressed:
            break

    selected = priority + sampled
    rng.shuffle(selected)
    return selected


def select_preview_articles(
    articles: list[Article],
    count: int = 5,
    seed: int = 42,
) -> list[Article]:
    """Pick a diverse mini-batch (AR + FR across multiple ISPs) for fast visual inspection."""
    rng = random.Random(seed)
    by_bucket: dict[tuple[str, str], list[Article]] = defaultdict(list)
    for art in articles:
        by_bucket[(art.language, art.source)].append(art)
    for bucket in by_bucket.values():
        rng.shuffle(bucket)

    chosen: list[Article] = []
    # Guarantee at least one Arabic article and spread across Orange, Ooredoo, Topnet.
    preferred_order = [
        ("ar", "ooredoo"),
        ("fr", "orange"),
        ("fr", "ooredoo"),
        ("fr", "topnet"),
        ("ar", "orange"),
    ]
    for key in preferred_order:
        if len(chosen) >= count:
            break
        if by_bucket.get(key):
            chosen.append(by_bucket[key].pop())

    all_keys = sorted(by_bucket.keys())
    while len(chosen) < count:
        progressed = False
        for key in all_keys:
            if by_bucket[key] and len(chosen) < count:
                chosen.append(by_bucket[key].pop())
                progressed = True
        if not progressed:
            break
    return chosen


def load_completed_article_ids(output_path: Path) -> set[str]:
    """Read already-processed article IDs so interrupted Colab runs resume cleanly."""
    if not output_path.exists():
        return set()
    done: set[str] = set()
    for row in read_jsonl(output_path):
        for aid in row.get("relevant_article_ids", []):
            done.add(str(aid))
    return done


def _print_preview_report(
    articles: list[Article],
    by_article: dict[str, list[QueryExample]],
    rejection_counts: Counter[str],
) -> None:
    """Print generated preview queries in a clean human-readable format for eyeball inspection."""
    print("\n" + "=" * 78)
    print("PREVIEW CHECK (NOT saved to disk — inspect Tunisian quality before full run)")
    print("=" * 78)
    total_accepted = 0
    for art in articles:
        queries = by_article.get(art.article_id, [])
        total_accepted += len(queries)
        print(f"\n[{art.source.upper()} | {art.language.upper()}] {art.title}")
        if not queries:
            print("  (No accepted queries for this article)")
            continue
        for ex in queries:
            print(f"  - ({ex.query_script:7s}) {ex.query}")
    print("\n" + "-" * 78)
    print(f"Preview accepted: {total_accepted} queries across {len(articles)} articles")
    if rejection_counts:
        print(f"Filtered out by quality gate: {dict(rejection_counts)}")
    else:
        print("Filtered out by quality gate: 0 (100% clean!)")
    print("=" * 78 + "\n")


def call_openai_compat_chat(
    base_url: str,
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.45,
    max_tokens: int = 1600,
    timeout: int = 90,
    max_retries: int = 5,
) -> str:
    """Call any OpenAI-compatible `/chat/completions` endpoint with retry and backoff."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        # Custom User-Agent prevents Cloudflare 403 blocks on default urllib headers.
        "User-Agent": "DarijaRetrievalResearch/1.0",
    }

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                return ""
            return str(choices[0].get("message", {}).get("content", ""))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:400]
            last_error = RuntimeError(f"HTTP {exc.code} from {endpoint}: {err_body}")
            if exc.code in {400, 401, 403, 404}:
                raise last_error from exc
            sleep_s = min(60.0, (2.0**attempt) + random.uniform(0.2, 1.0))
            print(f"[Retry {attempt}/{max_retries}] HTTP {exc.code}; sleeping {sleep_s:.1f}s...")
            time.sleep(sleep_s)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            sleep_s = min(60.0, (2.0**attempt) + random.uniform(0.2, 1.0))
            print(f"[Retry {attempt}/{max_retries}] Request error ({exc}); sleeping {sleep_s:.1f}s...")
            time.sleep(sleep_s)

    raise RuntimeError(f"Failed after {max_retries} attempts: {last_error}")


def run_batched_generation(
    articles: list[Article],
    output_path: Path,
    generate_fn: Callable[[str, str], str],
    model_id: str,
    max_articles: int = 2000,
    queries_per_article: int = 4,
    articles_per_call: int = 5,
    seed: int = 42,
    temperature: float | None = 0.45,
    delay_seconds: float = 0.4,
    preview_only: int = 0,
) -> dict[str, object]:
    """Generate validated Tunisian Darija queries in multi-article batches with auto-resume."""
    set_global_seed(seed)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rejection_counts: Counter[str] = Counter()

    if preview_only > 0:
        sample = select_preview_articles(articles, count=preview_only, seed=seed)
        user_prompt = build_batch_training_query_prompt(sample, num_queries=queries_per_article)
        raw = generate_fn(SYSTEM_PROMPT, user_prompt)
        parsed = parse_batch_generated_queries(
            raw_output=raw,
            articles=sample,
            model_id=model_id,
            prompt_version=PROMPT_VERSION,
            generated_at=generated_at,
            seed=seed,
            temperature=temperature,
            rejection_counts=rejection_counts,
        )
        _print_preview_report(sample, parsed, rejection_counts)
        return {
            "mode": "preview",
            "articles": len(sample),
            "accepted": sum(len(v) for v in parsed.values()),
            "rejections": dict(rejection_counts),
        }

    selected = select_articles_for_generation(articles, max_articles=max_articles, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    already_done = load_completed_article_ids(output_path)
    pending = [a for a in selected if a.article_id not in already_done]

    print(
        f"Backend model: {model_id} | Prompt: {PROMPT_VERSION} | "
        f"Target: {len(selected)} | Already done: {len(already_done)} | Remaining: {len(pending)}"
    )
    if not pending:
        print("All selected articles already have synthetic training queries. Nothing to do.")
        return {"mode": "full", "written": 0, "skipped": 0, "rejections": {}}

    total_written = 0
    failed_articles = 0

    with output_path.open("a", encoding="utf-8") as handle:
        batch_starts = range(0, len(pending), articles_per_call)
        for start in tqdm(batch_starts, desc=f"Generating ({model_id})"):
            batch = pending[start : start + articles_per_call]
            user_prompt = build_batch_training_query_prompt(batch, num_queries=queries_per_article)
            try:
                raw = generate_fn(SYSTEM_PROMPT, user_prompt)
            except Exception as exc:  # noqa: BLE001
                print(f"\nBatch at index {start} failed: {exc}")
                failed_articles += len(batch)
                continue

            parsed_map = parse_batch_generated_queries(
                raw_output=raw,
                articles=batch,
                model_id=model_id,
                prompt_version=PROMPT_VERSION,
                generated_at=generated_at,
                seed=seed,
                temperature=temperature,
                rejection_counts=rejection_counts,
            )

            for art in batch:
                examples = parsed_map.get(art.article_id, [])
                if not examples:
                    failed_articles += 1
                    continue
                for ex in examples:
                    handle.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
                    total_written += 1

            # Flush every batch so Google Drive keeps progress if Colab disconnects.
            handle.flush()
            if delay_seconds > 0:
                time.sleep(delay_seconds)

    print(
        f"\nFinished! Wrote {total_written} validated Tunisian queries -> {output_path}\n"
        f"Articles with 0 accepted queries: {failed_articles} | "
        f"Quality-gate rejections: {dict(rejection_counts)}"
    )
    return {
        "mode": "full",
        "written": total_written,
        "failed_articles": failed_articles,
        "rejections": dict(rejection_counts),
    }


def run_colab_ai_generation(
    articles: list[Article],
    output_path: Path,
    model_name: str = "google/gemini-2.5-flash",
    max_articles: int = 2000,
    queries_per_article: int = 4,
    articles_per_call: int = 5,
    seed: int = 42,
    delay_seconds: float = 0.6,
    preview_only: int = 0,
    max_retries: int = 5,
) -> dict[str, object]:
    """Generate synthetic training queries using Google Colab Pro's built-in `google.colab.ai`.

    Must be called from inside a Colab notebook cell (not a `!python` subprocess).
    Zero API key required — uses your Google Colab Pro AI subscription directly.
    """
    from google.colab import ai  # type: ignore[import-not-found]

    available = []
    if hasattr(ai, "list_models"):
        try:
            available = list(ai.list_models())
        except Exception:  # noqa: BLE001
            available = []

    chosen_model = model_name
    if available and chosen_model not in available:
        # Pick the best available Gemini Flash model if the default tag differs.
        flash_candidates = [m for m in available if "gemini" in m and "flash" in m]
        chosen_model = flash_candidates[0] if flash_candidates else available[0]
        print(f"Note: {model_name!r} not in ai.list_models(); using {chosen_model!r} instead.")

    def _call_colab_ai(system_prompt: str, user_prompt: str) -> str:
        combined_prompt = f"{system_prompt}\n\n{user_prompt}"
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                return str(ai.generate_text(combined_prompt, model_name=chosen_model))
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                sleep_s = min(60.0, (2.0**attempt) + random.uniform(0.3, 1.2))
                print(f"[Colab AI retry {attempt}/{max_retries}] {exc}; sleeping {sleep_s:.1f}s...")
                time.sleep(sleep_s)
        raise RuntimeError(f"google.colab.ai failed after {max_retries} retries: {last_err}")

    return run_batched_generation(
        articles=articles,
        output_path=output_path,
        generate_fn=_call_colab_ai,
        model_id=f"{chosen_model} (google.colab.ai)",
        max_articles=max_articles,
        queries_per_article=queries_per_article,
        articles_per_call=articles_per_call,
        seed=seed,
        temperature=None,
        delay_seconds=delay_seconds,
        preview_only=preview_only,
    )


def run_openai_compat_generation(
    articles: list[Article],
    output_path: Path,
    provider: str = "xai",
    model_id: str = "",
    base_url: str = "",
    api_key: str = "",
    max_articles: int = 2000,
    queries_per_article: int = 4,
    articles_per_call: int = 5,
    temperature: float = 0.45,
    seed: int = 42,
    delay_seconds: float = 0.3,
    preview_only: int = 0,
) -> dict[str, object]:
    """Generate synthetic queries via xAI Grok, Groq, or any OpenAI-compatible API."""
    preset = API_PROVIDER_PRESETS.get(provider.lower(), {})
    resolved_url = base_url or preset.get("base_url", "")
    resolved_model = model_id or preset.get("default_model", "")
    env_var = preset.get("env_var", "LLM_API_KEY")
    resolved_key = api_key or os.environ.get(env_var, "") or os.environ.get("LLM_API_KEY", "")

    if not resolved_url or not resolved_model:
        raise ValueError("Provide --provider (xai or groq) or explicit --api-base-url and --model-id.")
    if not resolved_key:
        raise ValueError(
            f"Missing API key. Set environment variable {env_var} (or LLM_API_KEY) "
            f"in memory — never hardcode keys in files."
        )

    def _call_api(system_prompt: str, user_prompt: str) -> str:
        return call_openai_compat_chat(
            base_url=resolved_url,
            api_key=resolved_key,
            model_id=resolved_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max(1200, articles_per_call * queries_per_article * 80),
        )

    return run_batched_generation(
        articles=articles,
        output_path=output_path,
        generate_fn=_call_api,
        model_id=f"{resolved_model} ({provider})",
        max_articles=max_articles,
        queries_per_article=queries_per_article,
        articles_per_call=articles_per_call,
        seed=seed,
        temperature=temperature,
        delay_seconds=delay_seconds,
        preview_only=preview_only,
    )


def run_hf_generation(
    articles: list[Article],
    output_path: Path,
    model_id: str = "Qwen/Qwen3-14B",
    max_articles: int = 2000,
    queries_per_article: int = 4,
    batch_size: int = 8,
    max_new_tokens: int = 360,
    temperature: float = 0.45,
    seed: int = 42,
    precision: str = "auto",
    load_in_4bit: bool = False,
    preview_only: int = 0,
) -> dict[str, object]:
    """Generate synthetic queries locally on a Colab Pro GPU using an open Hugging Face LLM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from darija_retrieval.dense import resolve_device_and_dtype

    set_global_seed(seed)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rejection_counts: Counter[str] = Counter()

    if preview_only > 0:
        pending = select_preview_articles(articles, count=preview_only, seed=seed)
    else:
        selected = select_articles_for_generation(articles, max_articles=max_articles, seed=seed)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        already_done = load_completed_article_ids(output_path)
        pending = [a for a in selected if a.article_id not in already_done]
        print(
            f"Target articles: {len(selected)} | Already generated: {len(already_done)} | "
            f"Remaining: {len(pending)}"
        )
        if not pending:
            print("All selected articles already have synthetic training queries. Nothing to do.")
            return {"mode": "full", "written": 0, "failed_articles": 0, "rejections": {}}

    device, dtype = resolve_device_and_dtype(precision)
    print(f"Loading {model_id} on {device} ({'4-bit' if load_in_4bit else dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, object] = {
        "device_map": "auto" if device.type == "cuda" else None,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if device.type != "cuda" and not load_in_4bit:
        model.to(device)
    model.eval()

    # Disable chain-of-thought thinking tokens on Qwen3 models for clean direct JSON output.
    chat_sig = inspect.signature(tokenizer.apply_chat_template)
    supports_thinking_flag = "enable_thinking" in chat_sig.parameters

    def _generate_batch(batch: list[Article]) -> dict[str, list[QueryExample]]:
        prompts: list[str] = []
        for art in batch:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_training_query_prompt(art, num_queries=queries_per_article),
                },
            ]
            tpl_kwargs: dict[str, object] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if supports_thinking_flag and "qwen3" in model_id.lower():
                tpl_kwargs["enable_thinking"] = False
            prompts.append(tokenizer.apply_chat_template(messages, **tpl_kwargs))

        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2560,
        ).to(model.device)
        input_len = encoded["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.85 if temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
            )

        decoded = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
        batch_out: dict[str, list[QueryExample]] = {}
        for art, raw_text in zip(batch, decoded):
            parsed = parse_generated_queries(
                raw_output=raw_text,
                article_id=art.article_id,
                article_title=art.title,
                model_id=model_id,
                prompt_version=PROMPT_VERSION,
                generated_at=generated_at,
                seed=seed,
                temperature=temperature,
                rejection_counts=rejection_counts,
            )
            if parsed:
                batch_out[art.article_id] = parsed
        return batch_out

    if preview_only > 0:
        preview_map = _generate_batch(pending)
        _print_preview_report(pending, preview_map, rejection_counts)
        return {
            "mode": "preview",
            "articles": len(pending),
            "accepted": sum(len(v) for v in preview_map.values()),
            "rejections": dict(rejection_counts),
        }

    total_written = 0
    failed_articles = 0
    with output_path.open("a", encoding="utf-8") as handle:
        for start in tqdm(range(0, len(pending), batch_size), desc=f"Generating ({model_id})"):
            batch = pending[start : start + batch_size]
            parsed_map = _generate_batch(batch)
            for art in batch:
                examples = parsed_map.get(art.article_id, [])
                if not examples:
                    failed_articles += 1
                    continue
                for ex in examples:
                    handle.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
                    total_written += 1
            handle.flush()

    print(
        f"\nFinished! Wrote {total_written} validated Tunisian queries -> {output_path}\n"
        f"Articles with 0 accepted queries: {failed_articles} | "
        f"Quality-gate rejections: {dict(rejection_counts)}"
    )
    return {
        "mode": "full",
        "written": total_written,
        "failed_articles": failed_articles,
        "rejections": dict(rejection_counts),
    }
