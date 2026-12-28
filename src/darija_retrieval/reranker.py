"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3) for stage-2 precision.

Unlike a bi-encoder (which encodes query and passage independently for fast
search), a cross-encoder reads the query and candidate article together with
full cross-attention. We apply it only to the top-k candidates returned by the
bi-encoder, keeping latency practical while improving top-3 ranking accuracy.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from darija_retrieval.dense import resolve_device_and_dtype
from darija_retrieval.text import prepare_text_for_model


class CrossEncoderReranker:
    """Scores (query, article) pairs with a pretrained multilingual cross-encoder."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        precision: str = "auto",
        normalize_arabic: bool = True,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.normalize_arabic = normalize_arabic
        self.device, self.dtype = resolve_device_and_dtype(precision)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(
        self,
        query: str,
        passages: Sequence[str],
        batch_size: int = 16,
    ) -> list[float]:
        """Return one relevance score (logit) per passage for a given query."""
        if not passages:
            return []

        clean_query = prepare_text_for_model(query, normalize_arabic=self.normalize_arabic)
        clean_passages = [
            prepare_text_for_model(text, normalize_arabic=self.normalize_arabic)
            for text in passages
        ]
        use_amp = self.device.type == "cuda" and self.dtype in {torch.float16, torch.bfloat16}

        scores: list[float] = []
        for start in range(0, len(clean_passages), batch_size):
            batch_passages = clean_passages[start : start + batch_size]
            encoded = self.tokenizer(
                [clean_query] * len(batch_passages),
                batch_passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_amp):
                logits = self.model(**encoded).logits.squeeze(-1)

            if logits.ndim == 0:
                scores.append(float(logits.float().cpu().item()))
            else:
                scores.extend(float(x) for x in logits.float().cpu().tolist())

        return scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[str, float]],
        article_texts_by_id: Mapping[str, str],
        top_k: int = 20,
        batch_size: int = 16,
    ) -> list[tuple[str, float]]:
        """Rerank the top-k candidate articles and preserve any tail candidates below top-k."""
        head = list(candidates[:top_k])
        tail = list(candidates[top_k:])

        valid_ids = [aid for aid, _ in head if aid in article_texts_by_id]
        passages = [article_texts_by_id[aid] for aid in valid_ids]
        rerank_scores = self.score_pairs(query, passages, batch_size=batch_size)

        reranked_head = sorted(
            zip(valid_ids, rerank_scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        # Keep un-reranked tail items below the reranked head with a tiny offset
        # so metrics like Recall@50 remain well-defined if ever inspected.
        min_head = reranked_head[-1][1] if reranked_head else 0.0
        adjusted_tail = [
            (aid, min_head - 1.0 - idx * 1e-4) for idx, (aid, _) in enumerate(tail)
        ]
        return reranked_head + adjusted_tail
