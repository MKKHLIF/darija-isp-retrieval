"""Pretrained and fine-tuned multilingual bi-encoder retrieval.

Supports Hugging Face encoder backbones such as:
- intfloat/multilingual-e5-base  (mean pooling + 'query: ' / 'passage: ' prefixes)
- intfloat/multilingual-e5-large (mean pooling + 'query: ' / 'passage: ' prefixes)
- BAAI/bge-m3                    (CLS pooling, no prefixes)

Each model is always paired with its own pretrained tokenizer (Section 4C of
the project specifications). Embeddings are L2-normalized so inner product
equals cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from darija_retrieval.text import prepare_text_for_model


@dataclass(frozen=True)
class DenseModelSpec:
    """Configuration describing how a specific bi-encoder expects inputs and pooling."""

    model_id: str
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    pooling: str = "mean"  # "mean" (E5 family) or "cls" (BGE family)
    max_length: int = 512

    def __post_init__(self) -> None:
        if self.pooling not in {"mean", "cls"}:
            raise ValueError(f"pooling must be 'mean' or 'cls', got {self.pooling!r}.")


def resolve_device_and_dtype(precision: str = "auto") -> tuple[torch.device, torch.dtype]:
    """Choose the best device and numeric precision for local GPU, Colab Pro, or CPU.

    - Colab Pro A100 / L4 / G4 (Ampere+): bf16 (fast and numerically stable)
    - Colab T4 or local RTX 3050: fp16
    - CPU fallback: fp32
    """
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32

    device = torch.device("cuda")
    if precision == "fp32":
        return device, torch.float32
    if precision == "bf16":
        return device, torch.bfloat16
    if precision == "fp16":
        return device, torch.float16
    if precision == "auto":
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, torch.float16

    raise ValueError(f"Unsupported precision setting: {precision!r}")


def pool_token_embeddings(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str = "mean",
) -> torch.Tensor:
    """Convert token-level transformer outputs into one vector per input text.

    Args:
        last_hidden_state: Tensor of shape (batch_size, seq_len, hidden_dim).
        attention_mask: Binary mask of shape (batch_size, seq_len).
        pooling: 'mean' averages non-padding tokens (used by E5); 'cls' selects
            the first token representation (used by BGE-M3).
    """
    if pooling == "cls":
        pooled = last_hidden_state[:, 0]
    elif pooling == "mean":
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        token_sum = (last_hidden_state * mask).sum(dim=1)
        token_count = mask.sum(dim=1).clamp(min=1e-9)
        pooled = token_sum / token_count
    else:
        raise ValueError(f"Unsupported pooling strategy: {pooling!r}")

    return F.normalize(pooled, p=2, dim=-1)


class DenseBiEncoder:
    """Inference wrapper for encoding queries and articles and computing top-k search."""

    def __init__(
        self,
        spec: DenseModelSpec,
        precision: str = "auto",
        normalize_arabic: bool = True,
    ) -> None:
        self.spec = spec
        self.normalize_arabic = normalize_arabic
        self.device, self.dtype = resolve_device_and_dtype(precision)

        model_path = str(spec.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        pooling: str = "mean",
        max_length: int = 512,
        precision: str = "auto",
        normalize_arabic: bool = True,
    ) -> DenseBiEncoder:
        """Load a fine-tuned checkpoint saved by `train_biencoder.py`."""
        spec = DenseModelSpec(
            model_id=str(checkpoint_dir),
            query_prefix=query_prefix,
            passage_prefix=passage_prefix,
            pooling=pooling,
            max_length=max_length,
        )
        return cls(spec=spec, precision=precision, normalize_arabic=normalize_arabic)

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        prefix: str = "",
        batch_size: int = 32,
        max_length: int | None = None,
    ) -> np.ndarray:
        """Encode a list of texts into an L2-normalized float32 NumPy matrix."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        effective_max_len = max_length or self.spec.max_length
        prepared = [
            f"{prefix}{prepare_text_for_model(text, normalize_arabic=self.normalize_arabic)}"
            for text in texts
        ]

        all_embeddings: list[np.ndarray] = []
        use_amp = self.device.type == "cuda" and self.dtype in {torch.float16, torch.bfloat16}

        for start in range(0, len(prepared), batch_size):
            batch_texts = prepared[start : start + batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=effective_max_len,
                return_tensors="pt",
            ).to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_amp):
                outputs = self.model(**encoded)
                pooled = pool_token_embeddings(
                    outputs.last_hidden_state,
                    encoded["attention_mask"],
                    pooling=self.spec.pooling,
                )

            all_embeddings.append(pooled.float().cpu().numpy())

        return np.vstack(all_embeddings)

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.encode_texts(queries, prefix=self.spec.query_prefix, batch_size=batch_size)

    def encode_passages(self, passages: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.encode_texts(passages, prefix=self.spec.passage_prefix, batch_size=batch_size)


def rank_by_cosine_similarity(
    query_embeddings: np.ndarray,
    passage_embeddings: np.ndarray,
    article_ids: Sequence[str],
    top_k: int = 50,
) -> list[list[tuple[str, float]]]:
    """Compute exact cosine top-k rankings for L2-normalized query and passage matrices."""
    if query_embeddings.size == 0 or passage_embeddings.size == 0 or top_k <= 0:
        return [[] for _ in range(len(query_embeddings))]

    # Since both matrices are L2-normalized, matrix multiplication gives cosine similarity.
    scores_matrix = query_embeddings @ passage_embeddings.T
    limit = min(top_k, len(article_ids))

    rankings: list[list[tuple[str, float]]] = []
    for row_scores in scores_matrix:
        top_indices = np.argsort(-row_scores, kind="mergesort")[:limit]
        rankings.append([(article_ids[idx], float(row_scores[idx])) for idx in top_indices])
    return rankings
