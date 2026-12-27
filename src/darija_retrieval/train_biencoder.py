"""Custom PyTorch contrastive fine-tuning loop for multilingual bi-encoders.

Written from scratch in readable PyTorch (no black-box trainer) so every step
can be inspected, tested, and defended:
1. Contrastive objective: temperature-scaled InfoNCE (cross-entropy loss) over
   in-batch positives + mined hard negatives.
2. Same-article false-negative masking: if two training queries in the same
   mini-batch target the same FAQ article, we mask that off-diagonal entry so
   a valid answer is never penalized as a negative.
3. Ablation support: setting `use_hard_negatives=False` trains with in-batch
   negatives only under the exact same hyperparameters and seeds.
4. Optional LoRA support (`use_lora=True`) for fine-tuning larger backbones
   such as multilingual-e5-large or BGE-M3 on Google Colab Pro.
5. Strict validation discipline: model selection uses the human DEV set only
   (nDCG@10); the test set is never touched here.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from darija_retrieval.config import set_global_seed
from darija_retrieval.data import Article, QueryExample, build_evaluation_records
from darija_retrieval.dense import pool_token_embeddings, rank_by_cosine_similarity, resolve_device_and_dtype
from darija_retrieval.metrics import evaluate_predictions
from darija_retrieval.text import prepare_text_for_model


@dataclass
class ContrastiveTrainConfig:
    """All hyperparameters saved alongside each trained checkpoint."""

    model_id: str = "intfloat/multilingual-e5-base"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    pooling: str = "mean"
    max_query_length: int = 128
    max_passage_length: int = 384
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    temperature: float = 0.05
    max_grad_norm: float = 1.0
    num_hard_negatives: int = 2
    use_hard_negatives: bool = True
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    precision: str = "auto"
    normalize_arabic: bool = True
    seed: int = 42


def compute_contrastive_infonce_loss(
    query_embeddings: torch.Tensor,
    passage_embeddings: torch.Tensor,
    positive_article_ids: Sequence[str],
    passage_article_ids: Sequence[str],
    temperature: float = 0.05,
) -> torch.Tensor:
    """Compute temperature-scaled InfoNCE loss with same-article masking.

    Layout of `passage_embeddings`:
    - First B rows correspond to the positive passage for each query i in [0..B-1].
    - Any remaining rows are mined hard negatives for the batch.

    Masking rule:
    - Column i is always query i's positive target.
    - If another column j != i happens to share the exact same article_id as
      query i's positive article, we mask logit[i, j] to -1e4 so we do not
      accidentally push a valid answer away from query i.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    batch_size = query_embeddings.size(0)
    logits = (query_embeddings @ passage_embeddings.T) / temperature

    # Build a boolean mask of colliding off-diagonal columns sharing query i's positive article.
    collision_mask = torch.zeros_like(logits, dtype=torch.bool)
    for row_idx, pos_id in enumerate(positive_article_ids):
        for col_idx, cand_id in enumerate(passage_article_ids):
            if col_idx != row_idx and cand_id == pos_id:
                collision_mask[row_idx, col_idx] = True

    masked_logits = logits.masked_fill(collision_mask, -1e4)
    targets = torch.arange(batch_size, device=query_embeddings.device, dtype=torch.long)
    return F.cross_entropy(masked_logits, targets)


class ContrastiveRetrievalDataset(Dataset[dict[str, object]]):
    """Dataset yielding one training query, its positive passage, and optional hard negatives."""

    def __init__(
        self,
        queries: Sequence[QueryExample],
        articles_by_id: Mapping[str, Article],
        hard_negatives_by_query_id: Mapping[str, Sequence[str]] | None = None,
        num_hard_negatives: int = 2,
        use_hard_negatives: bool = True,
    ) -> None:
        self.samples: list[dict[str, object]] = []
        hard_neg_map = hard_negatives_by_query_id or {}

        for item in queries:
            pos_id = item.relevant_article_ids[0]
            if pos_id not in articles_by_id:
                continue

            neg_ids: list[str] = []
            if use_hard_negatives and num_hard_negatives > 0:
                for nid in hard_neg_map.get(item.query_id, []):
                    if nid in articles_by_id and nid not in set(item.relevant_article_ids):
                        neg_ids.append(nid)
                    if len(neg_ids) >= num_hard_negatives:
                        break

            self.samples.append(
                {
                    "query_id": item.query_id,
                    "query": item.query,
                    "positive_id": pos_id,
                    "positive_text": articles_by_id[pos_id].full_text(),
                    "hard_negative_ids": neg_ids,
                    "hard_negative_texts": [articles_by_id[nid].full_text() for nid in neg_ids],
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return self.samples[idx]


def _make_collate_fn(tokenizer: AutoTokenizer, cfg: ContrastiveTrainConfig):
    """Tokenize queries, positive passages, and hard negatives into one batch dictionary."""

    def collate(batch: list[dict[str, object]]) -> dict[str, object]:
        queries = [
            f"{cfg.query_prefix}{prepare_text_for_model(str(row['query']), cfg.normalize_arabic)}"
            for row in batch
        ]
        pos_ids = [str(row["positive_id"]) for row in batch]
        pos_texts = [
            f"{cfg.passage_prefix}{prepare_text_for_model(str(row['positive_text']), cfg.normalize_arabic)}"
            for row in batch
        ]

        # Append all mined hard negatives after the B positive passages.
        # Deduplicate repeated hard negatives within the same batch to save VRAM.
        extra_neg_ids: list[str] = []
        extra_neg_texts: list[str] = []
        seen_in_batch = set(pos_ids)

        for row in batch:
            for nid, ntext in zip(row["hard_negative_ids"], row["hard_negative_texts"]):  # type: ignore[arg-type]
                if nid in seen_in_batch:
                    continue
                seen_in_batch.add(nid)
                extra_neg_ids.append(str(nid))
                extra_neg_texts.append(
                    f"{cfg.passage_prefix}{prepare_text_for_model(str(ntext), cfg.normalize_arabic)}"
                )

        all_passage_ids = pos_ids + extra_neg_ids
        all_passage_texts = pos_texts + extra_neg_texts

        q_encoded = tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=cfg.max_query_length,
            return_tensors="pt",
        )
        p_encoded = tokenizer(
            all_passage_texts,
            padding=True,
            truncation=True,
            max_length=cfg.max_passage_length,
            return_tensors="pt",
        )

        return {
            "query_inputs": q_encoded,
            "passage_inputs": p_encoded,
            "positive_article_ids": pos_ids,
            "passage_article_ids": all_passage_ids,
        }

    return collate


@torch.inference_mode()
def _evaluate_model_on_dev(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    dev_queries: Sequence[QueryExample],
    articles: Sequence[Article],
    cfg: ContrastiveTrainConfig,
    device: torch.device,
    dtype: torch.dtype,
    eval_batch_size: int = 32,
) -> dict[str, float]:
    """Encode the corpus and dev queries and compute dev nDCG@10, MRR, and Hit@3."""
    model.eval()
    use_amp = device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}

    def encode_list(texts: Sequence[str], prefix: str, max_len: int) -> np.ndarray:
        chunks: list[np.ndarray] = []
        prepared = [
            f"{prefix}{prepare_text_for_model(text, cfg.normalize_arabic)}" for text in texts
        ]
        for start in range(0, len(prepared), eval_batch_size):
            enc = tokenizer(
                prepared[start : start + eval_batch_size],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = model(**enc)
                vec = pool_token_embeddings(out.last_hidden_state, enc["attention_mask"], cfg.pooling)
            chunks.append(vec.float().cpu().numpy())
        return np.vstack(chunks)

    article_ids = [a.article_id for a in articles]
    passage_vecs = encode_list([a.full_text() for a in articles], cfg.passage_prefix, cfg.max_passage_length)
    query_vecs = encode_list([q.query for q in dev_queries], cfg.query_prefix, cfg.max_query_length)

    ranked_lists = rank_by_cosine_similarity(query_vecs, passage_vecs, article_ids, top_k=20)
    rankings_by_qid = {
        query.query_id: [aid for aid, _ in ranked]
        for query, ranked in zip(dev_queries, ranked_lists)
    }

    records = build_evaluation_records(dev_queries, articles)
    report = evaluate_predictions(
        records=records,
        rankings_by_query_id=rankings_by_qid,
        ks=(1, 3, 5, 10),
        bootstrap_samples=500,
        seed=cfg.seed,
    )
    overall = report["overall"]
    return {
        "ndcg@10": overall["ndcg@10"]["mean"],
        "hit@3": overall["hit@3"]["mean"],
        "mrr": overall["mrr"]["mean"],
        "recall@10": overall["recall@10"]["mean"],
    }


def train_contrastive_biencoder(
    train_queries: Sequence[QueryExample],
    dev_queries: Sequence[QueryExample],
    articles: Sequence[Article],
    output_dir: str | Path,
    cfg: ContrastiveTrainConfig,
    hard_negatives_by_query_id: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, object]:
    """Run the full custom PyTorch contrastive training loop and save the best dev checkpoint."""
    set_global_seed(cfg.seed)
    device, dtype = resolve_device_and_dtype(cfg.precision)
    use_amp = device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}
    use_grad_scaler = device.type == "cuda" and dtype == torch.float16

    articles_by_id = {article.article_id: article for article in articles}
    dataset = ContrastiveRetrievalDataset(
        queries=train_queries,
        articles_by_id=articles_by_id,
        hard_negatives_by_query_id=hard_negatives_by_query_id,
        num_hard_negatives=cfg.num_hard_negatives,
        use_hard_negatives=cfg.use_hard_negatives,
    )
    if len(dataset) == 0:
        raise ValueError("Training dataset is empty after matching queries to articles.")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModel.from_pretrained(cfg.model_id)

    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=["query", "key", "value", "dense"],
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device)

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=_make_collate_fn(tokenizer, cfg),
        generator=generator,
    )

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    steps_per_epoch = math.ceil(len(loader) / cfg.gradient_accumulation_steps)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, object]] = []
    best_dev_ndcg = -1.0
    best_epoch = 0

    # Measure zero-shot baseline on dev before epoch 1 so progress is transparent.
    if dev_queries:
        zero_shot_dev = _evaluate_model_on_dev(model, tokenizer, dev_queries, articles, cfg, device, dtype)
        history.append({"epoch": 0, "train_loss": None, "dev_metrics": zero_shot_dev})

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        num_batches = 0

        for step, batch in enumerate(loader, start=1):
            q_inputs = {k: v.to(device) for k, v in batch["query_inputs"].items()}  # type: ignore[union-attr]
            p_inputs = {k: v.to(device) for k, v in batch["passage_inputs"].items()}  # type: ignore[union-attr]

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                q_out = model(**q_inputs)
                p_out = model(**p_inputs)

                q_emb = pool_token_embeddings(q_out.last_hidden_state, q_inputs["attention_mask"], cfg.pooling)
                p_emb = pool_token_embeddings(p_out.last_hidden_state, p_inputs["attention_mask"], cfg.pooling)

                loss = compute_contrastive_infonce_loss(
                    query_embeddings=q_emb,
                    passage_embeddings=p_emb,
                    positive_article_ids=batch["positive_article_ids"],  # type: ignore[arg-type]
                    passage_article_ids=batch["passage_article_ids"],  # type: ignore[arg-type]
                    temperature=cfg.temperature,
                )
                scaled_loss = loss / cfg.gradient_accumulation_steps

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.detach().cpu())
            num_batches += 1

            is_update_step = (step % cfg.gradient_accumulation_steps == 0) or (step == len(loader))
            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        mean_loss = running_loss / max(1, num_batches)
        dev_metrics = (
            _evaluate_model_on_dev(model, tokenizer, dev_queries, articles, cfg, device, dtype)
            if dev_queries
            else {}
        )
        history.append({"epoch": epoch, "train_loss": mean_loss, "dev_metrics": dev_metrics})

        # Save the model whenever dev nDCG@10 improves (or on every epoch if no dev set).
        current_score = dev_metrics.get("ndcg@10", -mean_loss)
        if current_score > best_dev_ndcg:
            best_dev_ndcg = current_score
            best_epoch = epoch
            if cfg.use_lora:
                # Save adapter weights without mutating the live model during training.
                model.save_pretrained(out_path / "lora_adapter")
            else:
                model.save_pretrained(out_path)
            tokenizer.save_pretrained(out_path)

    # For LoRA runs, reload the best adapter after training ends and export one
    # clean merged checkpoint so inference scripts load it identically to full models.
    if cfg.use_lora and (out_path / "lora_adapter").exists():
        from peft import PeftModel

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        base_model = AutoModel.from_pretrained(cfg.model_id)
        merged_model = PeftModel.from_pretrained(base_model, out_path / "lora_adapter").merge_and_unload()
        merged_model.save_pretrained(out_path)
        tokenizer.save_pretrained(out_path)

    summary = {
        "config": asdict(cfg),
        "device": str(device),
        "dtype": str(dtype),
        "n_train_examples": len(dataset),
        "n_dev_examples": len(dev_queries),
        "best_epoch": best_epoch,
        "best_dev_ndcg@10": best_dev_ndcg,
        "history": history,
    }
    with (out_path / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return summary
