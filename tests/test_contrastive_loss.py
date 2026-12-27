"""Tests for the custom PyTorch InfoNCE contrastive loss (runs when torch is installed)."""

import pytest

torch = pytest.importorskip("torch")

from darija_retrieval.train_biencoder import compute_contrastive_infonce_loss  # noqa: E402


def test_infonce_loss_is_low_when_positives_align_and_masks_same_article_collisions() -> None:
    # Two queries in the same batch targeting the SAME article 'a1', plus one targeting 'a2'.
    q_emb = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float32), dim=-1
    )
    p_emb = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32), dim=-1
    )

    loss = compute_contrastive_infonce_loss(
        query_embeddings=q_emb,
        passage_embeddings=p_emb,
        positive_article_ids=["a1", "a1", "a2"],
        passage_article_ids=["a1", "a1", "a2", "a3"],
        temperature=0.05,
    )
    # Without same-article masking, q0 and q1 would suffer log(2) ~= 0.693 penalty because
    # column 1 == column 0. With masking, aligned embeddings achieve near-zero loss!
    assert float(loss.item()) < 1e-4
