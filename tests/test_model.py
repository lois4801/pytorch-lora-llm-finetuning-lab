"""Tests for the compact transformer and classifier."""

from __future__ import annotations

import pytest
import torch

from lora_lab.model import GELUMLP, MiniCausalLM, MiniSequenceClassifier, RMSNorm, TransformerConfig


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        TransformerConfig(d_model=10, n_heads=4)
    with pytest.raises(ValueError):
        TransformerConfig(norm="batchnorm")
    with pytest.raises(ValueError):
        TransformerConfig(mlp="relu")
    with pytest.raises(ValueError):
        TransformerConfig(vocab_size=1)
    with pytest.raises(ValueError):
        TransformerConfig(dropout=1.0)
    cfg = TransformerConfig()
    assert cfg.to_dict()["norm"] == "rmsnorm"


def test_causal_lm_shapes_and_loss() -> None:
    torch.manual_seed(0)
    model = MiniCausalLM(TransformerConfig(vocab_size=20, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=12))
    ids = torch.randint(0, 20, (3, 8))
    logits = model(ids)
    assert logits.shape == (3, 8, 20)
    loss = model.loss(ids)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    labeled = model.loss(ids[:, :-1], ids[:, 1:])
    assert torch.isfinite(labeled)


def test_layernorm_gelu_variant() -> None:
    model = MiniCausalLM(
        TransformerConfig(
            vocab_size=12,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
            max_seq_len=8,
            norm="layernorm",
            mlp="gelu",
            tie_embeddings=False,
        )
    )
    assert isinstance(model.blocks[0].mlp, GELUMLP)
    logits = model(torch.randint(0, 12, (2, 5)))
    assert logits.shape == (2, 5, 12)


def test_sequence_limit() -> None:
    model = MiniCausalLM(TransformerConfig(vocab_size=8, d_model=8, n_heads=2, n_layers=1, d_ff=8, max_seq_len=4))
    with pytest.raises(ValueError):
        model(torch.randint(0, 8, (1, 6)))
    with pytest.raises(ValueError):
        model(torch.randint(0, 8, (6,)))


def test_causality_future_tokens_do_not_affect_past() -> None:
    torch.manual_seed(1)
    model = MiniCausalLM(TransformerConfig(vocab_size=16, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=8))
    model.eval()
    ids = torch.randint(0, 16, (1, 6))
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 16
    with torch.no_grad():
        a = model(ids)
        b = model(changed)
    assert torch.allclose(a[:, :-1, :], b[:, :-1, :], atol=1e-5)


def test_rmsnorm_unit_scale() -> None:
    norm = RMSNorm(4)
    x = torch.ones(2, 3, 4)
    y = norm(x)
    assert torch.allclose(y, torch.ones_like(y), atol=1e-5)


def test_classifier() -> None:
    model = MiniSequenceClassifier(
        TransformerConfig(vocab_size=10, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=8),
        num_classes=3,
    )
    ids = torch.randint(0, 10, (4, 6))
    logits = model(ids)
    assert logits.shape == (4, 3)
    labels = torch.tensor([0, 1, 2, 1])
    loss = model.loss(ids, labels)
    assert torch.isfinite(loss)
    with pytest.raises(ValueError):
        MiniSequenceClassifier(TransformerConfig(vocab_size=10, d_model=8, n_heads=2, n_layers=1), num_classes=1)
