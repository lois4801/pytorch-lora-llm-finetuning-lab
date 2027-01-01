"""Tests for LoRA, int8 quantization, injection, and adapter checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from lora_lab.lora import (
    Int8QuantizedLinear,
    LoRALinear,
    count_trainable_parameters,
    dequantize_int8,
    inject_lora,
    load_lora_adapter,
    mark_only_lora_trainable,
    save_lora_adapter,
    symmetric_int8_quantize,
)
from lora_lab.model import MiniCausalLM, TransformerConfig


def test_lora_zero_init_matches_base() -> None:
    torch.manual_seed(0)
    base = nn.Linear(6, 4)
    wrapped = LoRALinear(base, rank=2, alpha=4.0)
    x = torch.randn(5, 6)
    assert torch.allclose(wrapped(x), base(x), atol=1e-6)
    assert torch.count_nonzero(wrapped.lora_b) == 0
    assert wrapped.lora_a.abs().sum() > 0
    assert wrapped.base.weight.requires_grad is False


def test_kaiming_a_and_scaling() -> None:
    base = nn.Linear(8, 8)
    wrapped = LoRALinear(base, rank=4, alpha=8.0)
    assert wrapped.scaling == pytest.approx(2.0)
    assert wrapped.lora_a.shape == (4, 8)
    assert wrapped.lora_b.shape == (8, 4)


@pytest.mark.parametrize("rank", [0, -1])
def test_invalid_rank(rank: int) -> None:
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), rank=rank)


def test_invalid_alpha_and_dropout() -> None:
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), alpha=0)
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), dropout=1.0)


def test_rejects_non_linear() -> None:
    with pytest.raises(TypeError):
        LoRALinear(nn.Embedding(4, 4))  # type: ignore[arg-type]


def test_merge_unmerge_numerical_equivalence() -> None:
    torch.manual_seed(1)
    wrapped = LoRALinear(nn.Linear(7, 5), rank=3, alpha=6.0, dropout=0.0)
    with torch.no_grad():
        wrapped.lora_b.normal_(0.0, 0.2)
    wrapped.eval()
    x = torch.randn(4, 7)
    original_weight = wrapped.base.weight.detach().clone()
    unmerged = wrapped(x).detach().clone()
    wrapped.merge_weights()
    assert wrapped.merged is True
    merged = wrapped(x).detach().clone()
    assert torch.allclose(unmerged, merged, atol=1e-5, rtol=1e-5)
    wrapped.merge_weights()  # idempotent
    wrapped.unmerge_weights()
    assert wrapped.merged is False
    restored = wrapped(x).detach().clone()
    assert torch.allclose(unmerged, restored, atol=1e-5, rtol=1e-5)
    assert torch.allclose(original_weight, wrapped.base.weight, atol=1e-6)
    wrapped.unmerge_weights()  # idempotent


def test_dropout_path_runs_in_train_mode() -> None:
    wrapped = LoRALinear(nn.Linear(4, 3), rank=2, alpha=2.0, dropout=0.5)
    wrapped.train()
    out = wrapped(torch.randn(6, 4))
    assert out.shape == (6, 3)


def test_int8_roundtrip_is_close() -> None:
    torch.manual_seed(2)
    weight = torch.randn(5, 9)
    qweight, scale = symmetric_int8_quantize(weight)
    assert qweight.dtype == torch.int8
    restored = dequantize_int8(qweight, scale)
    assert (restored - weight).abs().max() <= (scale.max() / 2 + 1e-5)


def test_int8_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        symmetric_int8_quantize(torch.randn(3))
    with pytest.raises(TypeError):
        dequantize_int8(torch.zeros(2, 2), torch.ones(2, 1))


def test_quantized_linear_matches_dequantized_matmul() -> None:
    torch.manual_seed(3)
    linear = nn.Linear(6, 4)
    quantized = Int8QuantizedLinear.from_linear(linear)
    x = torch.randn(3, 6)
    expected = torch.nn.functional.linear(x, quantized.dequantized_weight(), quantized.bias)
    assert torch.allclose(quantized(x), expected, atol=1e-6)
    assert quantized.quantization_error(linear.weight) < 0.05
    assert list(quantized.parameters()) == []


def test_qlora_adapters_are_trainable_and_zero_init() -> None:
    torch.manual_seed(4)
    linear = nn.Linear(6, 4, bias=False)
    qlora = Int8QuantizedLinear.from_linear(linear, rank=2, alpha=4.0)
    assert qlora.lora_a is not None and qlora.lora_b is not None
    assert qlora.lora_a.requires_grad and qlora.lora_b.requires_grad
    assert torch.count_nonzero(qlora.lora_b) == 0
    x = torch.randn(2, 6)
    base_only = Int8QuantizedLinear.from_linear(linear)
    assert torch.allclose(qlora(x), base_only(x), atol=1e-6)
    with torch.no_grad():
        qlora.lora_b.fill_(0.1)
    assert not torch.allclose(qlora(x), base_only(x))
    assert qlora.delta_weight().abs().sum() > 0
    assert base_only.delta_weight().abs().sum() == 0


def test_quantized_linear_validation() -> None:
    with pytest.raises(ValueError):
        Int8QuantizedLinear(0, 4)
    with pytest.raises(ValueError):
        Int8QuantizedLinear(4, 4, rank=0)


def test_inject_lora_targets_and_freezes() -> None:
    model = MiniCausalLM(TransformerConfig(vocab_size=16, d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=16))
    replaced = inject_lora(model, ["q_proj", "v_proj"], rank=2, alpha=4.0)
    assert replaced
    assert all(name.endswith("q_proj") or name.endswith("v_proj") for name in replaced)
    assert isinstance(model.blocks[0].attn.q_proj, LoRALinear)
    assert isinstance(model.blocks[0].attn.k_proj, nn.Linear)
    stats = count_trainable_parameters(model)
    assert stats["trainable_parameters"] > 0
    assert stats["trainable_percent"] < 50
    assert stats["parameter_reduction_percent"] > 50


def test_inject_qlora_and_empty_targets() -> None:
    model = MiniCausalLM(TransformerConfig(vocab_size=16, d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=16))
    replaced = inject_lora(model, ["o_proj"], rank=2, alpha=4.0, quantize_base=True)
    assert replaced == ["blocks.0.attn.o_proj"]
    assert isinstance(model.blocks[0].attn.o_proj, Int8QuantizedLinear)
    with pytest.raises(ValueError):
        inject_lora(model, [])


def test_adapter_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = MiniCausalLM(TransformerConfig(vocab_size=16, d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=16))
    inject_lora(model, ["q_proj", "v_proj"], rank=2, alpha=4.0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lora_b"):
                param.normal_(0.0, 0.3)
    path = tmp_path / "adapter.pt"
    info = save_lora_adapter(model, path, {"rank": 2, "alpha": 4.0})
    assert path.exists()
    config = json.loads(Path(info["config_path"]).read_text(encoding="utf-8"))
    assert config["rank"] == 2
    full_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    assert info["adapter_bytes"] < full_bytes * 4

    clone = MiniCausalLM(TransformerConfig(vocab_size=16, d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=16))
    # Copy base weights before injection so only adapters differ initially.
    clone.load_state_dict(model.state_dict(), strict=False)
    inject_lora(clone, ["q_proj", "v_proj"], rank=2, alpha=4.0)
    loaded = load_lora_adapter(clone, path)
    assert loaded["rank"] == 2
    for name, param in model.named_parameters():
        if name.endswith("lora_a") or name.endswith("lora_b"):
            assert torch.allclose(param, dict(clone.named_parameters())[name])


def test_save_without_adapters_fails(tmp_path: Path) -> None:
    model = nn.Linear(3, 3)
    with pytest.raises(ValueError):
        save_lora_adapter(model, tmp_path / "none.pt")


def test_load_rejects_invalid_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"nope": 1}, path)
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        load_lora_adapter(model, path)


def test_mark_only_lora_trainable() -> None:
    model = MiniCausalLM(TransformerConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=8))
    inject_lora(model, ["k_proj"], rank=2, alpha=2.0)
    mark_only_lora_trainable(model)
    for name, param in model.named_parameters():
        if name.endswith("lora_a") or name.endswith("lora_b"):
            assert param.requires_grad
        else:
            assert not param.requires_grad
