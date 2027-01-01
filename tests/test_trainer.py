"""Tests for the trainer, schedule, and distillation loss."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lora_lab.distillation import DistillationConfig, DistillationTrainer, distillation_loss
from lora_lab.eval import shifted_lm_batch
from lora_lab.lora import inject_lora
from lora_lab.model import MiniCausalLM, TransformerConfig
from lora_lab.trainer import PEFTTrainer, TrainConfig, TrainHistory, cosine_warmup_lr, seed_everything


def test_cosine_schedule_warmup_and_decay() -> None:
    assert cosine_warmup_lr(0, 10, 4, 1.0) == pytest.approx(0.25)
    assert cosine_warmup_lr(3, 10, 4, 1.0) == pytest.approx(1.0)
    end = cosine_warmup_lr(10, 10, 4, 1.0, min_lr=0.1)
    assert end == pytest.approx(0.1)
    mid = cosine_warmup_lr(6, 10, 4, 1.0)
    assert 0.1 < mid < 1.0
    with pytest.raises(ValueError):
        cosine_warmup_lr(0, 0, 0, 1.0)
    with pytest.raises(ValueError):
        cosine_warmup_lr(-1, 4, 1, 1.0)
    with pytest.raises(ValueError):
        cosine_warmup_lr(0, 4, -1, 1.0)


def test_train_config_validation() -> None:
    with pytest.raises(ValueError):
        TrainConfig(steps=0)
    with pytest.raises(ValueError):
        TrainConfig(grad_accum_steps=0)
    with pytest.raises(ValueError):
        TrainConfig(lr=0)
    with pytest.raises(ValueError):
        TrainConfig(max_grad_norm=0)


def test_history_json(tmp_path: Path) -> None:
    history = TrainHistory()
    history.add(0, 1.23456789, 0.001, 0.5)
    path = tmp_path / "history.json"
    history.to_json(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload[0]["step"] == 0
    assert payload[0]["loss"] == 1.234568


def test_peft_trainer_reduces_loss_and_is_deterministic() -> None:
    def run() -> list[float]:
        seed_everything(0)
        model = MiniCausalLM(
            TransformerConfig(vocab_size=16, d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=12)
        )
        inject_lora(model, ["q_proj", "v_proj"], rank=2, alpha=4.0)
        generator = torch.Generator().manual_seed(3)

        def batch_fn(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
            return shifted_lm_batch(batch_size, 8, 16, 1, generator)

        history = PEFTTrainer(
            model,
            TrainConfig(steps=30, batch_size=16, lr=1e-2, warmup_steps=3, grad_accum_steps=2, seed=0, log_every=5),
        ).fit(batch_fn)
        return [float(row["loss"]) for row in history.records]

    first = run()
    second = run()
    assert first == second
    assert first[-1] < first[0]


def test_trainer_requires_trainable_parameters() -> None:
    model = MiniCausalLM(TransformerConfig(vocab_size=8, d_model=8, n_heads=2, n_layers=1, d_ff=8, max_seq_len=8))
    for param in model.parameters():
        param.requires_grad_(False)
    with pytest.raises(ValueError):
        PEFTTrainer(model, TrainConfig(steps=1))


def test_distillation_loss_components() -> None:
    torch.manual_seed(0)
    student = torch.randn(2, 4, 6)
    teacher = torch.randn(2, 4, 6)
    labels = torch.randint(0, 6, (2, 4))
    total, kl, ce = distillation_loss(student, teacher, labels, temperature=2.0, alpha=0.5)
    assert torch.isfinite(total)
    assert kl >= 0
    assert ce > 0
    expected = 0.5 * 4.0 * kl + 0.5 * ce
    assert torch.allclose(total, expected, atol=1e-5)
    same, kl_same, _ = distillation_loss(student, student, labels, temperature=1.5, alpha=1.0)
    assert float(kl_same.item()) == pytest.approx(0.0, abs=1e-5)
    assert torch.isfinite(same)


def test_distillation_loss_validation() -> None:
    logits = torch.randn(2, 3)
    labels = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError):
        distillation_loss(logits, logits, labels, temperature=0)
    with pytest.raises(ValueError):
        distillation_loss(logits, logits, labels, alpha=1.5)
    with pytest.raises(ValueError):
        distillation_loss(logits, torch.randn(2, 4), labels)


def test_distillation_trainer_freezes_teacher() -> None:
    teacher = MiniCausalLM(TransformerConfig(vocab_size=12, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=10))
    student = MiniCausalLM(TransformerConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=10))
    before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    generator = torch.Generator().manual_seed(4)
    trainer = DistillationTrainer(
        teacher,
        student,
        DistillationConfig(
            temperature=2.0,
            alpha=0.6,
            train=TrainConfig(steps=12, batch_size=8, lr=5e-3, warmup_steps=2, seed=1, log_every=4),
        ),
    )
    history = trainer.fit(lambda batch_size: shifted_lm_batch(batch_size, 6, 12, 1, generator))
    assert history.records
    for key, value in teacher.state_dict().items():
        assert torch.equal(value, before[key])
    assert all(not p.requires_grad for p in teacher.parameters())


def test_distillation_config_validation() -> None:
    with pytest.raises(ValueError):
        DistillationConfig(temperature=-1)
    with pytest.raises(ValueError):
        DistillationConfig(alpha=-0.1)
