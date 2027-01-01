"""Deterministic PEFT training loop with accumulation, clipping, and cosine warmup."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch for reproducible CPU training."""
    random.seed(seed)
    torch.manual_seed(seed)


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Linear warmup followed by cosine decay to min_lr.

    step is zero-based. During warmup the learning rate rises from
    base_lr / warmup_steps to base_lr.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if step < 0:
        raise ValueError("step must be non-negative")
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


@dataclass
class TrainConfig:
    """Optimizer and schedule settings for the PEFT trainer."""

    steps: int = 200
    batch_size: int = 32
    lr: float = 3e-3
    min_lr: float = 1e-5
    warmup_steps: int = 20
    weight_decay: float = 0.0
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    seed: int = 7
    log_every: int = 10

    def __post_init__(self) -> None:
        if self.steps <= 0 or self.batch_size <= 0:
            raise ValueError("steps and batch_size must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


@dataclass
class TrainHistory:
    """Structured training history."""

    records: list[dict[str, float | int]] = field(default_factory=list)

    def add(self, step: int, loss: float, lr: float, grad_norm: float) -> None:
        self.records.append(
            {
                "step": int(step),
                "loss": round(float(loss), 6),
                "lr": round(float(lr), 8),
                "grad_norm": round(float(grad_norm), 6),
            }
        )

    def to_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.records, indent=2) + "\n", encoding="utf-8")


BatchFn = Callable[[int], tuple[torch.Tensor, torch.Tensor]]


class PEFTTrainer:
    """Train only parameters that require gradients.

    batch_fn(batch_size) returns (input_ids, labels). The model must expose
    loss(input_ids, labels).
    """

    def __init__(self, model: nn.Module, config: TrainConfig) -> None:
        self.model = model
        self.config = config
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("model has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    def _set_lr(self, step: int) -> float:
        lr = cosine_warmup_lr(
            step,
            self.config.steps,
            self.config.warmup_steps,
            self.config.lr,
            self.config.min_lr,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def fit(self, batch_fn: BatchFn) -> TrainHistory:
        seed_everything(self.config.seed)
        self.model.train()
        history = TrainHistory()
        accum = self.config.grad_accum_steps
        self.optimizer.zero_grad(set_to_none=True)
        running = 0.0
        micro = 0
        last_grad_norm = 0.0

        for step in range(self.config.steps):
            lr = self._set_lr(step)
            input_ids, labels = batch_fn(self.config.batch_size)
            loss = self.model.loss(input_ids, labels)  # type: ignore[operator]
            if not torch.is_tensor(loss):
                raise TypeError("model.loss must return a tensor")
            (loss / accum).backward()
            running += float(loss.detach().item())
            micro += 1
            if micro % accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.config.max_grad_norm,
                )
                last_grad_norm = float(grad_norm.item())
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            if step % self.config.log_every == 0 or step == self.config.steps - 1:
                history.add(step, running / micro, lr, last_grad_norm)
                running = 0.0
                micro = 0
        self.model.eval()
        return history

    def config_dict(self) -> dict[str, int | float]:
        return asdict(self.config)
