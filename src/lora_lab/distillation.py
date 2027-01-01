"""Knowledge distillation from a frozen teacher language model to a student."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from lora_lab.trainer import BatchFn, PEFTTrainer, TrainConfig, TrainHistory, seed_everything


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine temperature-scaled KL soft targets with hard-label cross-entropy.

    loss = alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE(student, labels)

    Returns (total_loss, kl_term, ce_term).
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"logit shapes differ: student {tuple(student_logits.shape)} vs teacher {tuple(teacher_logits.shape)}"
        )

    vocab = student_logits.size(-1)
    student_flat = student_logits.reshape(-1, vocab)
    teacher_flat = teacher_logits.reshape(-1, vocab)
    label_flat = labels.reshape(-1)

    log_student = F.log_softmax(student_flat / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_flat / temperature, dim=-1)
    kl = F.kl_div(log_student, teacher_probs, reduction="batchmean")
    ce = F.cross_entropy(student_flat, label_flat)
    total = alpha * (temperature ** 2) * kl + (1.0 - alpha) * ce
    return total, kl, ce


@dataclass
class DistillationConfig:
    """Distillation hyperparameters layered on the PEFT trainer schedule."""

    temperature: float = 2.0
    alpha: float = 0.7
    train: TrainConfig | None = None

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.train is None:
            self.train = TrainConfig()


class DistillationTrainer:
    """Distill a frozen teacher MiniCausalLM into a smaller student."""

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        config: DistillationConfig,
    ) -> None:
        self.teacher = teacher
        self.student = student
        self.config = config
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)
        train_cfg = config.train
        if train_cfg is None:
            raise ValueError("training config is required")
        self.train_cfg = train_cfg
        trainable = [p for p in student.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("student has no trainable parameters")
        self.optimizer = torch.optim.AdamW(trainable, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        self.last_kl = 0.0
        self.last_ce = 0.0

    def fit(self, batch_fn: BatchFn) -> TrainHistory:
        seed_everything(self.train_cfg.seed)
        self.student.train()
        self.teacher.eval()
        history = TrainHistory()
        accum = self.train_cfg.grad_accum_steps
        self.optimizer.zero_grad(set_to_none=True)
        running = 0.0
        micro = 0
        last_grad_norm = 0.0

        for step in range(self.train_cfg.steps):
            lr = self._set_lr(step)
            input_ids, labels = batch_fn(self.train_cfg.batch_size)
            student_logits = self.student(input_ids)
            with torch.no_grad():
                teacher_logits = self.teacher(input_ids)
            loss, kl, ce = distillation_loss(
                student_logits,
                teacher_logits,
                labels,
                temperature=self.config.temperature,
                alpha=self.config.alpha,
            )
            (loss / accum).backward()
            running += float(loss.detach().item())
            micro += 1
            self.last_kl = float(kl.detach().item())
            self.last_ce = float(ce.detach().item())
            if micro % accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.student.parameters() if p.requires_grad],
                    self.train_cfg.max_grad_norm,
                )
                last_grad_norm = float(grad_norm.item())
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            if step % self.train_cfg.log_every == 0 or step == self.train_cfg.steps - 1:
                history.add(step, running / micro, lr, last_grad_norm)
                running = 0.0
                micro = 0
        self.student.eval()
        return history

    def _set_lr(self, step: int) -> float:
        from lora_lab.trainer import cosine_warmup_lr

        lr = cosine_warmup_lr(
            step,
            self.train_cfg.steps,
            self.train_cfg.warmup_steps,
            self.train_cfg.lr,
            self.train_cfg.min_lr,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr


# Re-export for callers that construct a hard-label baseline with the same loop.
__all__ = [
    "DistillationConfig",
    "DistillationTrainer",
    "PEFTTrainer",
    "distillation_loss",
]
