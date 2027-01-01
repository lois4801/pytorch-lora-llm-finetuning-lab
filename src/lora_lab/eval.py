"""Reproducible evaluation harness for LoRA, QLoRA, and distillation."""

from __future__ import annotations

import copy
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lora_lab.distillation import DistillationConfig, DistillationTrainer
from lora_lab.lora import (
    Int8QuantizedLinear,
    LoRALinear,
    count_trainable_parameters,
    inject_lora,
    load_lora_adapter,
    save_lora_adapter,
)
from lora_lab.model import MiniCausalLM, TransformerConfig
from lora_lab.trainer import PEFTTrainer, TrainConfig, seed_everything

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def arithmetic_sequences(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    step: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Deterministic modular arithmetic progressions used as a synthetic language."""
    starts = torch.randint(0, vocab_size, (batch_size, 1), generator=generator)
    offsets = torch.arange(seq_len).unsqueeze(0) * step
    return (starts + offsets) % vocab_size


def shifted_lm_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    step: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = arithmetic_sequences(batch_size, seq_len + 1, vocab_size, step, generator)
    return tokens[:, :-1], tokens[:, 1:]


@torch.no_grad()
def evaluate_lm(
    model: nn.Module,
    *,
    vocab_size: int,
    seq_len: int,
    step: int,
    batches: int = 8,
    batch_size: int = 64,
    seed: int = 123,
) -> dict[str, float]:
    """Return mean next-token loss and perplexity on the synthetic language."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    for _ in range(batches):
        inputs, labels = shifted_lm_batch(batch_size, seq_len, vocab_size, step, generator)
        loss = model.loss(inputs, labels)  # type: ignore[operator]
        losses.append(float(loss.item()))
    mean_loss = sum(losses) / len(losses)
    perplexity = math.exp(min(mean_loss, 20.0))
    return {"loss": round(mean_loss, 6), "perplexity": round(perplexity, 6)}


def _full_train(
    model: MiniCausalLM,
    *,
    vocab_size: int,
    seq_len: int,
    step: int,
    steps: int,
    lr: float,
    seed: int,
) -> None:
    generator = torch.Generator().manual_seed(seed + 99)

    def batch_fn(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return shifted_lm_batch(batch_size, seq_len, vocab_size, step, generator)

    trainer = PEFTTrainer(
        model,
        TrainConfig(
            steps=steps,
            batch_size=48,
            lr=lr,
            warmup_steps=max(1, steps // 10),
            grad_accum_steps=1,
            max_grad_norm=1.0,
            seed=seed,
            log_every=max(1, steps // 4),
        ),
    )
    trainer.fit(batch_fn)


def _checkpoint_bytes(payload: object) -> int:
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return int(buffer.getbuffer().nbytes)


def _merge_all(model: nn.Module, merge: bool) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            if merge:
                module.merge_weights()
            else:
                module.unmerge_weights()


def measure_merge_latency(
    model: nn.Module,
    input_ids: torch.Tensor,
    repeats: int = 40,
    warmup: int = 8,
) -> dict[str, float]:
    """Compare unmerged adapter inference against merged single-path inference."""
    model.eval()

    def _time(merged: bool) -> float:
        _merge_all(model, merged)
        with torch.no_grad():
            for _ in range(warmup):
                model(input_ids)
            start = time.perf_counter()
            for _ in range(repeats):
                model(input_ids)
            elapsed = time.perf_counter() - start
        return (elapsed / repeats) * 1000.0

    unmerged_ms = _time(False)
    merged_ms = _time(True)
    _merge_all(model, False)
    speedup = unmerged_ms / merged_ms if merged_ms > 0 else 0.0
    return {
        "unmerged_forward_ms": round(unmerged_ms, 6),
        "merged_forward_ms": round(merged_ms, 6),
        "merge_latency_speedup": round(speedup, 6),
        "repeats": repeats,
    }


def _count_buffers_int8(model: nn.Module) -> int:
    total = 0
    for module in model.modules():
        if isinstance(module, Int8QuantizedLinear):
            total += int(module.get_buffer("qweight").numel())
    return total


def run_benchmark(output_path: str | Path | None = None, seed: int = 7) -> dict[str, Any]:
    """Run the full CPU benchmark and optionally write JSON results."""
    seed_everything(seed)
    vocab_size = 32
    seq_len = 16
    source_step = 1
    target_step = 3

    base_config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=48,
        n_heads=4,
        n_layers=2,
        d_ff=96,
        max_seq_len=32,
        dropout=0.0,
        norm="rmsnorm",
        mlp="swiglu",
    )
    base = MiniCausalLM(base_config)
    _full_train(
        base,
        vocab_size=vocab_size,
        seq_len=seq_len,
        step=source_step,
        steps=180,
        lr=4e-3,
        seed=seed,
    )

    adapted = copy.deepcopy(base)
    before = evaluate_lm(
        adapted,
        vocab_size=vocab_size,
        seq_len=seq_len,
        step=target_step,
        seed=321,
    )

    replaced = inject_lora(adapted, TARGET_MODULES, rank=4, alpha=8.0, dropout=0.0)
    param_stats = count_trainable_parameters(adapted)

    generator = torch.Generator().manual_seed(seed + 5)

    def target_batch(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return shifted_lm_batch(batch_size, seq_len, vocab_size, target_step, generator)

    lora_history = PEFTTrainer(
        adapted,
        TrainConfig(
            steps=220,
            batch_size=48,
            lr=8e-3,
            warmup_steps=20,
            grad_accum_steps=2,
            max_grad_norm=1.0,
            seed=seed,
            log_every=20,
        ),
    ).fit(target_batch)

    after = evaluate_lm(
        adapted,
        vocab_size=vocab_size,
        seq_len=seq_len,
        step=target_step,
        seed=321,
    )

    # Merge equivalence on the trained adapter.
    adapted.eval()
    probe_gen = torch.Generator().manual_seed(11)
    probe, _ = shifted_lm_batch(8, seq_len, vocab_size, target_step, probe_gen)
    with torch.no_grad():
        unmerged_logits = adapted(probe).detach().clone()
    _merge_all(adapted, True)
    with torch.no_grad():
        merged_logits = adapted(probe).detach().clone()
    merge_max_abs = float((unmerged_logits - merged_logits).abs().max().item())
    _merge_all(adapted, False)
    with torch.no_grad():
        restored_logits = adapted(probe).detach().clone()
    unmerge_max_abs = float((unmerged_logits - restored_logits).abs().max().item())

    latency = measure_merge_latency(adapted, probe)

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        adapter_path = tmp_path / "adapter.pt"
        saved = save_lora_adapter(
            adapted,
            adapter_path,
            config={
                "rank": 4,
                "alpha": 8.0,
                "target_modules": list(TARGET_MODULES),
                "base_model": "MiniCausalLM",
            },
        )
        full_bytes = _checkpoint_bytes(adapted.state_dict())
        adapter_bytes = int(saved["adapter_bytes"]) + int(saved["config_bytes"])

        reloaded = copy.deepcopy(base)
        inject_lora(reloaded, TARGET_MODULES, rank=4, alpha=8.0, dropout=0.0)
        load_lora_adapter(reloaded, adapter_path)
        reload_eval = evaluate_lm(
            reloaded,
            vocab_size=vocab_size,
            seq_len=seq_len,
            step=target_step,
            seed=321,
        )

    # QLoRA-style int8 base adaptation on the same target task.
    qlora = copy.deepcopy(base)
    q_replaced = inject_lora(
        qlora,
        TARGET_MODULES,
        rank=4,
        alpha=8.0,
        dropout=0.0,
        quantize_base=True,
    )
    q_before = evaluate_lm(
        qlora,
        vocab_size=vocab_size,
        seq_len=seq_len,
        step=target_step,
        seed=321,
    )
    q_generator = torch.Generator().manual_seed(seed + 5)
    q_history = PEFTTrainer(
        qlora,
        TrainConfig(
            steps=220,
            batch_size=48,
            lr=8e-3,
            warmup_steps=20,
            grad_accum_steps=2,
            max_grad_norm=1.0,
            seed=seed,
            log_every=20,
        ),
    ).fit(lambda batch_size: shifted_lm_batch(batch_size, seq_len, vocab_size, target_step, q_generator))
    q_after = evaluate_lm(
        qlora,
        vocab_size=vocab_size,
        seq_len=seq_len,
        step=target_step,
        seed=321,
    )
    q_params = count_trainable_parameters(qlora)

    # Distillation: larger teacher trained on the target language, smaller student.
    teacher_config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=3,
        d_ff=128,
        max_seq_len=32,
    )
    student_config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=32,
    )
    teacher = MiniCausalLM(teacher_config)
    _full_train(
        teacher,
        vocab_size=vocab_size,
        seq_len=seq_len,
        step=target_step,
        steps=180,
        lr=4e-3,
        seed=seed + 1,
    )
    teacher.eval()

    student = MiniCausalLM(student_config)
    student_baseline = copy.deepcopy(student)
    distill_gen = torch.Generator().manual_seed(seed + 17)
    DistillationTrainer(
        teacher,
        student,
        DistillationConfig(
            temperature=2.0,
            alpha=0.7,
            train=TrainConfig(
                steps=180,
                batch_size=48,
                lr=4e-3,
                warmup_steps=15,
                seed=seed + 2,
                log_every=30,
            ),
        ),
    ).fit(lambda batch_size: shifted_lm_batch(batch_size, seq_len, vocab_size, target_step, distill_gen))

    baseline_gen = torch.Generator().manual_seed(seed + 17)
    PEFTTrainer(
        student_baseline,
        TrainConfig(
            steps=180,
            batch_size=48,
            lr=4e-3,
            warmup_steps=15,
            seed=seed + 2,
            log_every=30,
        ),
    ).fit(lambda batch_size: shifted_lm_batch(batch_size, seq_len, vocab_size, target_step, baseline_gen))

    teacher_metrics = evaluate_lm(
        teacher, vocab_size=vocab_size, seq_len=seq_len, step=target_step, seed=321
    )
    student_metrics = evaluate_lm(
        student, vocab_size=vocab_size, seq_len=seq_len, step=target_step, seed=321
    )
    baseline_metrics = evaluate_lm(
        student_baseline, vocab_size=vocab_size, seq_len=seq_len, step=target_step, seed=321
    )

    loss_reduction = before["loss"] - after["loss"]
    loss_reduction_pct = (100.0 * loss_reduction / before["loss"]) if before["loss"] else 0.0

    results: dict[str, Any] = {
        "seed": seed,
        "device": "cpu",
        "torch_version": torch.__version__,
        "task": {
            "name": "modular_arithmetic_language_shift",
            "vocab_size": vocab_size,
            "sequence_length": seq_len,
            "source_step": source_step,
            "target_step": target_step,
            "provenance": "deterministic_synthetic",
        },
        "lora": {
            "rank": 4,
            "alpha": 8.0,
            "target_modules": list(TARGET_MODULES),
            "injected_modules": replaced,
            "before": before,
            "after": after,
            "loss_reduction": round(loss_reduction, 6),
            "loss_reduction_percent": round(loss_reduction_pct, 6),
            "parameters": param_stats,
            "merge_max_abs_diff": merge_max_abs,
            "unmerge_restore_max_abs_diff": unmerge_max_abs,
            "adapter_reload_perplexity": reload_eval["perplexity"],
            "history_tail": lora_history.records[-1] if lora_history.records else {},
        },
        "checkpoints": {
            "full_model_bytes": full_bytes,
            "adapter_plus_config_bytes": adapter_bytes,
            "adapter_size_ratio": round(adapter_bytes / full_bytes, 6) if full_bytes else 0.0,
            "disk_savings_percent": round(100.0 * (1.0 - adapter_bytes / full_bytes), 6) if full_bytes else 0.0,
        },
        "merge_latency": latency,
        "qlora_int8": {
            "injected_modules": q_replaced,
            "quantized_base_weights": _count_buffers_int8(qlora),
            "before": q_before,
            "after": q_after,
            "loss_reduction": round(q_before["loss"] - q_after["loss"], 6),
            "parameters": q_params,
            "history_tail": q_history.records[-1] if q_history.records else {},
        },
        "distillation": {
            "temperature": 2.0,
            "alpha": 0.7,
            "teacher": teacher_metrics,
            "student_distilled": student_metrics,
            "student_hard_label_baseline": baseline_metrics,
            "teacher_parameters": int(sum(p.numel() for p in teacher.parameters())),
            "student_parameters": int(sum(p.numel() for p in student.parameters())),
        },
    }

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results
