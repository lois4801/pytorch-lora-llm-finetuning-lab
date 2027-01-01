"""From-scratch LoRA and int8 QLoRA-style adapters for frozen linear layers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _check_rank(rank: int, alpha: float, dropout: float) -> None:
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")


class LoRALinear(nn.Module):
    """Frozen nn.Linear plus a trainable low-rank update.

    The adapted map is:

        y = x W^T + b + (alpha / r) * dropout(x) A^T B^T

    A has shape (r, in_features) and is Kaiming-uniform initialized.
    B has shape (out_features, r) and is zero-initialized, so the
    adapter contributes exactly zero at the start of training.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check_rank(rank, alpha, dropout)
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)!r}")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = float(dropout)

        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.merged = False

    def delta_weight(self) -> torch.Tensor:
        """Return (alpha / r) * B @ A with the base weight layout."""
        return self.scaling * (self.lora_b @ self.lora_a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        if self.merged:
            return result
        dropped = self.dropout(x)
        update = dropped @ self.lora_a.transpose(0, 1) @ self.lora_b.transpose(0, 1)
        return result + self.scaling * update

    def merge_weights(self) -> None:
        """Fold the adapter into the frozen base weight for single-matmul inference."""
        if self.merged:
            return
        with torch.no_grad():
            self.base.weight.add_(self.delta_weight().to(dtype=self.base.weight.dtype))
        self.merged = True

    def unmerge_weights(self) -> None:
        """Remove a previously folded adapter and restore the original base weight."""
        if not self.merged:
            return
        with torch.no_grad():
            self.base.weight.sub_(self.delta_weight().to(dtype=self.base.weight.dtype))
        self.merged = False

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, merged={self.merged}"
        )


def symmetric_int8_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric int8 quantization.

    Returns (qweight, scale) where qweight is int8 with shape
    (out_features, in_features) and scale is float32 with shape
    (out_features, 1). Dequantization is qweight.float() * scale.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D weight matrix, got shape {tuple(weight.shape)}")
    weight_f = weight.detach().to(dtype=torch.float32)
    max_abs = weight_f.abs().amax(dim=1, keepdim=True)
    scale = (max_abs / 127.0).clamp_min(1e-12)
    qweight = torch.round(weight_f / scale).clamp(-127, 127).to(dtype=torch.int8)
    return qweight, scale


def dequantize_int8(qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Restore float32 weights from per-channel int8 storage."""
    if qweight.dtype != torch.int8:
        raise TypeError(f"qweight must be int8, got {qweight.dtype}")
    return qweight.to(dtype=torch.float32) * scale.to(dtype=torch.float32)


class Int8QuantizedLinear(nn.Module):
    """Frozen per-channel int8 linear base with optional FP32 LoRA adapters.

    This is genuine QLoRA mechanics on CPU or GPU: the base weight is stored
    as int8 plus a per-channel scale, dequantized for the matmul, and never
    updated. When rank is set, FP32 matrices A and B learn the low-rank
    residual. bitsandbytes is not required.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rank: int | None = None,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.ones(out_features, 1, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.bias = None

        self.rank = rank
        self.alpha = float(alpha)
        self.dropout_p = float(dropout)
        self.lora_a: nn.Parameter | None
        self.lora_b: nn.Parameter | None
        if rank is None:
            self.lora_a = None
            self.lora_b = None
            self.scaling = 0.0
            self.dropout: nn.Module = nn.Identity()
        else:
            _check_rank(rank, alpha, dropout)
            self.scaling = float(alpha) / float(rank)
            self.dropout = nn.Dropout(dropout)
            adapter_a = nn.Parameter(torch.empty(rank, in_features))
            adapter_b = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(adapter_a, a=math.sqrt(5))
            self.lora_a = adapter_a
            self.lora_b = adapter_b

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int | None = None,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> Int8QuantizedLinear:
        """Quantize an existing linear layer and optionally attach LoRA adapters."""
        module = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        qweight, scale = symmetric_int8_quantize(linear.weight)
        module.get_buffer("qweight").copy_(qweight)
        module.get_buffer("scale").copy_(scale)
        if linear.bias is not None and module.bias is not None:
            module.get_buffer("bias").copy_(linear.bias.detach().to(dtype=torch.float32))
        return module

    def dequantized_weight(self) -> torch.Tensor:
        return dequantize_int8(self.get_buffer("qweight"), self.get_buffer("scale"))

    def quantization_error(self, reference: torch.Tensor) -> float:
        """Mean absolute reconstruction error against a float reference weight."""
        restored = self.dequantized_weight()
        return float((restored - reference.detach().to(dtype=torch.float32)).abs().mean().item())

    def delta_weight(self) -> torch.Tensor:
        if self.lora_a is None or self.lora_b is None:
            return torch.zeros(
                self.out_features,
                self.in_features,
                dtype=torch.float32,
                device=self.get_buffer("qweight").device,
            )
        return self.scaling * (self.lora_b @ self.lora_a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantized_weight().to(dtype=x.dtype)
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        result = F.linear(x, weight, bias)
        if self.lora_a is None or self.lora_b is None:
            return result
        dropped = self.dropout(x)
        update = dropped @ self.lora_a.transpose(0, 1) @ self.lora_b.transpose(0, 1)
        return result + self.scaling * update

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, quantized=int8"
        )


def _parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        child = getattr(parent, part)
        if not isinstance(child, nn.Module):
            raise TypeError(f"{part} is not a module")
        parent = child
    return parent, parts[-1]


def inject_lora(
    model: nn.Module,
    target_modules: list[str] | tuple[str, ...],
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    quantize_base: bool = False,
) -> list[str]:
    """Replace matching nn.Linear children with LoRA or int8 QLoRA adapters.

    target_modules matches the final attribute name, for example
    ["q_proj", "v_proj"]. Returns the dotted names that were replaced.
    """
    if not target_modules:
        raise ValueError("target_modules must not be empty")
    targets = set(target_modules)
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in targets or not isinstance(module, nn.Linear):
            continue
        if quantize_base:
            wrapped: nn.Module = Int8QuantizedLinear.from_linear(
                module, rank=rank, alpha=alpha, dropout=dropout
            )
        else:
            wrapped = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        replacements.append((name, wrapped))

    for name, wrapped in replacements:
        parent, attr = _parent_and_attr(model, name)
        setattr(parent, attr, wrapped)
    mark_only_lora_trainable(model)
    return [name for name, _ in replacements]


def mark_only_lora_trainable(model: nn.Module) -> None:
    """Freeze every parameter except LoRA adapter matrices."""
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith("lora_a") or name.endswith("lora_b"))


def count_trainable_parameters(model: nn.Module) -> dict[str, float | int]:
    """Count trainable vs total parameters and the reduction versus full fine-tuning."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    trainable_pct = (100.0 * trainable / total) if total else 0.0
    reduction_pct = (100.0 * frozen / total) if total else 0.0
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "frozen_parameters": int(frozen),
        "trainable_percent": round(trainable_pct, 6),
        "parameter_reduction_percent": round(reduction_pct, 6),
    }


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a CPU copy of adapter tensors only."""
    state: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name.endswith("lora_a") or name.endswith("lora_b"):
            state[name] = param.detach().cpu().clone()
    return state


def save_lora_adapter(
    model: nn.Module,
    path: str | Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save adapter weights and a JSON config. Base weights are not stored."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    adapters = adapter_state_dict(model)
    if not adapters:
        raise ValueError("no LoRA adapter parameters found on model")
    payload_config: dict[str, Any] = dict(config or {})
    payload_config.setdefault("adapter_parameter_names", sorted(adapters))
    payload_config.setdefault(
        "adapter_parameter_count",
        int(sum(tensor.numel() for tensor in adapters.values())),
    )
    torch.save({"adapter_state": adapters, "config": payload_config}, destination)
    config_path = destination.with_suffix(".json")
    config_path.write_text(json.dumps(payload_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "adapter_path": str(destination),
        "config_path": str(config_path),
        "adapter_bytes": destination.stat().st_size,
        "config_bytes": config_path.stat().st_size,
        "adapter_tensors": len(adapters),
    }


def load_lora_adapter(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load adapter weights into an already-injected model. Returns the stored config."""
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "adapter_state" not in payload:
        raise ValueError(f"{source} is not a LoRA adapter checkpoint")
    adapter_state = payload["adapter_state"]
    if not isinstance(adapter_state, dict):
        raise ValueError("adapter_state must be a mapping")
    current = dict(model.named_parameters())
    missing = [name for name in adapter_state if name not in current]
    if missing:
        raise KeyError(f"adapter tensors not present on model: {missing}")
    with torch.no_grad():
        for name, tensor in adapter_state.items():
            target = current[name]
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError(
                    f"shape mismatch for {name}: model {tuple(target.shape)} vs checkpoint {tuple(tensor.shape)}"
                )
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("adapter config must be a mapping")
    return config
