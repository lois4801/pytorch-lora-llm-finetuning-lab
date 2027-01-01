<div align="center">

<img src="docs/banner.svg" alt="PyTorch LoRA LLM Fine-Tuning Lab — Cobalt Sapphire and Electric Coral" width="1000">

<br/>

[![CI](https://github.com/lois4801/pytorch-lora-llm-finetuning-lab/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/pytorch-lora-llm-finetuning-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3B82F6?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-F97316?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p>A from-scratch PyTorch lab for <strong>LoRA</strong>, <strong>int8 QLoRA-style adapters</strong>, compact causal language-model training, and <strong>knowledge distillation</strong>. Every number below comes from a deterministic CPU benchmark.</p>

</div>

## What this repository proves

This lab implements parameter-efficient fine-tuning without wrapping a third-party PEFT library:

1. **LoRA from scratch.** `LoRALinear` freezes a base `nn.Linear`, initializes `A` with Kaiming uniform, and zero-initializes `B` so the adapter starts as an exact identity update. `merge_weights()` and `unmerge_weights()` are checked for numerical equivalence.
2. **QLoRA mechanics on CPU.** `Int8QuantizedLinear` stores per-output-channel symmetric int8 weights plus scales, dequantizes them for the matmul, and trains FP32 LoRA adapters on top. bitsandbytes and CUDA are not required.
3. **A compact decoder-only transformer.** `MiniCausalLM` includes token and positional embeddings, causal multi-head attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`), SwiGLU or GELU MLPs, and RMSNorm or LayerNorm. `MiniSequenceClassifier` adds a pooled classification head.
4. **Training and distillation.** The PEFT trainer uses gradient accumulation, gradient clipping, cosine warmup/decay, and deterministic seeding. `DistillationTrainer` keeps a larger teacher frozen and trains a smaller student with `alpha * T^2 * KL + (1 - alpha) * CE`.

All corpora are deterministic synthetic modular-arithmetic sequences. They are a controlled language-shift task, not a claim about external production data.

## Animated architecture

<p align="center">
  <img src="docs/architecture.gif" alt="Animated LoRA, int8 QLoRA, merge, distillation, and benchmark flow" width="1000">
</p>

The animation sweeps an eased highlight across five stages: frozen base, LoRA A/B adapters (including the optional int8 base), weight merge, teacher-to-student distillation, and benchmark evaluation. Sapphire and coral pulses travel along the connectors, and the footer shows the measured benchmark.

```mermaid
flowchart LR
    BASE["Frozen FP32 base<br/>MiniCausalLM"] --> LORA["LoRA A / B<br/>rank 4"]
    INT8["Int8 per-channel base"] --> QLORA["FP32 adapters<br/>QLoRA-style"]
    LORA --> MERGE["Merge / unmerge<br/>W + (alpha/r) B A"]
    QLORA --> ADAPT["Adapter-only checkpoint"]
    MERGE --> EVAL["Benchmark eval<br/>perplexity, size, latency"]
    TEACHER["Frozen teacher"] --> STUDENT["Smaller student"]
    STUDENT --> DIST["T^2 KL + CE"]
    DIST --> EVAL
    ADAPT --> EVAL

    classDef slate fill:#0F172A,stroke:#64748B,color:#E2E8F0
    classDef sapphire fill:#1E3A8A,stroke:#3B82F6,color:#F8FAFC
    classDef coral fill:#7C2D12,stroke:#F97316,color:#FFF7ED
    class BASE,INT8,TEACHER slate
    class LORA,MERGE,EVAL sapphire
    class QLORA,ADAPT,STUDENT,DIST coral
```

## Measured benchmark

Command: `python -m lora_lab.cli benchmark`

Source of truth: [`benchmarks/latest_results.json`](benchmarks/latest_results.json). Seed `7`, CPU, deterministic synthetic language shift (source step `+1`, target step `+3`, vocab `32`, sequence length `16`).

| Metric | Measured value |
|---|---:|
| LoRA perplexity before adaptation | 6686.385110 |
| LoRA perplexity after adaptation | 5.793097 |
| LoRA loss before / after | 8.807829 / 1.756667 |
| LoRA loss reduction | 7.051162 (80.055619%) |
| Trainable parameters | 3,072 / 52,464 (5.855444%) |
| Parameter reduction vs full fine-tuning | 94.144556% |
| Merge max absolute logit difference | 3.635883331298828e-06 |
| Unmerge restore max absolute difference | 2.86102294921875e-06 |
| Full model checkpoint | 223,348 bytes |
| Adapter checkpoint + JSON config | 18,555 bytes |
| Adapter / full checkpoint ratio | 0.083077 |
| Disk savings from adapter-only storage | 91.692337% |
| Unmerged forward latency | 1.729346 ms |
| Merged forward latency | 1.393696 ms |
| Merge latency speedup | 1.240834x |
| Int8 QLoRA perplexity before / after | 6687.261955 / 1.781017 |
| Int8 QLoRA trainable parameters | 3,072 / 34,032 (9.026798%) |
| Teacher perplexity | 1.005864 |
| Distilled student perplexity | 1.009209 |
| Hard-label student baseline perplexity | 1.031637 |
| Teacher / student parameters | 127,424 / 12,384 |

Latency is wall-clock on the machine that produced the committed JSON and can vary by CPU. Loss, perplexity, parameter counts, merge error, and checkpoint sizes are deterministic for this seed.

The pretrained base is fitted to the source progression, so its target-task perplexity is very high before adaptation. LoRA and int8 QLoRA then train only the rank-4 attention adapters on the shifted target language.

## Quickstart

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

ruff check src tests
mypy src
pytest --cov=lora_lab --cov-report=term-missing --cov-fail-under=85
python -m lora_lab.cli benchmark
```

Docker (CPU PyTorch, non-root):

```bash
docker build -t pytorch-lora-llm-finetuning-lab .
docker run --rm pytorch-lora-llm-finetuning-lab
```

## Design notes and trade-offs

- **Why a small transformer.** A compact `MiniCausalLM` keeps CI on CPU PyTorch fast while still exercising real attention projections, causal masking, and next-token loss.
- **Why zero-init `B`.** The product `B A` is zero at step 0, so injecting LoRA does not change the pretrained function before training.
- **Merge is an inference optimization.** Merged and unmerged forwards match within a few millionths. Merging removes the extra low-rank matmuls. The measured speedup on this tiny model is modest (`1.24x`) because fixed overhead dominates small matrix multiplies.
- **Int8 is symmetric and per output channel.** Reconstruction error is bounded by half a quantization step. The quantized weights are buffers, so they are frozen and are not optimizer parameters. QLoRA here means int8 base plus FP32 adapters, not a bitsandbytes NF4 kernel.
- **Adapter checkpoints omit the base.** Only `lora_a` and `lora_b` tensors plus a JSON config are saved, which is why the adapter artifact is about 8.3% of the full state dict on this model.
- **Distillation uses soft and hard targets.** Temperature `2.0` and `alpha = 0.7` weight the teacher distribution more heavily than hard labels. On this synthetic task the distilled student reaches perplexity `1.009209`, slightly better than the hard-label student baseline `1.031637`, and close to the teacher `1.005864`.

## Layout

```text
src/lora_lab/lora.py          LoRALinear, Int8QuantizedLinear, injection, adapter I/O
src/lora_lab/model.py         MiniCausalLM and MiniSequenceClassifier
src/lora_lab/trainer.py       PEFT trainer, cosine warmup, gradient accumulation
src/lora_lab/distillation.py  Temperature-scaled knowledge distillation
src/lora_lab/eval.py          Before/after evaluation and benchmark writer
src/lora_lab/cli.py           python -m lora_lab.cli benchmark
benchmarks/latest_results.json
docs/banner.svg
docs/architecture.gif
```

## License

MIT. Copyright (c) 2026 Jay Lois.
