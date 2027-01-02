<div align="center">

<img src="assets/hero-banner.svg" alt="pytorch-lora-llm-finetuning-lab — Editorial Sand & Burnt Sienna" width="1000">

<br/>

[![CI](https://github.com/lois4801/pytorch-lora-llm-finetuning-lab/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/pytorch-lora-llm-finetuning-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-FAF5EF?style=flat-square&labelColor=B45309)
![Dependencies](https://img.shields.io/badge/dependencies-PyTorch-1E293B?style=flat-square)
![Tests](https://img.shields.io/badge/tests-40%20passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p><strong>PyTorch LoRA LLM Fine-Tuning Lab</strong> — From-scratch PyTorch LoRA linear layers, mini-transformer training, knowledge distillation, perplexity/evaluation harness, and benchmark CLI.</p>

</div>

---

## 1. Architecture & Workflow Visuals

### Visual 1: Architecture

<div align="center">
  <img src="docs/architecture.gif" alt="pytorch-lora-llm-finetuning-lab — Architecture" width="940">
</div>

**What this visual shows and why it matters:** Shows frozen base transformer weights paired with trainable low-rank LoRA A/B adapters, teacher-student distillation loss, weight merging, and evaluation benchmarking.

---

## 2. Why This Matters

Understanding parameter-efficient fine-tuning at the tensor level—rank decomposition, base-weight freezing, merge equivalence, and teacher-student distillation—separates engineers who can debug real training runs from wrapper users. This lab implements a clean, fast, CPU-testable PyTorch LoRA and distillation stack with 40 unit tests.

---

## 3. Module & Capability Matrix

| Module | Core Primitives | Guarantees & Failure Modes Handled |
| --- | --- | --- |
| `lora.py` | LoRA linear injection & weight merging | Low-rank A/B adaptation with frozen base weights and exact merge parity |
| `model.py / trainer.py` | Compact transformer & training loop | Deterministic gradient updates, checkpointing, and parameter-efficiency tracking |
| `distillation.py / eval.py` | KL-divergence distillation & eval metrics | Teacher-to-student distillation loss and evaluation harness |
| `cli.py` | lora-lab CLI | Runs training, distillation, and parameter-efficiency benchmarks from the command line |

---

## 4. Quickstart & Runnable Walkthrough

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
lora-lab --help
```

---

## Multi-Language Implementations (TypeScript, Go, Java, C, C# / .NET 8 & SQLite SQL)

Alongside the primary Python package in `src/`, this repository includes native, zero-dependency domain implementations of **LoRA Low-Rank Projection & Quantized Adapter Engine** under `implementations/` so engineering teams can adopt or benchmark the same core logic across polyglot stacks:

| Language / Runtime | Directory | Run / Verification Command |
| :--- | :--- | :--- |
| **TypeScript (Node 24)** | `implementations/typescript/` | `node --test implementations/typescript/index.test.ts` |
| **Go (1.21+)** | `implementations/go/` | `cd implementations/go && go test -v ./...` |
| **Java (21 LTS)** | `implementations/java/` | `cd implementations/java && javac CoreEngine.java CoreEngineTest.java && java CoreEngineTest` |
| **C (C11 / GCC)** | `implementations/c/` | `gcc -std=c11 -Wall -Wextra -Werror implementations/c/core.c implementations/c/test_core.c -lm -o /tmp/test_core && /tmp/test_core` |
| **C# / .NET 8 (xUnit)** | `implementations/csharp/` | `dotnet test implementations/csharp/CoreEngine.csproj` |
| **SQLite SQL** | `implementations/sql/` | `python3 -c "import sqlite3; c=sqlite3.connect(':memory:'); c.executescript(open('implementations/sql/schema.sql').read()); print('SQLite schema & seed OK')"` |

---

## 5. Verification & Quality Summary

| Check | Status | Details |
| --- | --- | --- |
| Automated Test Suite | Passing (`40` tests) | Covers core paths, boundary conditions, failure/recovery, adversarial inputs, and CLI smoke tests |
| Visual Identity | Bespoke Luxury Theme | `Editorial Sand & Burnt Sienna` animated SVG hero (`assets/hero-banner.svg`) + animated workflow visual(s) |
| Runtime Footprint | `PyTorch` | Deterministic, local-first execution with reproducible seeds |
| Security & IP Hygiene | Verified (`0` leaks) | Zero secrets, zero private URLs, zero external credentials — see [`SECURITY.md`](SECURITY.md) |

---

## 6. Security & Scope Boundary

This repository is strictly a **standalone, synthetic open-source reference kit** designed for reproducible engineering verification, architecture evaluation, and CI testing. It contains **no production credentials, no private endpoints, and no proprietary application internals**. See [`SECURITY.md`](SECURITY.md) for responsible disclosure guidelines and [`LICENSE`](LICENSE) for MIT licensing terms.
