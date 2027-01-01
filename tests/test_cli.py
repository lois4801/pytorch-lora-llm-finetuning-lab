"""CLI, evaluation, and package smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lora_lab import __version__
from lora_lab.cli import main
from lora_lab.eval import arithmetic_sequences, evaluate_lm, run_benchmark
from lora_lab.model import MiniCausalLM, TransformerConfig


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_arithmetic_sequences_follow_step() -> None:
    generator = torch.Generator().manual_seed(0)
    tokens = arithmetic_sequences(4, 6, 10, 3, generator)
    diffs = (tokens[:, 1:] - tokens[:, :-1]) % 10
    assert torch.equal(diffs, torch.full_like(diffs, 3))


def test_evaluate_lm_returns_perplexity() -> None:
    model = MiniCausalLM(TransformerConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=10))
    metrics = evaluate_lm(model, vocab_size=12, seq_len=6, step=1, batches=2, batch_size=4)
    assert metrics["loss"] > 0
    assert metrics["perplexity"] > 1


def test_cli_benchmark_writes_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "latest_results.json"
    code = main(["benchmark", "--output", str(output), "--seed", "7"])
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["lora"]["after"]["loss"] < payload["lora"]["before"]["loss"]
    assert payload["lora"]["parameters"]["trainable_percent"] < 10
    assert payload["lora"]["merge_max_abs_diff"] < 1e-4
    assert payload["checkpoints"]["adapter_plus_config_bytes"] < payload["checkpoints"]["full_model_bytes"]
    assert payload["qlora_int8"]["after"]["loss"] < payload["qlora_int8"]["before"]["loss"]
    assert "student_distilled" in payload["distillation"]


def test_cli_requires_command() -> None:
    with pytest.raises(SystemExit):
        main([])


def test_run_benchmark_without_output() -> None:
    results = run_benchmark(None, seed=7)
    assert results["device"] == "cpu"
    assert results["lora"]["injected_modules"]
