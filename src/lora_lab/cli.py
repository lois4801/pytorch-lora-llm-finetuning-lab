"""Command-line entry point for the LoRA fine-tuning lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lora_lab.eval import run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-lab",
        description="PyTorch LoRA, int8 QLoRA, and knowledge-distillation benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark", help="Run the reproducible CPU benchmark.")
    bench.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/latest_results.json"),
        help="Where to write the JSON benchmark report.",
    )
    bench.add_argument("--seed", type=int, default=7, help="Deterministic seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        results = run_benchmark(args.output, seed=args.seed)
        summary = {
            "output": str(args.output),
            "lora_before_perplexity": results["lora"]["before"]["perplexity"],
            "lora_after_perplexity": results["lora"]["after"]["perplexity"],
            "trainable_percent": results["lora"]["parameters"]["trainable_percent"],
            "adapter_size_ratio": results["checkpoints"]["adapter_size_ratio"],
            "merge_latency_speedup": results["merge_latency"]["merge_latency_speedup"],
            "qlora_after_perplexity": results["qlora_int8"]["after"]["perplexity"],
            "student_distilled_perplexity": results["distillation"]["student_distilled"]["perplexity"],
        }
        json.dump(summary, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
