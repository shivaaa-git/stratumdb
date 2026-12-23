#!/usr/bin/env python3
"""Standalone YCSB benchmark runner for StratumDB."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from stratumdb.benchmark import (
    add_benchmark_arguments,
    benchmark_config_from_args,
    format_benchmark_report,
    run_ycsb_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``benchmarks/ycsb_bench.py``."""
    parser = argparse.ArgumentParser(
        prog="ycsb_bench",
        description=(
            "Run YCSB workloads, Bloom ON/OFF point-read latency comparisons, "
            "and write amplification measurements against StratumDB."
        ),
    )
    add_benchmark_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse benchmark arguments, run YCSB suite, and print metrics."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        cfg = benchmark_config_from_args(args)
        report = run_ycsb_benchmark(cfg, db_dir=args.db_dir)
    except (OSError, TypeError, ValueError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_benchmark_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
