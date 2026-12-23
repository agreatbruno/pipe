#!/usr/bin/env python3
"""Measure Pipe process startup/handshake latency without mixing search time."""
from __future__ import annotations
import argparse
import statistics
import sys
import time
from pathlib import Path
from uci_process import UciProcess


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()
    engine = args.engine.expanduser().resolve()
    if not engine.is_file():
        ap.error(f"engine não encontrada: {engine}")
    if args.runs < 3:
        ap.error("use ao menos 3 execuções")

    times = []
    for i in range(args.runs):
        start = time.perf_counter()
        proc = UciProcess([str(engine)])
        try:
            proc.send("uci")
            lines = proc.until(lambda line: line == "uciok", args.timeout, "uciok")
            handshake = time.perf_counter() - start
            proc.send("isready")
            proc.until(lambda line: line == "readyok", args.timeout, "readyok")
            times.append(handshake)
            print(f"run={i + 1} startup_to_uciok={handshake * 1000:.2f} ms")
        finally:
            proc.close()

    print("\nSTARTUP SUMMARY")
    print(f"runs={len(times)}")
    print(f"median_ms={statistics.median(times) * 1000:.2f}")
    print(f"p95_ms={percentile(times, 0.95) * 1000:.2f}")
    print(f"min_ms={min(times) * 1000:.2f}")
    print(f"max_ms={max(times) * 1000:.2f}")
    print("Includes process launch, Engine::new(), attack-table initialization and UCI handshake.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"startup benchmark failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
