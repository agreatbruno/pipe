#!/usr/bin/env python3
"""Regression tests for UCI go searchmoves (root-only restrictions)."""
from __future__ import annotations
import argparse
import re
import sys
from pathlib import Path
from uci_process import UciProcess


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_search(uci: UciProcess, command: str, expected: str, label: str) -> list[str]:
    uci.send("ucinewgame")  # Clear TT and isolate each forced-root comparison.
    uci.send("position startpos")
    uci.send(command)
    lines = uci.until(lambda line: line.startswith("bestmove "), 15, f"bestmove: {label}")
    best = next(line.split()[1] for line in lines if line.startswith("bestmove "))
    require(best == expected, f"{label}: esperado {expected}, recebido {best}; linhas={lines[-12:]}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    engine = args.engine.expanduser().resolve()
    if not engine.is_file():
        parser.error(f"binário não encontrado: {engine}")

    uci = UciProcess([str(engine)])
    try:
        uci.send("uci")
        uci.until(lambda line: line == "uciok", 5, "uciok")
        uci.send("setoption name Threads value 1")
        uci.send("setoption name Hash value 16")
        uci.send("isready")
        uci.until(lambda line: line == "readyok", 5, "readyok")

        # Deliberately test the order used in the earlier diagnostic instruction.
        lines = run_search(uci, "go searchmoves e2e4 depth 3", "e2e4", "searchmoves before depth")
        require(any("searchmoves accepted=1" in line and "moves=e2e4" in line for line in lines),
                "missing accepted root-move diagnostic")
        require(any("bestmove_in_allowed=true" in line for line in lines),
                "engine did not verify root result against allowed set")
        print("PASS searchmoves before depth")

        lines = run_search(uci, "go depth 3 searchmoves d2d4", "d2d4", "searchmoves after depth")
        require(any("bestmove_in_allowed=true" in line for line in lines),
                "root restriction verification missing")
        print("PASS searchmoves after depth")

        uci.send("ucinewgame")
        uci.send("position startpos")
        uci.send("go depth 2 searchmoves e2e5")
        invalid = uci.until(lambda line: line.startswith("bestmove "), 5, "bestmove for all-illegal searchmoves")
        require(any("no legal root moves" in line for line in invalid),
                f"all-illegal list was not rejected: {invalid}")
        require(next(line.split()[1] for line in invalid if line.startswith("bestmove ")) == "0000",
                "all-illegal searchmoves must not fall back to unrestricted search")
        print("PASS rejects all-illegal root move list")

        lines = run_search(uci, "go depth 3 searchmoves e2e5 e2e4", "e2e4", "mixed legal/illegal searchmoves")
        require(any("searchmoves ignored_invalid=1" in line for line in lines),
                "invalid token diagnostic missing for mixed list")
        print("PASS ignores illegal tokens while enforcing remaining legal move")

        # Ensure the final node summary reports the actual total, not only the
        # last fully completed iterative-deepening iteration.
        uci.send("ucinewgame")
        uci.send("position startpos")
        uci.send("go nodes 64 searchmoves a2a3")
        limited = uci.until(lambda line: line.startswith("bestmove "), 10, "bestmove for node-limited searchmoves")
        summary = [line for line in limited if "search summary nodes=" in line]
        require(summary, f"final search summary missing: {limited}")
        m = re.search(r"search summary nodes=(\d+) completed_depth=(\d+)", summary[-1])
        require(m is not None, f"malformed final search summary: {summary[-1]}")
        require(int(m.group(1)) <= 64, f"global node limit exceeded: {summary[-1]}")
        require(next(line.split()[1] for line in limited if line.startswith("bestmove ")) == "a2a3",
                "node-limited fallback escaped root restriction")
        print("PASS final node accounting and restricted fallback")

        print("searchmoves regression: 5/5 passed")
        return 0
    finally:
        uci.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"searchmoves regression: FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
