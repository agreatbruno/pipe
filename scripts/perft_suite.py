#!/usr/bin/env python3
"""Runs canonical perft positions through Pipe's built-in UCI `perft` command."""
from __future__ import annotations
import argparse
import re
import subprocess
from pathlib import Path
from uci_process import UciProcess

POSITIONS = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     [20, 400, 8902, 197281, 4865609]),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     [48, 2039, 97862, 4085603]),
    ("position3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     [14, 191, 2812, 43238]),
    ("position4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     [6, 264, 9467, 422333]),
    ("position5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     [44, 1486, 62379, 2103487]),
    ("position6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
     [46, 2079, 89890, 3894594]),
]

class Engine(UciProcess):
    def __init__(self, cmd: str):
        super().__init__([cmd])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", type=Path)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--positions", nargs="*", help="nomes exatos; padrão: todas")
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()
    engine_path = str(args.engine.expanduser().resolve())
    chosen = [p for p in POSITIONS if not args.positions or p[0] in args.positions]
    if not chosen:
        ap.error("nenhuma posição selecionada")
    e = Engine(engine_path)
    failures = 0
    try:
        e.send("uci"); e.until(lambda x: x == "uciok", 10, "uciok")
        e.send("isready"); e.until(lambda x: x == "readyok", 10, "readyok")
        for name, fen, expected in chosen:
            for depth in range(1, min(args.max_depth, len(expected)) + 1):
                e.send("position fen " + fen)
                e.send("d")
                accepted = e.until(lambda x: x.startswith("FEN: "), 10, "FEN")
                diagnostics = [x for x in accepted if x.startswith("info string position:")]
                if diagnostics:
                    raise RuntimeError(f"Pipe rejeitou a posição {name}: {diagnostics[-1]}")
                e.send(f"perft {depth}")
                lines = e.until(lambda x: x.startswith("Nodes searched:"), args.timeout, "Nodes searched")
                match = re.search(r"Nodes searched:\s*(\d+)", lines[-1])
                actual = int(match.group(1)) if match else -1
                target = expected[depth - 1]
                status = "OK" if actual == target else "FAIL"
                print(f"{status:4} {name:10} depth={depth} actual={actual} expected={target}")
                if actual != target:
                    failures += 1
        print(f"Resumo: {len(chosen)} posições, falhas={failures}")
        return 1 if failures else 0
    finally:
        e.close()

if __name__ == "__main__":
    raise SystemExit(main())
