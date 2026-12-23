#!/usr/bin/env python3
"""Diagnóstico de uma posição: avaliação estática e busca com orçamento explícito."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from uci_process import UciProcess


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("fen", help="FEN entre aspas")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--movetime-ms", type=int, default=180_000)
    budget.add_argument("--nodes", type=int)
    parser.add_argument("--hash", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    engine_path = args.engine.expanduser().resolve()
    if not engine_path.is_file():
        parser.error(f"binário não encontrado: {engine_path}")
    if len(args.fen.split()) != 6:
        parser.error("FEN deve conter exatamente seis campos")
    if args.hash < 1 or args.threads < 1:
        parser.error("Hash e Threads precisam ser positivos")
    if args.nodes is not None and args.nodes < 1:
        parser.error("--nodes precisa ser positivo")
    if args.nodes is None and (args.movetime_ms is None or args.movetime_ms < 1):
        parser.error("--movetime-ms precisa ser positivo")

    uci = UciProcess([str(engine_path)])
    try:
        uci.send("uci")
        handshake = uci.until(lambda line: line == "uciok", 10, "uciok")
        print("\n".join(handshake))
        uci.send(f"setoption name Hash value {args.hash}")
        uci.send(f"setoption name Threads value {args.threads}")
        uci.send("setoption name UseNN value false")
        uci.send("isready")
        uci.until(lambda line: line == "readyok", 10, "readyok")
        uci.send("ucinewgame")
        uci.send("position fen " + args.fen)
        uci.send("isready")
        setup = uci.until(lambda line: line == "readyok", 10, "readyok após FEN")
        errors = [line for line in setup if line.startswith("info string position:")]
        if errors:
            raise RuntimeError(errors[-1])
        uci.send("eval detail")
        evaluation = uci.until(lambda line: line.startswith("eval detail ") or line.startswith("eval nnue="),
                               10, "avaliação estática detalhada")
        print("\n=== AVALIAÇÃO ESTÁTICA ===")
        print("\n".join(evaluation))
        if args.nodes is not None:
            uci.send(f"go nodes {args.nodes}")
            label = f"go nodes {args.nodes}"
            timeout = max(30.0, args.nodes / 20_000.0)
        else:
            uci.send(f"go movetime {args.movetime_ms}")
            label = f"go movetime {args.movetime_ms}"
            timeout = args.movetime_ms / 1000.0 + 15.0
        print(f"\n=== BUSCA ({label}) ===")
        lines = uci.until(lambda line: line.startswith("bestmove "), timeout, "bestmove")
        print("\n".join(lines))
        return 0
    finally:
        uci.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Analyze FEN: erro: {exc}", file=sys.stderr)
        raise SystemExit(1)
