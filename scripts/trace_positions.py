#!/usr/bin/env python3
"""Executa uma suíte de FENs em modo determinístico e preserva a saída UCI bruta.

Arquivo de entrada: uma linha por posição, `nome<TAB>FEN` ou apenas `FEN`.
Cada FEN precisa conter os seis campos completos.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
from uci_process import UciProcess


class UciEngine(UciProcess):
    def __init__(self, binary: Path):
        super().__init__([str(binary)])


def read_positions(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            name, fen = line.split("\t", 1)
        else:
            fen = line
            name = f"position-{number}"
        if len(fen.split()) != 6:
            raise ValueError(f"{path}:{number}: esperado FEN de seis campos; recebido: {fen!r}")
        rows.append((name.strip(), fen.strip()))
    if not rows:
        raise ValueError("a suíte não contém posições")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("positions", type=Path)
    ap.add_argument("--nodes", type=int, default=250_000)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--output", type=Path, default=Path("logs/position-traces.jsonl"))
    args = ap.parse_args()
    if args.nodes < 1 or args.hash < 1:
        ap.error("--nodes e --hash devem ser positivos")
    binary = args.engine.expanduser().resolve()
    if not binary.is_file():
        ap.error(f"binário não encontrado: {binary}")
    source = args.positions.expanduser().resolve()
    positions = read_positions(source)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    engine = UciEngine(binary)
    try:
        engine.send("uci")
        engine.until(lambda line: line == "uciok", 10, "uciok")
        engine.send(f"setoption name Threads value 1")
        engine.send(f"setoption name Hash value {args.hash}")
        engine.send("isready")
        engine.until(lambda line: line == "readyok", 10, "readyok")
        with args.output.open("w", encoding="utf-8") as out:
            for index, (name, fen) in enumerate(positions, 1):
                engine.send("ucinewgame")
                engine.send("position fen " + fen)
                engine.send("d")
                position_lines = engine.until(
                    lambda line: line.startswith("FEN: "), 10, f"FEN aceito para {name}"
                )
                diagnostics = [line for line in position_lines
                               if line.startswith("info string position:")]
                if diagnostics:
                    raise RuntimeError(f"Pipe rejeitou {name}: {diagnostics[-1]}")
                engine.send(f"go nodes {args.nodes}")
                lines = engine.until(lambda line: line.startswith("bestmove "), args.timeout, "bestmove")
                record = {
                    "index": index,
                    "name": name,
                    "fen": fen,
                    "nodes_limit": args.nodes,
                    "threads": 1,
                    "hash_mb": args.hash,
                    "engine_sha256": digest,
                    "uci_output": lines,
                    "bestmove": next((line for line in lines if line.startswith("bestmove ")), None),
                    "timestamp_unix": time.time(),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{index}/{len(positions)} {name}: {record['bestmove']}")
        print(f"Rastros salvos em {args.output}")
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
