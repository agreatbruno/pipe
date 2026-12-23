#!/usr/bin/env python3
"""Executa uma suíte EPD (bm/am ou bm #N) contra um engine UCI.

Requer python-chess; recomendado instalar em .venv (ver README.md).
O teste usa go nodes para tornar o orçamento de busca reproduzível.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    import chess
except ImportError as exc:  # pragma: no cover - environment dependent
    raise SystemExit(
        "Dependência ausente: python-chess. Crie .venv, ative-a e execute: python -m pip install python-chess"
    ) from exc

from uci_process import UciProcess

MATE_RE = re.compile(r"\bbm\s+#(\d+)\s*;", re.IGNORECASE)
ID_RE = re.compile(r'\bid\s+"([^"]+)"', re.IGNORECASE)


def parse_epd_line(raw: str, line_number: int) -> dict[str, Any] | None:
    text = raw.strip()
    if not text or text.startswith("#"):
        return None
    fields = text.split()
    if len(fields) < 4:
        raise ValueError(f"linha {line_number}: EPD precisa de ao menos 4 campos FEN")
    fen = " ".join(fields[:4]) + " 0 1"
    name_match = ID_RE.search(text)
    name = name_match.group(1) if name_match else f"epd-line-{line_number}"

    mate_match = MATE_RE.search(text)
    if mate_match:
        board = chess.Board(fen)
        return {"line": line_number, "name": name, "fen": board.fen(en_passant="fen"),
                "kind": "mate", "mate_in": int(mate_match.group(1)),
                "best_moves": [], "avoid_moves": []}

    board = chess.Board()
    operations = board.set_epd(text)
    best_moves = operations.get("bm") or []
    avoid_moves = operations.get("am") or []
    if not isinstance(best_moves, list):
        best_moves = [best_moves]
    if not isinstance(avoid_moves, list):
        avoid_moves = [avoid_moves]
    best_uci = [m.uci() for m in best_moves if isinstance(m, chess.Move)]
    avoid_uci = [m.uci() for m in avoid_moves if isinstance(m, chess.Move)]
    if best_uci:
        kind = "bestmove"
    elif avoid_uci:
        kind = "avoid"
    else:
        kind = "unscored"
    return {"line": line_number, "name": name, "fen": board.fen(en_passant="fen"),
            "kind": kind, "mate_in": None, "best_moves": best_uci,
            "avoid_moves": avoid_uci}


def parse_info(lines: list[str]) -> dict[str, Any]:
    info_lines = [line for line in lines if line.startswith("info ")]
    if not info_lines:
        return {"depth": None, "seldepth": None, "nodes": None, "score_type": None,
                "score": None, "pv": []}
    line = info_lines[-1]
    tokens = line.split()
    def value_after(key: str):
        try:
            return tokens[tokens.index(key) + 1]
        except (ValueError, IndexError):
            return None
    score_type = score = None
    try:
        index = tokens.index("score")
        score_type = tokens[index + 1]
        score = int(tokens[index + 2])
    except (ValueError, IndexError):
        pass
    pv: list[str] = []
    if "pv" in tokens:
        pv = tokens[tokens.index("pv") + 1:]
    return {
        "depth": _as_int(value_after("depth")),
        "seldepth": _as_int(value_after("seldepth")),
        "nodes": _as_int(value_after("nodes")),
        "nps": _as_int(value_after("nps")),
        "time_ms": _as_int(value_after("time")),
        "score_type": score_type,
        "score": score,
        "pv": pv,
        "last_info": line,
    }


def _as_int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("epd", type=Path)
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--hash", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--limit", type=int, default=0, help="máximo de posições (0 = todas)")
    parser.add_argument("--filter", default="", help="executa apenas IDs que contêm este texto")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.nodes < 1 or args.hash < 1 or args.threads < 1:
        parser.error("--nodes, --hash e --threads precisam ser positivos")
    binary = args.engine.expanduser().resolve()
    source = args.epd.expanduser().resolve()
    if not binary.is_file():
        parser.error(f"binário não encontrado: {binary}")
    if not source.is_file():
        parser.error(f"EPD não encontrado: {source}")

    positions = []
    for number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        parsed = parse_epd_line(raw, number)
        if parsed is None:
            continue
        if args.filter and args.filter.casefold() not in parsed["name"].casefold():
            continue
        if parsed["kind"] != "unscored":
            positions.append(parsed)
    if args.limit:
        positions = positions[:args.limit]
    if not positions:
        parser.error("nenhuma posição elegível foi encontrada")

    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    output = args.output or Path("logs") / f"tactical-{source.stem}-{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    engine = UciProcess([str(binary)])
    counts = {"pass": 0, "fail": 0, "mate_found": 0, "unscored": 0}
    start = time.monotonic()
    try:
        engine.send("uci")
        engine.until(lambda line: line == "uciok", 10, "uciok")
        engine.send(f"setoption name Threads value {args.threads}")
        engine.send(f"setoption name Hash value {args.hash}")
        engine.send("isready")
        engine.until(lambda line: line == "readyok", 10, "readyok")

        with output.open("w", encoding="utf-8") as stream:
            for index, position in enumerate(positions, 1):
                engine.send("ucinewgame")
                engine.send("position fen " + position["fen"])
                engine.send("isready")
                setup = engine.until(lambda line: line == "readyok", 10, "readyok após posição")
                errors = [line for line in setup if line.startswith("info string position:")]
                if errors:
                    raise RuntimeError(f"Pipe rejeitou {position['name']}: {errors[-1]}")

                engine.send(f"go nodes {args.nodes}")
                lines = engine.until(lambda line: line.startswith("bestmove "), args.timeout, "bestmove")
                bestmove_line = next(line for line in lines if line.startswith("bestmove "))
                bestmove = bestmove_line.split()[1]
                info = parse_info(lines)

                if position["kind"] == "mate":
                    found = info["score_type"] == "mate" and info["score"] is not None \
                        and 0 < info["score"] <= position["mate_in"]
                    status = "MATE_FOUND" if found else "FAIL"
                    counts["mate_found" if found else "fail"] += 1
                elif position["kind"] == "bestmove":
                    found = bestmove in position["best_moves"]
                    status = "PASS" if found else "FAIL"
                    counts["pass" if found else "fail"] += 1
                elif position["kind"] == "avoid":
                    found = bestmove not in position["avoid_moves"]
                    status = "PASS_AVOID" if found else "FAIL_AVOID"
                    counts["pass" if found else "fail"] += 1
                else:
                    status = "UNSCORED"
                    counts["unscored"] += 1

                record = {
                    "index": index,
                    "source_line": position["line"],
                    "id": position["name"],
                    "kind": position["kind"],
                    "fen": position["fen"],
                    "nodes_limit": args.nodes,
                    "hash_mb": args.hash,
                    "threads": args.threads,
                    "engine_sha256": digest,
                    "bestmove": bestmove,
                    "expected_bestmoves": position["best_moves"],
                    "forbidden_moves": position["avoid_moves"],
                    "mate_in": position["mate_in"],
                    "status": status,
                    "info": info,
                    "uci_tail": lines[-30:],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                detail = f"bestmove={bestmove}"
                if info["score_type"]:
                    detail += f" score={info['score_type']} {info['score']}"
                print(f"{index}/{len(positions)} {status:11s} {position['name']}: {detail}", flush=True)
    finally:
        engine.close()

    elapsed = time.monotonic() - start
    total = counts["pass"] + counts["fail"] + counts["mate_found"]
    print("\nResumo da suíte:")
    print(f"  posições: {len(positions)}")
    print(f"  melhores lances/evitações corretos: {counts['pass']}")
    print(f"  mates encontrados no limite: {counts['mate_found']}")
    print(f"  falhas: {counts['fail']}")
    print(f"  sem critério bm/am/mate: {counts['unscored']}")
    print(f"  tempo: {elapsed:.1f}s")
    print(f"  log: {output}")
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Tactical suite: erro: {exc}", file=sys.stderr)
        raise SystemExit(1)
