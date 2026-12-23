#!/usr/bin/env python3
"""Run the canonical Pipe 1 search-trace matrix requested by the Grok audit.

The engine must be built with `--features trace-search`. Each case starts with
`ucinewgame`, so transposition-table state cannot leak between root commands.
Results are appended to a JSONL file as each case finishes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from uci_process import UciProcess

FEN = "rn1qr1k1/1p2bppp/p3p3/3pP3/P2P1B2/2RB1Q1P/1P3PP1/R5K1 w - - 0 1"
ROOT_CASES: tuple[tuple[str, ...], ...] = (
    ("d3h7",),
    ("f4e3",),
    (),
    ("d3h7", "f4e3"),
    ("f4e3", "d3h7"),
)
TRACE_PREFIX = "info string trace "


def key_values(line: str) -> dict[str, str]:
    """Parse whitespace-separated key=value fields from a trace line."""
    values: dict[str, str] = {}
    for field in line.split()[3:]:
        if "=" in field:
            key, value = field.split("=", 1)
            values[key] = value
    return values


def make_go(depth: int, moves: tuple[str, ...]) -> str:
    if moves:
        return f"go depth {depth} searchmoves {' '.join(moves)}"
    return f"go depth {depth}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path, help="binário Pipe 1 compilado com trace-search")
    parser.add_argument(
        "--output", type=Path,
        default=Path("reports/grok_search_trace.jsonl"),
        help="arquivo JSONL de saída (padrão: reports/grok_search_trace.jsonl)",
    )
    parser.add_argument("--hashes", nargs="+", type=int, default=[16, 256],
                        help="tamanhos Hash em MiB (padrão: 16 256)")
    parser.add_argument("--depths", nargs="+", type=int, default=[16, 20],
                        help="profundidades fixas (padrão: 16 20)")
    parser.add_argument("--threads", type=int, default=1,
                        help="mantido em 1 para atribuição inequívoca dos nós")
    parser.add_argument("--timeout-s", type=float, default=900.0,
                        help="timeout individual de cada busca (padrão: 900 s)")
    args = parser.parse_args()

    engine_path = args.engine.expanduser().resolve()
    if not engine_path.is_file():
        parser.error(f"binário não encontrado: {engine_path}")
    if args.threads != 1:
        parser.error("este diagnóstico exige --threads 1")
    if not args.hashes or any(value < 1 for value in args.hashes):
        parser.error("todos os valores Hash precisam ser positivos")
    if not args.depths or any(value < 1 for value in args.depths):
        parser.error("todas as profundidades precisam ser positivas")
    if args.timeout_s <= 0:
        parser.error("--timeout-s precisa ser positivo")

    cases = [
        (hash_mb, depth, moves)
        for hash_mb in args.hashes
        for depth in args.depths
        for moves in ROOT_CASES
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    uci = UciProcess([str(engine_path)])
    try:
        uci.send("uci")
        handshake = uci.until(lambda line: line == "uciok", 15, "uciok")
        options = "\n".join(handshake)
        if "option name Hash " not in options or "option name Threads " not in options:
            raise RuntimeError("o engine não anunciou as opções UCI Hash e Threads")

        uci.send(f"setoption name Threads value {args.threads}")
        uci.send("setoption name UseNN value false")
        uci.send("isready")
        uci.until(lambda line: line == "readyok", 15, "readyok após configuração")

        with args.output.open("w", encoding="utf-8") as output:
            for number, (hash_mb, depth, moves) in enumerate(cases, 1):
                uci.send(f"setoption name Hash value {hash_mb}")
                uci.send("ucinewgame")
                uci.send("isready")
                uci.until(lambda line: line == "readyok", 30, "readyok após ucinewgame")
                uci.send("position fen " + FEN)
                command = make_go(depth, moves)

                started = time.monotonic()
                uci.send(command)
                lines = uci.until(
                    lambda line: line.startswith("bestmove "),
                    args.timeout_s,
                    f"bestmove ({number}/{len(cases)}: Hash={hash_mb}, depth={depth}, moves={moves or 'livres'})",
                )
                elapsed = time.monotonic() - started

                info_depth: dict[str, str] = {}
                for line in lines:
                    if line.startswith("info depth "):
                        info_depth = {"line": line}
                trace_lines = [line for line in lines if line.startswith(TRACE_PREFIX)]
                summary_lines = [line for line in lines if line.startswith("info string search summary ")]
                bestmove = next(line for line in reversed(lines) if line.startswith("bestmove "))

                record: dict[str, Any] = {
                    "hash_mb": hash_mb,
                    "threads": args.threads,
                    "depth_requested": depth,
                    "searchmoves": list(moves),
                    "go": command,
                    "fen": FEN,
                    "elapsed_seconds": round(elapsed, 3),
                    "final_info_depth": info_depth.get("line"),
                    "search_summary": summary_lines[-1] if summary_lines else None,
                    "root_move_trace": [key_values(line) for line in trace_lines],
                    "root_move_trace_raw": trace_lines,
                    "bestmove": bestmove,
                    "raw_output": lines,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                root_summary = ", ".join(
                    f"{item.get('rootmove')}:{item.get('subtree_nodes_total')} nós"
                    for item in record["root_move_trace"]
                ) or "sem linhas trace (verifique build com trace-search)"
                print(
                    f"[{number}/{len(cases)}] Hash={hash_mb} MiB depth={depth} "
                    f"searchmoves={moves or 'livres'} | {root_summary} | {bestmove}",
                    flush=True,
                )

        print(f"\nDiagnóstico concluído: {len(cases)} buscas; saída: {args.output.resolve()}")
        return 0
    finally:
        uci.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Grok trace: erro: {exc}", file=sys.stderr)
        raise SystemExit(1)
