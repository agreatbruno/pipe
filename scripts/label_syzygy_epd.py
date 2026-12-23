#!/usr/bin/env python3
"""Rotula posições EPD/FEN com Syzygy WDL50/DTZ50 para a suíte de conversão.

Aceita uma linha por posição: `nome<TAB>FEN de seis campos` ou EPD padrão.
Somente posições válidas com até sete peças e sem direitos de roque são
consultadas. WDL é reportado do ponto de vista do lado a jogar.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys

try:
    import chess
    import chess.pgn  # noqa: F401
    import chess.syzygy
except ImportError as exc:  # pragma: no cover - exercised on user machine
    raise SystemExit("Instale python-chess: python3 -m pip install python-chess") from exc


def read_position(line: str, number: int) -> tuple[str, chess.Board]:
    if "\t" in line:
        name, fen = line.split("\t", 1)
        board = chess.Board(fen.strip())
        return name.strip() or f"position-{number}", board
    board, operations = chess.Board.from_epd(line)
    name = str(operations.get("id", f"epd-{number}")).strip().strip('"')
    return name or f"epd-{number}", board


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="arquivo EPD ou nome<TAB>FEN")
    ap.add_argument("--tablebase", type=Path, required=True,
                    help="diretório com arquivos Syzygy .rtbw/.rtbz")
    ap.add_argument("--output", type=Path, default=Path("tests/conversion/syzygy-labels.tsv"))
    ap.add_argument("--max-positions", type=int, default=0, help="0 = sem limite")
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f"entrada não encontrada: {args.input}")
    if not args.tablebase.is_dir():
        ap.error(f"diretório Syzygy não encontrado: {args.tablebase}")
    if args.max_positions < 0:
        ap.error("--max-positions não pode ser negativo")

    counts = {"read": 0, "labeled": 0, "invalid": 0, "too_many_pieces": 0,
              "castling_rights": 0, "missing_tablebase": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with chess.syzygy.open_tablebase(str(args.tablebase)) as tablebase, \
            args.input.open("r", encoding="utf-8") as source, \
            args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(["name", "fen", "wdl50_stm", "dtz50_stm", "piece_count", "side_to_move"])
        for number, raw in enumerate(source, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            counts["read"] += 1
            try:
                name, board = read_position(line, number)
                if not board.is_valid():
                    counts["invalid"] += 1
                    print(f"SKIP {number}: posição ilegal ({name})", file=sys.stderr)
                    continue
                piece_count = board.occupied.bit_count()
                if piece_count > 7:
                    counts["too_many_pieces"] += 1
                    continue
                if board.castling_rights:
                    counts["castling_rights"] += 1
                    continue
                try:
                    wdl = tablebase.probe_wdl(board)
                    dtz = tablebase.probe_dtz(board)
                except (KeyError, IndexError, ValueError):
                    counts["missing_tablebase"] += 1
                    continue
                writer.writerow([name, board.fen(), wdl, dtz, piece_count,
                                 "w" if board.turn else "b"])
                counts["labeled"] += 1
                if args.max_positions and counts["labeled"] >= args.max_positions:
                    break
            except (ValueError, TypeError, AssertionError) as exc:
                counts["invalid"] += 1
                print(f"SKIP {number}: {exc}", file=sys.stderr)

    print("\n".join(f"{key}={value}" for key, value in counts.items()))
    print(f"output={args.output}")
    return 0 if counts["labeled"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
