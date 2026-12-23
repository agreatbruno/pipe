#!/usr/bin/env python3
"""Count PGN games in a separate, intentionally full-file scan."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

try:
    from .extract_pgn import game_is_eligible
except ImportError:
    from extract_pgn import game_is_eligible


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path, help="arquivo PGN a contar")
    parser.add_argument("--min-elo", type=int, default=2200)
    parser.add_argument("--include-time-forfeit", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10000,
                        help="imprime progresso a cada N partidas; 0 desativa")
    parser.add_argument("--output", type=Path,
                        help="JSON opcional com as contagens")
    args = parser.parse_args()
    try:
        import chess.pgn
    except ImportError as exc:  # pragma: no cover - host setup
        parser.error(
            "dependência ausente; execute: python3 -m pip install -r trainer/requirements.txt"
        )
    source = args.pgn.expanduser().resolve()
    if not source.is_file():
        parser.error(f"PGN não encontrado: {source}")
    if args.min_elo < 0 or args.progress_every < 0:
        parser.error("min-elo/progress-every não podem ser negativos")

    started = time.monotonic()
    total = eligible = rejected = parse_errors = 0
    with source.open("r", encoding="utf-8-sig", errors="replace") as stream:
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            total += 1
            if game.errors:
                parse_errors += 1
            if game_is_eligible(game, args.min_elo, args.include_time_forfeit):
                eligible += 1
            else:
                rejected += 1
            if args.progress_every and total % args.progress_every == 0:
                print(f"[contagem] partidas={total:,} elegíveis={eligible:,} rejeitadas={rejected:,}",
                      flush=True)

    report = {
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "min_elo": args.min_elo,
        "include_time_forfeit": args.include_time_forfeit,
        "total_games": total,
        "eligible_games": eligible,
        "rejected_games": rejected,
        "games_with_parse_errors": parse_errors,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    if args.output:
        atomic_json(args.output.expanduser().resolve(), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
