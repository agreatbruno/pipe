#!/usr/bin/env python3
"""Verify that dataset preparation excludes tactically unstable teacher labels."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare_dataset import iter_kept_rows  # noqa: E402

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def main() -> int:
    samples = [
        {"game_id": "quiet", "fen": STARTPOS, "score_cp": 12, "result": 0,
         "ply": 24, "in_check": False, "best_move_is_capture": False,
         "best_move_is_promotion": False, "best_move_gives_check": False, "mate_score": False},
        {"game_id": "capture", "fen": STARTPOS, "score_cp": 12, "result": 0,
         "ply": 24, "in_check": False, "best_move_is_capture": True,
         "best_move_is_promotion": False, "best_move_gives_check": False, "mate_score": False},
        {"game_id": "promotion", "fen": STARTPOS, "score_cp": 12, "result": 0,
         "ply": 24, "in_check": False, "best_move_is_capture": False,
         "best_move_is_promotion": True, "best_move_gives_check": False, "mate_score": False},
        {"game_id": "check", "fen": STARTPOS, "score_cp": 12, "result": 0,
         "ply": 24, "in_check": False, "best_move_is_capture": False,
         "best_move_is_promotion": False, "best_move_gives_check": True, "mate_score": False},
        {"game_id": "mate", "fen": STARTPOS, "score_cp": 12, "result": 0,
         "ply": 24, "in_check": False, "best_move_is_capture": False,
         "best_move_is_promotion": False, "best_move_gives_check": False, "mate_score": True},
        {"game_id": "bound", "fen": STARTPOS, "score_cp": 12, "result": 0,
         "ply": 24, "in_check": False, "best_move_is_capture": False,
         "best_move_is_promotion": False, "best_move_gives_check": False, "mate_score": False,
         "score_bound": True},
    ]
    with tempfile.TemporaryDirectory(prefix="pipe-position-filters-") as tmp:
        path = Path(tmp) / "labels.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
        args = argparse.Namespace(min_plies=16, lambda_score=0.6, result_scale=400.0,
                                  exclude_checking_best_moves=False)
        counts = {"read": 0, "kept": 0, "early": 0, "check": 0,
                  "capture": 0, "promotion": 0, "checking_best_move_seen": 0,
                  "checking_best_move_excluded": 0, "mate": 0, "bound": 0, "invalid": 0}
        kept = list(iter_kept_rows(path, args, counts))
        if {row[0] for row in kept} != {"quiet", "check"}:
            raise AssertionError(f"filtros padrão produziram dataset inesperado: {kept}")
        expected = {"capture": 1, "promotion": 1, "checking_best_move_seen": 1, "mate": 1, "bound": 1}
        for key, value in expected.items():
            if counts.get(key, 0) != value:
                raise AssertionError(f"contador de filtro {key}: {counts.get(key)} != {value}")
        args.exclude_checking_best_moves = True
        strict_counts = dict(counts)
        strict_counts.update({key: 0 for key in ("read", "kept", "early", "check", "capture",
                                                  "promotion", "checking_best_move_seen",
                                                  "checking_best_move_excluded", "mate", "bound", "invalid")})
        strict_kept = list(iter_kept_rows(path, args, strict_counts))
        if {row[0] for row in strict_kept} != {"quiet"}:
            raise AssertionError("filtro experimental de lance que dá xeque não funcionou")
    print("test_position_filters=PASS: captura/promoção/mate/bound excluídos; lance que dá xeque opcional")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
