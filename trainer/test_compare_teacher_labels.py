#!/usr/bin/env python3
"""Regression test: mate scores must never be mixed into centipawn statistics."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-teacher-compare-") as temporary:
        root = Path(temporary)
        baseline = root / "baseline.jsonl"
        candidate = root / "candidate.jsonl"
        base_rows = [
            {"game_id": "g1", "ply": 20, "fen": "fen1", "phase": "opening", "score_cp": 100, "mate_score": False, "best_move_uci": "e2e4"},
            {"game_id": "g2", "ply": 30, "fen": "fen2", "phase": "middlegame", "score_cp": 5, "mate_score": True, "best_move_uci": "d1h5"},
            {"game_id": "g3", "ply": 40, "fen": "fen3", "phase": "middlegame", "score_cp": 100, "mate_score": False, "best_move_uci": "g1f3"},
            {"game_id": "g4", "ply": 50, "fen": "fen4", "phase": "endgame", "score_cp": -3, "mate_score": True, "best_move_uci": "a1a8"},
            {"game_id": "g5", "ply": 60, "fen": "fen5", "phase": "endgame", "score_cp": -50, "mate_score": False, "best_move_uci": "c2c4"},
        ]
        cand_rows = [
            {**base_rows[0], "score_cp": 120, "best_move_uci": "e2e4"},
            {**base_rows[1], "score_cp": 8, "best_move_uci": "d1h5"},
            {**base_rows[2], "score_cp": 2, "mate_score": True, "best_move_uci": "g1h3"},
            {**base_rows[3], "score_cp": 2, "mate_score": True, "best_move_uci": "a1a8"},
            {**base_rows[4], "score_cp": -30, "best_move_uci": "c2c4"},
        ]
        baseline.write_text("".join(json.dumps(row) + "\n" for row in base_rows), encoding="utf-8")
        candidate.write_text("".join(json.dumps(row) + "\n" for row in cand_rows), encoding="utf-8")
        baseline.with_suffix(baseline.suffix + ".manifest.json").write_text(
            json.dumps({"positions_labelled": 200, "elapsed_seconds": 10.0}), encoding="utf-8"
        )
        candidate.with_suffix(candidate.suffix + ".manifest.json").write_text(
            json.dumps({"positions_labelled": 200, "elapsed_seconds": 5.0}), encoding="utf-8"
        )
        result = subprocess.run(
            [sys.executable, str(HERE / "compare_teacher_labels.py"), str(baseline), str(candidate)],
            text=True, capture_output=True, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"comparador falhou:\n{result.stdout}\n{result.stderr}")
        report = json.loads(result.stdout)
        overall = report["overall"]
        cp_metrics = overall["centipawn_comparison_only_when_both_are_cp"]
        mate_metrics = overall["mate_comparison_only_when_both_are_mate"]
        counts = overall["score_type_counts"]
        if report["throughput"]["candidate_speedup_vs_baseline"] != 2.0:
            raise AssertionError("throughput não calculado a partir dos manifestos")
        if cp_metrics["positions"] != 2:
            raise AssertionError(f"esperadas 2 comparações CP-CP, obtido {cp_metrics['positions']}")
        if cp_metrics["mean_abs_score_difference_cp"] != 20.0:
            raise AssertionError("mate entrou indevidamente na diferença em centipawns")
        if counts["cp_vs_mate_type_mismatch"] != 1:
            raise AssertionError("desacordo CP/mate não foi contabilizado")
        if mate_metrics["both_report_mate"] != 2 or mate_metrics["same_mate_direction"] != 1:
            raise AssertionError("comparação separada de mate incorreta")
        if overall["best_move_agreement_all_score_types"] != 0.8:
            raise AssertionError("concordância de bestmove incorreta")
    print("test_compare_teacher_labels=PASS: CP/mate separados, direção/distância, bestmove e throughput")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
