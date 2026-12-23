#!/usr/bin/env python3
"""End-to-end test of exact phase quotas after teacher filters and game split."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MIDDLE = "r3k2r/ppp2ppp/8/3p4/3P4/8/PPP2PPP/R3K2R w KQkq - 0 1"
END = "8/8/8/8/8/2k5/2P5/2K5 w - - 0 1"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-phase-balance-") as tmp:
        work = Path(tmp)
        source = work / "labels.jsonl"
        with source.open("w", encoding="utf-8") as stream:
            for phase, fen, prefix in (
                ("opening", START, "open"),
                ("middlegame", MIDDLE, "middle"),
                ("endgame", END, "end"),
            ):
                for index in range(500):
                    stream.write(json.dumps({
                        "game_id": f"{prefix}-{index}", "fen": fen, "phase": phase,
                        "score_cp": (index % 31) - 15, "result": 0, "ply": 40,
                        "in_check": False, "best_move_is_capture": False,
                        "best_move_is_promotion": False, "best_move_gives_check": False,
                        "mate_score": False,
                    }) + "\n")
        train = work / "train"
        valid = work / "valid"
        command = [sys.executable, str(HERE / "prepare_dataset.py"), str(source),
                   "--train", str(train), "--valid", str(valid),
                   "--valid-fraction", "0.20", "--max-positions", "150",
                   "--opening-fraction", "0.20", "--middlegame-fraction", "0.60",
                   "--endgame-fraction", "0.20", "--seed", "991"]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"preparação falhou:\n{result.stdout}\n{result.stderr}")
        train_manifest = json.loads((train / "manifest.json").read_text())
        valid_manifest = json.loads((valid / "manifest.json").read_text())
        expected_train = {"opening": 24, "middlegame": 72, "endgame": 24}
        expected_valid = {"opening": 6, "middlegame": 18, "endgame": 6}
        if train_manifest["phase_counts"]["train"] != expected_train:
            raise AssertionError(f"cotas de treino incorretas: {train_manifest['phase_counts']}")
        if valid_manifest["phase_counts"]["valid"] != expected_valid:
            raise AssertionError(f"cotas de validação incorretas: {valid_manifest['phase_counts']}")
        import numpy as np
        phase_train = np.load(train / "phase.npy", mmap_mode="r")
        phase_valid = np.load(valid / "phase.npy", mmap_mode="r")
        if len(phase_train) != 120 or len(phase_valid) != 30:
            raise AssertionError("quantidades gravadas no memmap não correspondem às cotas")
        print("test_phase_balance=PASS: amostragem balanceada após filtros, split por partida e phase.npy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
