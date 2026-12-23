#!/usr/bin/env python3
"""Smoke test: teacher JSONL -> single NPZ -> training/parity loaders -> PNUE."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

OPENING = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MIDDLEGAME = "3qk3/8/8/8/8/8/8/3QK3 w - - 0 1"
ENDGAME = "8/8/8/8/8/2k5/2P5/2K5 w - - 0 1"


def run(command: list[str]) -> None:
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"Comando falhou ({result.returncode}): {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    if result.stdout:
        print(result.stdout.rstrip())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-single-npz-") as temp:
        work = Path(temp)
        teacher = work / "teacher.jsonl"
        dataset = work / "dataset.npz"
        network = work / "pipe.nnue"
        checkpoint = work / "checkpoint.pt"
        fen_by_phase = [(OPENING, "opening"), (MIDDLEGAME, "middlegame"), (ENDGAME, "endgame")]
        with teacher.open("w", encoding="utf-8") as stream:
            index = 0
            for fen, phase in fen_by_phase:
                for _ in range(200):
                    row = {
                        "game_id": f"synthetic-game-{index}", "fen": fen,
                        "phase": phase, "score_cp": float((index % 41) - 20),
                        "result": 0, "ply": 30, "in_check": False,
                        "best_move_is_capture": False, "best_move_is_promotion": False,
                        "best_move_gives_check": False, "mate_score": False,
                    }
                    stream.write(json.dumps(row) + "\n")
                    index += 1
        run([sys.executable, str(HERE / "prepare_dataset.py"), str(teacher),
             "--output-file", str(dataset), "--max-positions", "100",
             "--valid-fraction", "0.10", "--opening-fraction", "0.20",
             "--middlegame-fraction", "0.60", "--endgame-fraction", "0.20",
             "--min-plies", "16", "--seed", "20261222"])
        with np.load(dataset, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"].item()))
            if metadata.get("format") != "Pipe single-file training dataset v1":
                raise AssertionError("versão de metadata do NPZ incorreta")
            if len(archive["train_indices"]) != 90 or len(archive["valid_indices"]) != 10:
                raise AssertionError("divisão treino/validação incorreta")
            if not all(name in archive.files for name in (
                "train_fen", "train_phase", "valid_fen", "valid_phase"
            )):
                raise AssertionError("NPZ não contém FEN/fase para auditoria e paridade")

        sys.path.insert(0, str(HERE))
        from check_parity import load_validation_dataset
        from train import load_combined_npz_pair
        train_data, valid_data = load_combined_npz_pair(dataset)
        if len(train_data) != 90 or len(valid_data) != 10:
            raise AssertionError("loader do treinador não leu o NPZ único")
        if train_data.fens is not None or valid_data.fens is not None:
            raise AssertionError("treinador carregou FENs desnecessariamente; elas devem ficar no NPZ para auditoria/paridade")
        val_indices, val_sides, val_fens = load_validation_dataset(dataset)
        if len(val_indices) != 10 or len(val_sides) != 10 or len(val_fens) != 10:
            raise AssertionError("loader de paridade não leu a partição de validação")

        run([sys.executable, str(HERE / "train.py"), "--dataset", str(dataset),
             "--output", str(network), "--checkpoint", str(checkpoint),
             "--epochs", "1", "--batch-size", "16", "--threads", "2",
             "--checkpoint-every", "2", "--seed", "20261222"])
        raw = network.read_bytes()
        if raw[:8] != b"PNUE\x03\x00\x00\x00" or len(raw) != 394794:
            raise AssertionError("exportação PNUE v3 inválida")
        print("test_single_file_dataset=PASS: JSONL -> NPZ único -> treino -> loaders/paridade -> PNUE v3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
