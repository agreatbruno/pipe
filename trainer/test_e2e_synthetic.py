#!/usr/bin/env python3
"""Smoke end-to-end do dataset JSONL até PNUE v3 com dados sintéticos, nunca de xadrez real."""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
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
    with tempfile.TemporaryDirectory(prefix="pipe-nnue-e2e-") as tmp:
        work = Path(tmp)
        source = work / "synthetic.jsonl"
        with source.open("w", encoding="utf-8") as stream:
            for game in range(4):
                for sample in range(2):
                    stream.write(json.dumps({
                        "game_id": f"synthetic-game-{game}",
                        "fen": STARTPOS if sample == 0 else ENDGAME,
                        "score_cp": float((game - 2) * 30 + sample * 10),
                        "result": (-1, 0, 1)[game % 3],
                        "ply": 20 + sample,
                        "in_check": False,
                        "best_move_is_capture": False,
                        "best_move_is_promotion": False,
                        "best_move_gives_check": False,
                        "mate_score": False,
                    }) + "\n")

        train = work / "train.mmap"
        valid = work / "valid.mmap"
        output = work / "pipe.nnue"
        checkpoint = work / "checkpoint.pt"
        run([sys.executable, str(HERE / "prepare_dataset.py"), str(source),
             "--train", str(train), "--valid", str(valid),
             "--valid-fraction", "0.25", "--min-plies", "0", "--seed", "3107"])
        sys.path.insert(0, str(HERE))
        from check_parity import decode_fen, load_validation_dataset
        valid_indices, valid_sides, valid_fens = load_validation_dataset(valid)
        if valid_indices.shape[1:] != (2, 32) or len(valid_sides) != len(valid_fens):
            raise AssertionError("check_parity não leu os arquivos memmap")
        if not decode_fen(valid_fens[0]).strip():
            raise AssertionError("FEN armazenada no memmap vazia")
        run([sys.executable, str(HERE / "train.py"),
             "--train-data", str(train), "--valid-data", str(valid),
             "--output", str(output), "--checkpoint", str(checkpoint),
             "--epochs", "1", "--batch-size", "2", "--threads", "1",
             "--checkpoint-every", "1", "--seed", "3107"])

        raw = output.read_bytes()
        if raw[:8] != b"PNUE\x03\x00\x00\x00" or len(raw) != 394794:
            raise AssertionError(f"PNUE v3 inválido: magic={raw[:8]!r}, bytes={len(raw)}")
        fields = __import__("struct").unpack("<8I", raw[8:40])
        if fields[:7] != (768, 256, 1, 255, 64, 400, 394754):
            raise AssertionError(f"metadados PNUE v3 inesperados: {fields}")
        crc = zlib.crc32(raw[40:]) & 0xFFFF_FFFF
        if crc != fields[7]:
            raise AssertionError("CRC32 do payload exportado não confere")
        report = json.loads(output.with_suffix(".nnue.export-report.json").read_text())
        if report.get("rust_runtime_parity", "").startswith("NOT_RUN") is False:
            raise AssertionError("relatório não declarou que paridade Rust não foi executada")
        print("test_e2e_synthetic=PASS: JSONL -> memmap em disco -> treino por lotes -> PNUE v3/CRC")
        print("AVISO: dados artificiais; isto não treina nem avalia força de xadrez.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
