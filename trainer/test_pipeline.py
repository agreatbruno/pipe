#!/usr/bin/env python3
"""Testes CPU do pipeline de features, quantização, exportação e CRC PNUE v3."""
from __future__ import annotations
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare_dataset import features_from_fen  # noqa: E402
from train import PipeNet, export_network, load_npz, runtime_eval  # noqa: E402
from check_parity import load_network  # noqa: E402

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ENDGAME = "8/8/8/8/8/2k5/2P5/2K5 w - - 0 1"


def main() -> int:
    feature_rows = [features_from_fen(fen) for fen in (STARTPOS, ENDGAME)]
    for bad in (
        "8/8/8/8/8/8/8/8 w - - 0 1",  # sem reis
        "8/8/8/8/8/8/8/3KK2k w - - 0 1",  # dois reis brancos
        "8/8/8/8/8/8/8/4K2k/P7 w - - 0 1",  # nove fileiras
    ):
        try:
            features_from_fen(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"FEN inválido aceito: {bad}")

    indices_np = np.stack([row[0] for row in feature_rows]).astype(np.int64)
    sides_np = np.asarray([row[1] for row in feature_rows], dtype=np.int64)
    indices = torch.from_numpy(indices_np)
    sides = torch.from_numpy(sides_np)
    model = PipeNet()
    with torch.no_grad():
        predicted = model(indices, sides).numpy()

    q_l1w = torch.round(model.l1_w.detach()).clamp(-32768, 32767).numpy().astype(np.int16)
    q_l1b = torch.round(model.l1_b.detach()).clamp(-32768, 32767).numpy().astype(np.int16)
    q_l2w = torch.round(model.l2_w.detach()).clamp(-32768, 32767).numpy().astype(np.int16)
    q_l2b = int(torch.round(model.l2_b.detach()).clamp(-32768, 32767).item())
    for i, (features, side) in enumerate(feature_rows):
        exact, _ = runtime_eval(features, side, q_l1w.astype(np.int32),
                                q_l1b.astype(np.int32), q_l2w.astype(np.int32), q_l2b)
        if int(predicted[i]) != exact:
            raise AssertionError(f"fake-quant != runtime integer: {predicted[i]} vs {exact}")

    valid = (indices, sides, torch.zeros(len(indices), dtype=torch.float64))
    with tempfile.TemporaryDirectory(prefix="pipe-nnue-pipeline-") as tmp:
        tmpdir = Path(tmp)
        dataset_path = tmpdir / "tiny.npz"
        np.savez_compressed(dataset_path, indices=indices_np.astype(np.int16),
                            side=sides_np.astype(np.uint8),
                            target_cp=np.zeros(len(indices_np), dtype=np.float32),
                            fen=np.asarray([STARTPOS, ENDGAME], dtype="U128"))
        loaded_indices, loaded_sides, loaded_targets = load_npz(dataset_path)
        if loaded_indices.dtype != torch.int16 or loaded_sides.shape != (2,) or loaded_targets.shape != (2,):
            raise AssertionError("loader NPZ não preservou índices int16/dimensões")

        path = tmpdir / "pipe.nnue"
        report = export_network(model, path, valid)
        raw = path.read_bytes()
        if raw[:8] != b"PNUE\x03\x00\x00\x00" or len(raw) != 394794:
            raise AssertionError("cabeçalho/tamanho PNUE v3 incorreto")
        if report["max_abs_difference_python_integer_vs_torch_fake_quant"] != 0:
            raise AssertionError(f"paridade interna não exata: {report}")
        loaded = load_network(path)
        if loaded[0].shape != (768, 256):
            raise AssertionError("dimensões exportadas incorretas")
        damaged = bytearray(raw)
        damaged[-1] ^= 0x01
        path.write_bytes(damaged)
        try:
            load_network(path)
        except ValueError as exc:
            if "checksum" not in str(exc).lower():
                raise
        else:
            raise AssertionError("checksum corrompido foi aceito")

    print("test_pipeline=PASS: FEN/features, NPZ int16, fake-quant inteiro, PNUE v3 e CRC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
