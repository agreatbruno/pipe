#!/usr/bin/env python3
"""Compara o exportador Python com Pipe::PipeNnue usando o comando UCI `eval`."""
from __future__ import annotations
import argparse
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from uci_process import UciProcess

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import runtime_eval  # noqa: E402

MAGIC_V2 = b"PNUE\x02\x00\x00\x00"
MAGIC_V3 = b"PNUE\x03\x00\x00\x00"
INPUT_DIM = 768
HIDDEN_DIM = 256
QA = 255
QB = 64
SCALE = 400
PAYLOAD_BYTES = INPUT_DIM * HIDDEN_DIM * 2 + HIDDEN_DIM * 2 + HIDDEN_DIM * 4 + 2


def load_network(path: Path):
    raw = path.read_bytes()
    if raw[:8] == MAGIC_V3:
        if len(raw) != 40 + PAYLOAD_BYTES:
            raise ValueError("tamanho de Pipe PNUE v3 inválido")
        input_dim, hidden_dim, architecture_id, qa, qb, scale, payload_len, expected_crc = struct.unpack_from("<8I", raw, 8)
        if (input_dim, hidden_dim, architecture_id, qa, qb, scale) != (INPUT_DIM, HIDDEN_DIM, 1, QA, QB, SCALE):
            raise ValueError("dimensões/arquitetura/quantização PNUE v3 incompatíveis")
        if payload_len != PAYLOAD_BYTES:
            raise ValueError("comprimento do payload PNUE v3 inválido")
        if (zlib.crc32(raw[40:]) & 0xFFFF_FFFF) != expected_crc:
            raise ValueError("checksum CRC-32 PNUE v3 inválido")
        offset = 40
        version = 3
    elif raw[:8] == MAGIC_V2:
        if len(raw) != 16 + PAYLOAD_BYTES:
            raise ValueError("tamanho de Pipe PNUE v2 legado inválido")
        input_dim, hidden_dim = struct.unpack_from("<II", raw, 8)
        if (input_dim, hidden_dim) != (INPUT_DIM, HIDDEN_DIM):
            raise ValueError("dimensões NNUE incompatíveis")
        offset = 16
        version = 2
    else:
        raise ValueError("magic NNUE não reconhecido")
    def take(count: int) -> np.ndarray:
        nonlocal offset
        result = np.frombuffer(raw, dtype="<i2", count=count, offset=offset).copy()
        offset += count * 2
        return result
    l1_w = take(INPUT_DIM * HIDDEN_DIM).reshape(INPUT_DIM, HIDDEN_DIM)
    l1_b = take(HIDDEN_DIM)
    l2_w = take(HIDDEN_DIM * 2)
    l2_b = int(take(1)[0])
    return l1_w, l1_b, l2_w, l2_b, version


class Uci(UciProcess):
    def __init__(self, binary: Path):
        super().__init__([str(binary)])


def load_validation_dataset(path: Path):
    """Read either the new disk-backed directory or legacy NPZ validation data."""
    if path.is_dir():
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"{path}: diretório sem manifest.json")
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") not in ("Pipe memmap dataset v1", "Pipe memmap dataset v2") or manifest.get("partition") != "valid":
            raise ValueError(f"{path}: não é um dataset Pipe de validação reconhecido")
        indices = np.load(path / "indices.npy", mmap_mode="r", allow_pickle=False)
        sides = np.load(path / "side.npy", mmap_mode="r", allow_pickle=False)
        fens = np.load(path / "fen.npy", mmap_mode="r", allow_pickle=False)
        if indices.ndim != 3 or indices.shape[1:] != (2, 32):
            raise ValueError(f"{path}: índices com shape inválido")
        if sides.shape != (len(indices),) or fens.shape != (len(indices),):
            raise ValueError(f"{path}: arrays incompatíveis")
        return indices, sides, fens
    with np.load(path, allow_pickle=False) as data:
        if "valid_indices" in data.files:
            indices = data["valid_indices"].astype(np.int16, copy=True)
            sides = data["valid_side"].astype(np.uint8, copy=True)
            fens = data["valid_fen"].copy()
        else:
            indices = data["indices"].astype(np.int16, copy=True)
            sides = data["side"].astype(np.uint8, copy=True)
            fens = data["fen"].copy()
    if indices.ndim != 3 or indices.shape[1:] != (2, 32):
        raise ValueError(f"{path}: índices com shape inválido")
    if sides.shape != (len(indices),) or fens.shape != (len(indices),):
        raise ValueError(f"{path}: arrays incompatíveis")
    return indices, sides, fens


def decode_fen(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("ascii")
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("network", type=Path)
    ap.add_argument("dataset", type=Path, help="diretório memmap de validação, NPZ legado ou dataset único (usa valid_*)")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--tolerance", type=int, default=0)
    args = ap.parse_args()
    binary = args.engine.expanduser().resolve()
    net_path = args.network.expanduser().resolve()
    dataset_path = args.dataset.expanduser().resolve()
    if not binary.is_file() or not net_path.is_file():
        ap.error("binário Pipe ou arquivo NNUE não encontrado")
    if args.samples < 1 or args.tolerance < 0:
        ap.error("samples deve ser positivo e tolerance não pode ser negativo")
    indices, sides, fens = load_validation_dataset(dataset_path)
    l1_w, l1_b, l2_w, l2_b, version = load_network(net_path)
    count = min(args.samples, len(fens))
    picks = np.linspace(0, len(fens) - 1, num=count, dtype=np.int64)
    uci = Uci(binary)
    errors = []
    try:
        uci.send("uci")
        uci.until(lambda line: line == "uciok", 10, "uciok")
        uci.send(f"setoption name NNPath value {net_path}")
        uci.send("setoption name UseNN value true")
        uci.send("isready")
        uci.until(lambda line: line == "readyok", 10, "readyok")
        for index in picks:
            fen = decode_fen(fens[index])
            sample_indices = np.asarray(indices[index])
            sample_side = int(sides[index])
            expected, overflowed = runtime_eval(sample_indices, sample_side,
                                               l1_w, l1_b, l2_w, l2_b, legacy_v2=(version == 2))
            uci.send("position fen " + fen)
            uci.send("eval")
            output = uci.until(lambda line: line.startswith("eval nnue="), 10, "avaliação NNUE")
            match = re.fullmatch(r"eval nnue=(-?\d+) cp", output[-1])
            if not match:
                raise RuntimeError(f"saída eval inesperada: {output[-1]}")
            actual = int(match.group(1))
            diff = abs(actual - expected)
            if diff > args.tolerance:
                errors.append((int(index), diff, expected, actual, overflowed))
            print(f"sample={int(index)} expected={expected} rust={actual} diff={diff} saturated={overflowed}")
        print(f"Paridade Rust/Python: amostras={count} divergências={len(errors)} tolerância={args.tolerance}")
        if errors:
            print("Maiores divergências:", sorted(errors, key=lambda row: row[1], reverse=True)[:10])
            return 1
        return 0
    finally:
        uci.close()


if __name__ == "__main__":
    raise SystemExit(main())
