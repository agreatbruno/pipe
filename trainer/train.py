#!/usr/bin/env python3
"""Treina e exporta uma Pipe NNUE v3 compatível com src/nnue.rs.

O conjunto de treino deve ser preparado por prepare_dataset.py. O modelo usa
fake-quantization STE e caminho de inferência inteiro para aproximar o runtime.
A paridade final com Rust ainda precisa ser executada por check_parity.py.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import time
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MAGIC = b"PNUE\x03\x00\x00\x00"
INPUT_DIM = 768
HIDDEN_DIM = 256
QA = 255
QB = 64
SCALE = 400
ARCHITECTURE_ID = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ste_round(x: torch.Tensor) -> torch.Tensor:
    rounded = torch.round(x)
    return x + (rounded - x).detach()


def ste_trunc(x: torch.Tensor) -> torch.Tensor:
    truncated = torch.trunc(x)
    return x + (truncated - x).detach()


class PipeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # As dimensões e a ordem dos pesos correspondem à arquitetura PNUE 768x256.
        self.l1_w = nn.Parameter(torch.empty(INPUT_DIM, HIDDEN_DIM, dtype=torch.float64))
        self.l1_b = nn.Parameter(torch.empty(HIDDEN_DIM, dtype=torch.float64))
        self.l2_w = nn.Parameter(torch.empty(HIDDEN_DIM * 2, dtype=torch.float64))
        self.l2_b = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        with torch.no_grad():
            self.l1_w.normal_(mean=0.0, std=1.25)
            self.l1_b.normal_(mean=48.0, std=6.0)
            self.l2_w.normal_(mean=0.0, std=0.85)

    def forward(self, indices: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        # indices: [batch, perspective(2), max_pieces(32)], -1 é padding.
        q_l1_w = ste_round(self.l1_w).clamp(-32768, 32767)
        q_l1_b = ste_round(self.l1_b).clamp(-32768, 32767)
        # PNUE v3: soma em i32 sem saturação intermediária; a ativação
        # SCReLU limita os acumuladores apenas antes do quadrado.
        # Gather the complete [batch, perspective, piece, hidden] block in one
        # operation rather than issuing 32 small embedding calls. All gathered
        # values are quantized integers represented exactly in float64; summing
        # them cannot change the integer result or the SCReLU truncation.
        feature_indices = indices.clamp_min(0).long()
        mask = (indices >= 0).unsqueeze(-1).to(torch.float64)
        contributions = F.embedding(feature_indices, q_l1_w) * mask
        accum = q_l1_b.view(1, 1, HIDDEN_DIM) + contributions.sum(dim=2)
        # PNUE v3 uses a reversible i32 accumulator; only the activation
        # clamps to [0, QA]. The v2 runtime alone used saturating i16.
        clipped = accum.clamp(0, QA)
        squared = clipped * clipped
        side_is_black = side.bool().view(-1, 1)
        us = torch.where(side_is_black, squared[:, 1, :], squared[:, 0, :])
        them = torch.where(side_is_black, squared[:, 0, :], squared[:, 1, :])
        features = torch.cat((us, them), dim=1)
        q_l2_w = ste_round(self.l2_w).clamp(-32768, 32767)
        q_l2_b = ste_round(self.l2_b).clamp(-32768, 32767)
        out_sum = (features * q_l2_w.view(1, -1)).sum(dim=1)
        out_div = ste_trunc(out_sum / QA)
        out_scaled = ste_trunc((out_div + q_l2_b) * SCALE / (QA * QB))
        return out_scaled.clamp(-20_000, 20_000)


def load_npz(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(path, allow_pickle=False) as data:
        indices_np = data["indices"].astype(np.int16, copy=True)
        side_np = data["side"].astype(np.uint8, copy=True)
        target_np = data["target_cp"].astype(np.float64, copy=True)
        # FENs permanecem no NPZ para paridade Rust, mas não são carregadas
        # aqui: manter milhões de strings na RAM não ajuda o treinamento.
        if "fen" not in data:
            raise ValueError(f"{path}: campo fen ausente; gere novamente com prepare_dataset.py")
        fen_count = len(data["fen"])
    if indices_np.ndim != 3 or indices_np.shape[1:] != (2, 32):
        raise ValueError(f"{path}: índices devem ter shape [N,2,32]")
    if side_np.shape != (len(indices_np),) or target_np.shape != (len(indices_np),):
        raise ValueError(f"{path}: tamanhos de arrays incompatíveis")
    if fen_count != len(indices_np) or len(indices_np) == 0:
        raise ValueError(f"{path}: conjunto vazio ou FEN ausente")
    if np.any((indices_np >= INPUT_DIM) | (indices_np < -1)):
        raise ValueError(f"{path}: índice de feature fora de -1..767")
    if np.any((side_np != 0) & (side_np != 1)):
        raise ValueError(f"{path}: lado a jogar fora de 0/1")
    if not np.isfinite(target_np).all():
        raise ValueError(f"{path}: alvo não finito")
    # int16 ocupa 4x menos RAM que int64; forward converte só o vetor de
    # features do batch atual para int64 antes de chamar embedding().
    return (torch.from_numpy(indices_np),
            torch.from_numpy(side_np.astype(np.int64)),
            torch.from_numpy(target_np))



class PositionDataset:
    """Batch reader for legacy NPZ arrays or new disk-backed dataset folders."""

    def __init__(self, indices, sides, targets, fens=None, source: Path | None = None, phases=None):
        self.indices = indices
        self.sides = sides
        self.targets = targets
        self.fens = fens
        self.source = source
        self.phases = phases
        if len(self.indices) == 0 or len(self.sides) != len(self.indices) or len(self.targets) != len(self.indices):
            raise ValueError("dataset vazio ou arrays com tamanhos incompatíveis")
        if self.fens is not None and len(self.fens) != len(self.indices):
            raise ValueError("quantidade de FENs incompatível com os arrays")
        if self.phases is not None and len(self.phases) != len(self.indices):
            raise ValueError("quantidade de fases incompatível com os arrays")

    def __len__(self) -> int:
        return len(self.indices)

    @staticmethod
    def _to_numpy_batch(values, selection, dtype):
        if isinstance(values, torch.Tensor):
            return values[selection]
        if isinstance(selection, torch.Tensor):
            selection = selection.detach().cpu().numpy()
        selected = values[selection]
        return torch.from_numpy(np.array(selected, dtype=dtype, copy=True))

    def batch(self, selection):
        indices = self._to_numpy_batch(self.indices, selection, np.int16)
        sides = self._to_numpy_batch(self.sides, selection, np.int64).to(torch.long)
        targets = self._to_numpy_batch(self.targets, selection, np.float64).to(torch.float64)
        return indices, sides, targets

    def sample_batch(self, index: int):
        return self.batch(slice(index, index + 1))


def load_training_dataset(path: Path) -> PositionDataset:
    path = path.expanduser().resolve()
    if path.is_dir():
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"{path}: diretório sem manifest.json; dataset incompleto")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_format = manifest.get("format")
        if dataset_format not in ("Pipe memmap dataset v1", "Pipe memmap dataset v2"):
            raise ValueError(f"{path}: formato de dataset não reconhecido")
        indices = np.load(path / "indices.npy", mmap_mode="r", allow_pickle=False)
        sides = np.load(path / "side.npy", mmap_mode="r", allow_pickle=False)
        targets = np.load(path / "target_cp.npy", mmap_mode="r", allow_pickle=False)
        fens = np.load(path / "fen.npy", mmap_mode="r", allow_pickle=False)
        phases = None
        if dataset_format == "Pipe memmap dataset v2":
            phases = np.load(path / "phase.npy", mmap_mode="r", allow_pickle=False)
            if phases.dtype != np.uint8 or phases.shape != (len(indices),):
                raise ValueError(f"{path}: phase.npy deve ser uint8 [N]")
        if indices.dtype != np.int16 or indices.ndim != 3 or indices.shape[1:] != (2, 32):
            raise ValueError(f"{path}: indices.npy deve ser int16 [N,2,32]")
        if sides.dtype != np.uint8 or sides.shape != (len(indices),):
            raise ValueError(f"{path}: side.npy deve ser uint8 [N]")
        if targets.dtype != np.float32 or targets.shape != (len(indices),):
            raise ValueError(f"{path}: target_cp.npy deve ser float32 [N]")
        if fens.dtype.kind != "S" or fens.shape != (len(indices),):
            raise ValueError(f"{path}: fen.npy deve ser bytes [N]")
        if int(manifest.get("positions", -1)) != len(indices):
            raise ValueError(f"{path}: quantidade não confere com manifest.json")
        # Validate incrementally so opening a multi-million-row memmap does not
        # allocate a dataset-sized temporary boolean matrix.
        for start in range(0, len(indices), 65_536):
            end = min(len(indices), start + 65_536)
            index_chunk = indices[start:end]
            side_chunk = sides[start:end]
            target_chunk = targets[start:end]
            if np.any((index_chunk >= INPUT_DIM) | (index_chunk < -1)):
                raise ValueError(f"{path}: índice de feature fora de -1..767")
            if np.any((side_chunk != 0) & (side_chunk != 1)):
                raise ValueError(f"{path}: lado a jogar fora de 0/1")
            if not np.isfinite(target_chunk).all():
                raise ValueError(f"{path}: alvo não finito")
            if phases is not None and np.any(phases[start:end] > 2):
                raise ValueError(f"{path}: phase.npy contém códigos fora de 0..2")
        return PositionDataset(indices, sides, targets, fens=fens, source=path, phases=phases)

    # Legacy NPZ remains readable for older experiments and unit tests.
    indices, sides, targets = load_npz(path)
    return PositionDataset(indices, sides, targets, source=path)


def load_combined_npz_pair(path: Path) -> tuple[PositionDataset, PositionDataset]:
    """Load a single Pipe NPZ containing both train and validation arrays.

    The one-file format intentionally loads the compact feature tensors into RAM.
    A million 2x32 int16 feature rows require about 128 MiB, well within Kaggle's
    30 GiB runtime, and remove the random memmap reads from every minibatch.
    """
    path = path.expanduser().resolve()
    with np.load(path, allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError(f"{path}: metadata_json ausente; não é um dataset Pipe single-file")
        metadata = json.loads(str(archive["metadata_json"].item()))
        if metadata.get("format") != "Pipe single-file training dataset v1":
            raise ValueError(f"{path}: formato de dataset desconhecido")

        loaded: list[PositionDataset] = []
        for partition in ("train", "valid"):
            required = [f"{partition}_{key}" for key in ("indices", "side", "target_cp", "fen", "phase")]
            missing = [key for key in required if key not in archive.files]
            if missing:
                raise ValueError(f"{path}: arrays ausentes: {missing}")
            indices_np = np.array(archive[f"{partition}_indices"], dtype=np.int16, copy=True)
            side_np = np.array(archive[f"{partition}_side"], dtype=np.uint8, copy=True)
            target_np = np.array(archive[f"{partition}_target_cp"], dtype=np.float64, copy=True)
            # FENs stay in the NPZ for check_parity.py, but the trainer does not
            # need to decompress/copy millions of strings into RAM.
            phase_np = np.array(archive[f"{partition}_phase"], dtype=np.uint8, copy=True)
            if indices_np.ndim != 3 or indices_np.shape[1:] != (2, 32):
                raise ValueError(f"{path}: {partition}_indices deve ter shape [N,2,32]")
            count = len(indices_np)
            if count == 0 or side_np.shape != (count,) or target_np.shape != (count,):
                raise ValueError(f"{path}: arrays incompatíveis/vazios em {partition}")
            if phase_np.shape != (count,):
                raise ValueError(f"{path}: fase incompatível em {partition}")
            for start in range(0, count, 65_536):
                end = min(count, start + 65_536)
                idx_chunk = indices_np[start:end]
                if np.any((idx_chunk >= INPUT_DIM) | (idx_chunk < -1)):
                    raise ValueError(f"{path}: feature inválida em {partition}")
                if np.any((side_np[start:end] != 0) & (side_np[start:end] != 1)):
                    raise ValueError(f"{path}: lado inválido em {partition}")
                if not np.isfinite(target_np[start:end]).all():
                    raise ValueError(f"{path}: alvo não finito em {partition}")
                if np.any(phase_np[start:end] > 2):
                    raise ValueError(f"{path}: código de fase inválido em {partition}")
            loaded.append(PositionDataset(
                torch.from_numpy(indices_np),
                torch.from_numpy(side_np.astype(np.int64)),
                torch.from_numpy(target_np),
                fens=None, source=path, phases=phase_np,
            ))
    return loaded[0], loaded[1]


def sha256_dataset(path: Path) -> str:
    path = path.expanduser().resolve()
    digest = hashlib.sha256()
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.iterdir() if p.is_file())
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(file)))
    return digest.hexdigest()

def exact_trunc_div(value: int, divisor: int) -> int:
    return value // divisor if value >= 0 else -((-value) // divisor)


def runtime_eval(indices: np.ndarray, side: int, l1_w: np.ndarray,
                 l1_b: np.ndarray, l2_w: np.ndarray, l2_b: int,
                 legacy_v2: bool = False) -> tuple[int, bool]:
    accumulators: list[np.ndarray] = []
    overflowed = False
    for perspective in range(2):
        acc = l1_b.astype(np.int64, copy=True)
        for feature in indices[perspective]:
            if feature < 0:
                break
            summed = acc + l1_w[int(feature)].astype(np.int64)
            if legacy_v2:
                # PNUE v2 uses saturating i16 accumulation after each feature.
                acc = np.clip(summed, -32768, 32767)
            else:
                # PNUE v3 uses a reversible i32 accumulator with no i16 clamp.
                overflowed |= bool(np.any((summed > np.iinfo(np.int32).max) |
                                          (summed < np.iinfo(np.int32).min)))
                acc = summed
        accumulators.append(acc.astype(np.int32))
    us, them = (accumulators[1], accumulators[0]) if side else (accumulators[0], accumulators[1])
    output = 0
    for i in range(HIDDEN_DIM):
        value_us = int(np.clip(int(us[i]), 0, QA))
        value_them = int(np.clip(int(them[i]), 0, QA))
        output += value_us * value_us * int(l2_w[i])
        output += value_them * value_them * int(l2_w[HIDDEN_DIM + i])
    output = exact_trunc_div(output, QA)
    output += int(l2_b)
    output = exact_trunc_div(output * SCALE, QA * QB)
    return max(-20_000, min(20_000, output)), overflowed


def export_network(model: PipeNet, output: Path, valid) -> dict:
    l1_w = torch.round(model.l1_w.detach()).clamp(-32768, 32767).cpu().numpy().astype("<i2")
    l1_b = torch.round(model.l1_b.detach()).clamp(-32768, 32767).cpu().numpy().astype("<i2")
    l2_w = torch.round(model.l2_w.detach()).clamp(-32768, 32767).cpu().numpy().astype("<i2")
    l2_b = int(torch.round(model.l2_b.detach()).clamp(-32768, 32767).item())

    count = min(2048, len(valid[0]) if isinstance(valid, tuple) else len(valid))
    total = len(valid[0]) if isinstance(valid, tuple) else len(valid)
    picks = np.linspace(0, total - 1, num=count, dtype=np.int64)
    max_diff = 0
    saturating_positions = 0
    model_device = next(model.parameters()).device
    for sample_index in picks:
        if isinstance(valid, tuple):
            indices, sides, _targets = valid
            sample_indices = indices[sample_index:sample_index + 1]
            sample_sides = sides[sample_index:sample_index + 1]
        else:
            sample_indices, sample_sides, _targets = valid.sample_batch(int(sample_index))
        if isinstance(sample_indices, torch.Tensor):
            indices_np = sample_indices[0].cpu().numpy()
            side_value = int(sample_sides[0])
        else:
            indices_np = np.asarray(sample_indices[0])
            side_value = int(sample_sides[0])
        expected, overflowed = runtime_eval(
            indices_np, side_value,
            l1_w.astype(np.int32), l1_b.astype(np.int32),
            l2_w.astype(np.int32), l2_b,
        )
        saturating_positions += int(overflowed)
        with torch.no_grad():
            if isinstance(sample_indices, torch.Tensor):
                model_input = sample_indices.to(model_device)
                model_side = sample_sides.to(model_device)
            else:
                model_input = torch.from_numpy(np.asarray(sample_indices).copy()).to(model_device)
                model_side = torch.from_numpy(np.asarray(sample_sides, dtype=np.int64).copy()).to(model_device)
            predicted = int(model(model_input, model_side).item())
        max_diff = max(max_diff, abs(expected - predicted))

    payload = b"".join((
        l1_w.tobytes(order="C"),
        l1_b.tobytes(order="C"),
        l2_w.tobytes(order="C"),
        struct.pack("<h", l2_b),
    ))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    checksum = zlib.crc32(payload) & 0xFFFF_FFFF
    with temp.open("wb") as stream:
        stream.write(struct.pack(
            "<8s8I", MAGIC, INPUT_DIM, HIDDEN_DIM, ARCHITECTURE_ID,
            QA, QB, SCALE, len(payload), checksum,
        ))
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, output)
    try:
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass
    expected_size = 40 + len(payload)
    if output.stat().st_size != expected_size:
        raise RuntimeError(f"tamanho exportado incorreto: {output.stat().st_size}, esperado {expected_size}")

    report = {
        "format": "Pipe PNUE v3 (CRC-32/ISO-HDLC)",
        "file": str(output),
        "file_bytes": output.stat().st_size,
        "samples_checked": int(count),
        "max_abs_difference_python_integer_vs_torch_fake_quant": int(max_diff),
        "samples_with_i32_overflow": int(saturating_positions),
        "rust_runtime_parity": "NOT_RUN: requires Pipe binary and check_parity.py",
        "warning": "Python-vs-PyTorch parity is not a substitute for Rust runtime parity.",
    }
    report_path = output.with_suffix(output.suffix + ".export-report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    with temp.open("rb+") as stream:
        os.fsync(stream.fileno())
    os.replace(temp, path)
    try:
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        # Some filesystems do not permit fsync on directory descriptors.
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    data_group = ap.add_mutually_exclusive_group(required=False)
    data_group.add_argument("--dataset", type=Path, help="arquivo único NPZ com treino e validação")
    data_group.add_argument("--train-data", type=Path, help="diretório memmap ou NPZ legado de treino")
    ap.add_argument("--valid-data", type=Path, help="diretório memmap ou NPZ legado de validação")
    ap.add_argument("--output", type=Path, required=True, help="caminho do arquivo de rede exportado")
    ap.add_argument("--checkpoint", type=Path, required=True, help="caminho do checkpoint de treinamento")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="auto usa CUDA se disponível; CPU permanece como fallback")
    ap.add_argument("--learning-rate", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1 or args.checkpoint_every < 1:
        ap.error("epochs, batch-size, threads e checkpoint-every devem ser positivos")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        ap.error("learning-rate deve ser positivo e finito")

    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda solicitado, mas torch.cuda.is_available() é false")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    if args.dataset is not None:
        if args.valid_data is not None:
            ap.error("--dataset já contém treino e validação; não use --valid-data")
        dataset_path = args.dataset.expanduser().resolve()
        if not dataset_path.is_file():
            ap.error(f"dataset não encontrado: {dataset_path}")
        train_data, valid_data = load_combined_npz_pair(dataset_path)
        dataset_hash = sha256_dataset(dataset_path)
    else:
        if args.train_data is None or args.valid_data is None:
            ap.error("use --dataset ou informe ambos --train-data e --valid-data")
        train_data = load_training_dataset(args.train_data)
        valid_data = load_training_dataset(args.valid_data)
        dataset_hash = hashlib.sha256((sha256_dataset(args.train_data) + sha256_dataset(args.valid_data)).encode()).hexdigest()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    # CUDA embedding backward pode usar atomics; CPU permanece estritamente
    # determinístico. O relatório registra o dispositivo real.
    torch.use_deterministic_algorithms(device.type == "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    config = {"architecture": "PNUE-v3-768x256-SCReLU", "batch_size": args.batch_size,
              "learning_rate": args.learning_rate, "seed": args.seed, "threads": args.threads,
              "epochs": args.epochs, "scheduler": "CosineAnnealingLR-epoch-v1",
              "optimizer": "AdamW-weight_decay_1e-5"}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    model = PipeNet().to(device)
    if device.type == "cuda":
        print(
            f"Treinamento em CUDA: {torch.cuda.get_device_name(device)}; "
            "precision=float64 (medir desempenho: algumas GPUs têm FP64 limitado)"
        )
    else:
        print(f"Treinamento em CPU: {args.threads} threads")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    # Decaimento conservador por época; é um ponto de partida, não um
    # hiperparâmetro validado. O estado do scheduler faz parte do checkpoint.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.10
    )
    epoch = 0
    order: torch.Tensor | None = None
    offset = 0
    global_step = 0
    running_loss = 0.0
    running_samples = 0
    history_path = args.checkpoint.with_suffix(".history.csv")
    if args.resume:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint não encontrado: {args.checkpoint}")
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if state.get("dataset_hash") != dataset_hash or state.get("config_hash") != config_hash:
            raise ValueError("dataset/configuração mudou; não é possível retomar exatamente este checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" not in state:
            raise ValueError("checkpoint sem estado do scheduler; não é possível garantir retomada exata")
        scheduler.load_state_dict(state["scheduler"])
        epoch = int(state["epoch"])
        order = state["order"]
        offset = int(state["offset"])
        global_step = int(state["global_step"])
        running_loss = float(state.get("running_loss", 0.0))
        running_samples = int(state.get("running_samples", 0))
        generator.set_state(state["generator_state"])
        torch.set_rng_state(state["torch_rng_state"])
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        print(f"Retomada: epoch={epoch + 1}, offset={offset}, step={global_step}, device={device}")

    if not history_path.exists():
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["epoch", "step", "train_huber", "valid_huber", "learning_rate", "elapsed_seconds"])

    started = time.monotonic()
    while epoch < args.epochs:
        if order is None:
            order = torch.randperm(len(train_data), generator=generator)
            offset = 0
        model.train()
        while offset < len(order):
            batch_ids = order[offset:offset + args.batch_size]
            idx, side, target = train_data.batch(batch_ids)
            idx = idx.to(device, non_blocking=device.type == "cuda")
            side = side.to(device, non_blocking=device.type == "cuda")
            target = target.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            prediction = model(idx, side)
            loss = F.smooth_l1_loss(prediction, target, beta=100.0)
            loss.backward()
            optimizer.step()
            batch_n = len(batch_ids)
            running_loss += float(loss.detach()) * batch_n
            running_samples += batch_n
            offset += batch_n
            global_step += 1

            if global_step % args.checkpoint_every == 0:
                atomic_checkpoint(args.checkpoint, {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "order": order, "offset": offset,
                    "running_loss": running_loss, "running_samples": running_samples,
                    "global_step": global_step, "generator_state": generator.get_state(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "python_rng_state": random.getstate(),
                    "numpy_rng_state": np.random.get_state(), "dataset_hash": dataset_hash,
                    "config_hash": config_hash, "config": config,
                })

        model.eval()
        valid_loss = 0.0
        valid_count = 0
        with torch.no_grad():
            for start in range(0, len(valid_data), args.batch_size):
                end = min(len(valid_data), start + args.batch_size)
                valid_indices, valid_sides, valid_targets = valid_data.batch(slice(start, end))
                valid_indices = valid_indices.to(device, non_blocking=device.type == "cuda")
                valid_sides = valid_sides.to(device, non_blocking=device.type == "cuda")
                valid_targets = valid_targets.to(device, non_blocking=device.type == "cuda")
                prediction = model(valid_indices, valid_sides)
                loss = F.smooth_l1_loss(prediction, valid_targets, beta=100.0)
                valid_loss += float(loss) * (end - start)
                valid_count += end - start
        train_loss = running_loss / max(1, running_samples)
        validation_loss = valid_loss / max(1, valid_count)
        elapsed = time.monotonic() - started
        learning_rate = optimizer.param_groups[0]["lr"]
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([epoch + 1, global_step, f"{train_loss:.8f}",
                                         f"{validation_loss:.8f}", f"{learning_rate:.10g}",
                                         f"{elapsed:.3f}"])
        print(f"epoch={epoch + 1}/{args.epochs} step={global_step} train_huber={train_loss:.6f} "
              f"valid_huber={validation_loss:.6f} elapsed={elapsed:.1f}s")
        scheduler.step()
        epoch += 1
        order = None
        offset = 0
        running_loss = 0.0
        running_samples = 0
        atomic_checkpoint(args.checkpoint, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch, "order": None, "offset": 0,
            "running_loss": running_loss, "running_samples": running_samples,
            "global_step": global_step, "generator_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(), "dataset_hash": dataset_hash,
            "config_hash": config_hash, "config": config,
        })

    report = export_network(model, args.output, valid_data)
    report["training_device"] = str(device)
    report["torch_version"] = torch.__version__
    report["cuda_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    Path(str(args.output) + ".training-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Histórico: {history_path}")
    print("A rede exportada ainda NÃO é elegível para padrão: falta paridade Rust e SPRT contra avaliação clássica.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
