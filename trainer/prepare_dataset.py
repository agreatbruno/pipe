#!/usr/bin/env python3
"""Prepare teacher-labelled JSONL as a disk-backed or single-file dataset.

By default, every row that passes the quality filters is retained; phase is
stored as metadata and does not impose a quota. If --max-positions is positive,
a bounded reservoir of byte offsets selects an exact phase-stratified sample.
All positions from one PGN game stay in exactly one train/validation partition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Iterator

import numpy as np

from phase import (
    PHASES, PHASE_CODES, PHASE_NAMES_BY_CODE, PHASE_CLASSIFIER,
    allocate_phase_quotas, phase_from_fen, validate_phase,
)

PIECE_INDEX = {"P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
               "p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}
DATASET_FORMAT = "Pipe memmap dataset v2"
FEN_BYTES = 128


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def features_from_fen(fen: str) -> tuple[np.ndarray, int]:
    fields = fen.split()
    if len(fields) != 6:
        raise ValueError("FEN deve conter exatamente seis campos")
    ranks = fields[0].split("/")
    if len(ranks) != 8 or fields[1] not in ("w", "b"):
        raise ValueError("FEN com tabuleiro ou lado a jogar inválido")

    pieces: list[tuple[int, int, int]] = []
    king_counts = [0, 0]
    pawn_back_rank = False
    for fen_rank, row in enumerate(ranks):
        rank = 7 - fen_rank
        file = 0
        for char in row:
            if char.isascii() and char.isdigit():
                empty = int(char)
                if not 1 <= empty <= 8:
                    raise ValueError("dígito de casas vazias fora de 1..8")
                file += empty
                if file > 8:
                    raise ValueError("fileira FEN excede oito casas")
                continue
            if char not in PIECE_INDEX or file >= 8:
                raise ValueError(f"peça ou largura de fileira inválida: {char!r}")
            color = 0 if char.isupper() else 1
            piece = PIECE_INDEX[char]
            if piece == 5:
                king_counts[color] += 1
            if piece == 0 and rank in (0, 7):
                pawn_back_rank = True
            pieces.append((color, piece, rank * 8 + file))
            file += 1
        if file != 8:
            raise ValueError(f"fileira FEN tem {file} casas em vez de 8")

    if len(pieces) > 32:
        raise ValueError("mais de 32 peças: não é uma posição de xadrez padrão")
    if king_counts != [1, 1]:
        raise ValueError("FEN deve conter exatamente um rei de cada cor")
    if pawn_back_rank:
        raise ValueError("FEN contém peão na primeira ou oitava fileira")

    pieces.sort(key=lambda item: (item[0], item[1], item[2]))
    white_view = [c * 384 + p * 64 + sq for c, p, sq in pieces]
    black_view = [(1 - c) * 384 + p * 64 + (sq ^ 56) for c, p, sq in pieces]
    indices = np.full((2, 32), -1, dtype=np.int16)
    indices[0, :len(white_view)] = white_view
    indices[1, :len(black_view)] = black_view
    side = 0 if fields[1] == "w" else 1
    return indices, side


def is_validation_game(game_id: str, seed: int, valid_fraction: float) -> bool:
    material = f"Pipe-game-split-v1:{seed}:{game_id}".encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")
    return value < int(valid_fraction * (1 << 64))


def parse_kept_item(item: dict[str, Any], args: argparse.Namespace,
                    counts: dict[str, int], line_no: int) -> tuple[str, np.ndarray, int, float, bytes, str] | None:
    try:
        raw_game_id = item["game_id"]
        if not isinstance(raw_game_id, (str, int)) or not str(raw_game_id).strip():
            raise ValueError("game_id vazio ou inválido")
        game_id = str(raw_game_id)
        fen = item["fen"]
        if not isinstance(fen, str):
            raise ValueError("fen precisa ser string")
        raw_score = item["score_cp"]
        if isinstance(raw_score, bool):
            raise ValueError("score_cp não pode ser booleano")
        score_cp = float(raw_score)
        raw_result = item["result"]
        if isinstance(raw_result, bool) or not isinstance(raw_result, int) or raw_result not in (-1, 0, 1):
            raise ValueError("result precisa ser integer -1, 0 ou 1")
        ply = item["ply"]
        if isinstance(ply, bool) or not isinstance(ply, int):
            raise ValueError("ply precisa ser inteiro")
        flags = {
            "in_check": item.get("in_check", False),
            "best_move_is_capture": item.get("best_move_is_capture", False),
            "best_move_is_promotion": item.get("best_move_is_promotion", False),
            "best_move_gives_check": item.get("best_move_gives_check", False),
            "mate_score": item.get("mate_score", False),
            "score_bound": item.get("score_bound", False),
        }
        for field, value in flags.items():
            if not isinstance(value, bool):
                raise ValueError(f"{field} precisa ser booleano")
        if not math.isfinite(score_cp):
            raise ValueError("score_cp não finito")
        if ply < args.min_plies:
            counts["early"] += 1
            return None
        if flags["in_check"]:
            counts["check"] += 1
            return None
        if flags["best_move_is_capture"]:
            counts["capture"] += 1
            return None
        if flags["best_move_is_promotion"]:
            counts["promotion"] += 1
            return None
        if flags["best_move_gives_check"]:
            counts["checking_best_move_seen"] += 1
            if args.exclude_checking_best_moves:
                counts["checking_best_move_excluded"] += 1
                return None
        if flags["mate_score"]:
            counts["mate"] += 1
            return None
        if flags["score_bound"]:
            counts["bound"] += 1
            return None
        indices, side = features_from_fen(fen)
        fen_bytes = fen.encode("ascii")
        if len(fen_bytes) > FEN_BYTES:
            raise ValueError(f"FEN excede {FEN_BYTES} bytes e não cabe no dataset")
        phase = validate_phase(item.get("phase"), fen)
        inferred_phase = phase_from_fen(fen)
        if phase != inferred_phase:
            raise ValueError(f"fase declarada {phase} diverge da classificação pelo material {inferred_phase}")
        target = args.lambda_score * score_cp + (1.0 - args.lambda_score) * raw_result * args.result_scale
        counts["kept"] += 1
        counts[f"phase_{phase}"] = counts.get(f"phase_{phase}", 0) + 1
        return game_id, indices, side, target, fen_bytes, phase
    except Exception as exc:
        counts["invalid"] += 1
        raise ValueError(f"linha {line_no}: {exc}") from exc


def iter_kept_rows(input_path: Path, args: argparse.Namespace,
                   counts: dict[str, int]) -> Iterator[tuple[str, np.ndarray, int, float, bytes, str, int]]:
    """Yield parsed accepted rows plus byte offset for disk-backed stratified sampling."""
    with input_path.open("rb") as source:
        line_no = 0
        while True:
            offset = source.tell()
            raw = source.readline()
            if not raw:
                break
            line_no += 1
            if not raw.strip():
                continue
            counts["read"] += 1
            try:
                item = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                counts["invalid"] += 1
                raise ValueError(f"{input_path}:{line_no}: JSON inválido: {exc}") from exc
            parsed = parse_kept_item(item, args, counts, line_no)
            if parsed is not None:
                yield (*parsed, offset)


def make_output_dir(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".building")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    return temp


def install_output_pair(staged: list[tuple[Path, Path]], overwrite: bool) -> None:
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for temp, destination in staged:
            if destination.exists():
                if not overwrite:
                    raise FileExistsError(f"destino já existe: {destination}; use --overwrite")
                backup = destination.with_name(destination.name + ".previous")
                if backup.exists():
                    shutil.rmtree(backup) if backup.is_dir() else backup.unlink()
                os.replace(destination, backup)
                backups.append((backup, destination))
            os.replace(temp, destination)
            installed.append(destination)
    except Exception:
        for destination in reversed(installed):
            if destination.is_dir():
                shutil.rmtree(destination)
            else:
                destination.unlink(missing_ok=True)
        for backup, destination in reversed(backups):
            os.replace(backup, destination)
        raise
    for backup, _ in backups:
        shutil.rmtree(backup) if backup.is_dir() else backup.unlink(missing_ok=True)


def bucket_rng(seed: int, phase: str, partition: str) -> random.Random:
    payload = f"Pipe-phase-reservoir-v1:{seed}:{phase}:{partition}".encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    return random.Random(value)


def build_targets(total: int, fractions: dict[str, float], valid_fraction: float) -> tuple[dict[str, int], dict[tuple[str, str], int]]:
    phase_totals = allocate_phase_quotas(total, fractions)
    targets: dict[tuple[str, str], int] = {}
    for phase, count in phase_totals.items():
        if count == 0:
            continue
        if count < 2:
            raise ValueError(f"meta muito pequena para {phase}: precisa de ao menos 2 posições")
        valid = max(1, int(round(count * valid_fraction)))
        valid = min(valid, count - 1)
        targets[(phase, "valid")] = valid
        targets[(phase, "train")] = count - valid
    return phase_totals, targets


def create_arrays(directory: Path, count: int) -> dict[str, np.memmap]:
    return {
        "indices": np.lib.format.open_memmap(directory / "indices.npy", mode="w+", dtype=np.int16,
                                             shape=(count, 2, 32)),
        "side": np.lib.format.open_memmap(directory / "side.npy", mode="w+", dtype=np.uint8,
                                          shape=(count,)),
        "target_cp": np.lib.format.open_memmap(directory / "target_cp.npy", mode="w+", dtype=np.float32,
                                                shape=(count,)),
        "fen": np.lib.format.open_memmap(directory / "fen.npy", mode="w+", dtype=f"S{FEN_BYTES}",
                                          shape=(count,)),
        "phase": np.lib.format.open_memmap(directory / "phase.npy", mode="w+", dtype=np.uint8,
                                            shape=(count,)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="JSONL rotulado por trainer/label_positions.py")
    ap.add_argument("--train", type=Path, help="diretório de saída para treino (modo memmap)")
    ap.add_argument("--valid", type=Path, help="diretório de saída para validação (modo memmap)")
    ap.add_argument("--output-file", type=Path, help="um único arquivo NPZ com treino, validação e metadados")
    ap.add_argument("--valid-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--lambda-score", type=float, default=0.60)
    ap.add_argument("--result-scale", type=float, default=400.0)
    ap.add_argument("--min-plies", type=int, default=16)
    ap.add_argument("--max-positions", type=int, default=0,
                    help="0 mantém todas as linhas aprovadas (padrão); >0 seleciona uma amostra estratificada por fase")
    ap.add_argument("--opening-fraction", type=float, default=0.20)
    ap.add_argument("--middlegame-fraction", type=float, default=0.60)
    ap.add_argument("--endgame-fraction", type=float, default=0.20)
    ap.add_argument("--exclude-checking-best-moves", action="store_true",
                    help="descarta posições cujo melhor lance dá xeque")
    ap.add_argument("--flush-every", type=int, default=100_000,
                    help="flush dos arquivos mapeados a cada N posições")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not 0.0 < args.valid_fraction < 0.5:
        ap.error("--valid-fraction deve estar em (0, 0.5)")
    if not math.isfinite(args.lambda_score) or not 0.0 <= args.lambda_score <= 1.0:
        ap.error("--lambda-score deve estar em [0, 1]")
    if not math.isfinite(args.result_scale) or args.result_scale < 0:
        ap.error("--result-scale deve ser finito e não negativo")
    if args.min_plies < 0 or args.flush_every < 1 or args.max_positions < 0:
        ap.error("min-plies deve ser >=0, flush-every positivo e max-positions >=0")
    fractions = {"opening": args.opening_fraction,
                 "middlegame": args.middlegame_fraction,
                 "endgame": args.endgame_fraction}
    try:
        # Validate ratios even when no sample cap is requested.
        allocate_phase_quotas(100, fractions)
    except (KeyError, TypeError, ValueError) as exc:
        ap.error(str(exc))

    source = args.input.expanduser().resolve()
    single_file_mode = args.output_file is not None
    temp_root: Path | None = None
    output_file: Path | None = None
    if single_file_mode:
        if args.train is not None or args.valid is not None:
            ap.error("use --output-file sozinho, ou --train junto com --valid")
        output_file = args.output_file.expanduser().resolve()
        if output_file.suffix.lower() != ".npz":
            ap.error("--output-file deve terminar em .npz")
        if output_file.exists() and not args.overwrite:
            ap.error(f"destino já existe: {output_file}; use --overwrite ou escolha outro")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(tempfile.mkdtemp(prefix=".pipe-dataset-build-", dir=output_file.parent))
        train_path = temp_root / "train"
        valid_path = temp_root / "valid"
    else:
        if args.train is None or args.valid is None:
            ap.error("informe --output-file ou ambos --train e --valid")
        train_path = args.train.expanduser().resolve()
        valid_path = args.valid.expanduser().resolve()
        if train_path == valid_path or train_path in valid_path.parents or valid_path in train_path.parents:
            ap.error("diretórios de treino e validação precisam ser distintos e não sobrepostos")
        for dest in (train_path, valid_path):
            if dest.exists() and not args.overwrite:
                ap.error(f"destino já existe: {dest}; use --overwrite ou escolha outro")
    if not source.is_file():
        ap.error(f"entrada não encontrada: {source}")

    started = time.monotonic()
    source_hash = sha256_file(source)
    counts_first = {key: 0 for key in ("read", "kept", "early", "check", "capture", "promotion",
                                       "checking_best_move_seen", "checking_best_move_excluded",
                                       "mate", "bound", "invalid", "phase_opening", "phase_middlegame", "phase_endgame")}

    phase_targets: dict[str, int] | None = None
    bucket_targets: dict[tuple[str, str], int] = {}
    reservoirs: dict[tuple[str, str], np.ndarray] = {}
    reservoir_seen: dict[tuple[str, str], int] = {}
    reservoir_rng: dict[tuple[str, str], random.Random] = {}
    train_count = valid_count = 0

    if args.max_positions:
        try:
            phase_targets, bucket_targets = build_targets(args.max_positions, fractions, args.valid_fraction)
        except ValueError as exc:
            ap.error(str(exc))
        for key, target in bucket_targets.items():
            reservoirs[key] = np.empty(target, dtype=np.int64)
            reservoir_seen[key] = 0
            reservoir_rng[key] = bucket_rng(args.seed, *key)
        for game_id, _indices, _side, _target, _fen, phase, byte_offset in iter_kept_rows(source, args, counts_first):
            partition = "valid" if is_validation_game(game_id, args.seed, args.valid_fraction) else "train"
            bucket = (phase, partition)
            target = bucket_targets.get(bucket, 0)
            if target <= 0:
                continue
            seen = reservoir_seen[bucket] + 1
            reservoir_seen[bucket] = seen
            if seen <= target:
                reservoirs[bucket][seen - 1] = byte_offset
            else:
                replacement = reservoir_rng[bucket].randrange(seen)
                if replacement < target:
                    reservoirs[bucket][replacement] = byte_offset
        shortages = {
            f"{phase}/{partition}": {"needed": target, "available": reservoir_seen.get((phase, partition), 0)}
            for (phase, partition), target in bucket_targets.items()
            if reservoir_seen.get((phase, partition), 0) < target
        }
        if shortages:
            raise SystemExit(
                "Dataset insuficiente para a meta estratificada; nenhuma pasta final foi criada. "
                f"Faltas por fase/partição: {json.dumps(shortages, ensure_ascii=False)}. "
                "Extraia e rotule mais candidatas, ou ajuste frações/valid-fraction."
            )
        train_count = sum(bucket_targets[(phase, "train")] for phase in PHASES if (phase, "train") in bucket_targets)
        valid_count = sum(bucket_targets[(phase, "valid")] for phase in PHASES if (phase, "valid") in bucket_targets)
        selected_offsets: list[tuple[int, str, str]] = []
        for (phase, partition), target in bucket_targets.items():
            selected_offsets.extend((int(offset), phase, partition) for offset in reservoirs[(phase, partition)][:target])
        selected_offsets.sort(key=lambda item: item[0])
        del reservoirs, reservoir_rng
    else:
        for game_id, _indices, _side, _target, _fen, _phase, _offset in iter_kept_rows(source, args, counts_first):
            if is_validation_game(game_id, args.seed, args.valid_fraction):
                valid_count += 1
            else:
                train_count += 1
        selected_offsets = []

    if not train_count or not valid_count:
        raise ValueError(
            f"partição vazia: treino={train_count}, validação={valid_count}. "
            "Forneça mais partidas rotuladas ou ajuste --valid-fraction/--seed."
        )

    train_build = make_output_dir(train_path)
    valid_build = make_output_dir(valid_path)
    train_arrays = create_arrays(train_build, train_count)
    valid_arrays = create_arrays(valid_build, valid_count)
    positions = {"train": 0, "valid": 0}
    selected_phase_counts = {partition: {phase: 0 for phase in PHASES} for partition in ("train", "valid")}
    counts_second = {key: 0 for key in counts_first}

    def write_one(game_id: str, indices: np.ndarray, side: int, target: float,
                  fen: bytes, phase: str, partition: str) -> None:
        arrays = valid_arrays if partition == "valid" else train_arrays
        offset = positions[partition]
        if offset >= len(arrays["side"]):
            raise RuntimeError(f"a entrada mudou entre as passagens ({partition} excedeu contagem)")
        arrays["indices"][offset] = indices
        arrays["side"][offset] = side
        arrays["target_cp"][offset] = target
        arrays["fen"][offset] = fen
        arrays["phase"][offset] = PHASE_CODES[phase]
        positions[partition] = offset + 1
        selected_phase_counts[partition][phase] += 1

    try:
        if args.max_positions:
            with source.open("rb") as stream:
                for index, (byte_offset, expected_phase, expected_partition) in enumerate(selected_offsets, 1):
                    stream.seek(byte_offset)
                    raw = stream.readline()
                    item = json.loads(raw.decode("utf-8"))
                    parsed = parse_kept_item(item, args, counts_second, index)
                    if parsed is None:
                        raise RuntimeError("uma linha selecionada deixou de passar pelos filtros")
                    game_id, indices, side, target, fen, phase = parsed
                    partition = "valid" if is_validation_game(game_id, args.seed, args.valid_fraction) else "train"
                    if phase != expected_phase or partition != expected_partition:
                        raise RuntimeError("fase/partição mudou entre as passagens do JSONL")
                    write_one(game_id, indices, side, target, fen, phase, partition)
                    if index % args.flush_every == 0:
                        for arr in (*train_arrays.values(), *valid_arrays.values()):
                            arr.flush()
                        print(f"[preparação] selecionadas={index:,}/{args.max_positions:,}", flush=True)
        else:
            for game_id, indices, side, target, fen, phase, _byte_offset in iter_kept_rows(source, args, counts_second):
                partition = "valid" if is_validation_game(game_id, args.seed, args.valid_fraction) else "train"
                write_one(game_id, indices, side, target, fen, phase, partition)
                if sum(positions.values()) % args.flush_every == 0:
                    for arr in (*train_arrays.values(), *valid_arrays.values()):
                        arr.flush()
                    print(f"[preparação] gravadas={sum(positions.values()):,}/{train_count + valid_count:,}", flush=True)

        if positions != {"train": train_count, "valid": valid_count}:
            raise RuntimeError(f"a entrada mudou durante a preparação: esperado treino/valid={train_count}/{valid_count}, escrito={positions}")
        if sha256_file(source) != source_hash:
            raise RuntimeError("JSONL de entrada foi modificado durante a preparação")
        for arr in (*train_arrays.values(), *valid_arrays.values()):
            arr.flush()
        del train_arrays, valid_arrays

        common = {
            "format": DATASET_FORMAT,
            "source_jsonl": str(source),
            "source_sha256": source_hash,
            "seed": args.seed,
            "valid_fraction_requested": args.valid_fraction,
            "split": "deterministic blake2b hash of game_id; all positions from a game stay together",
            "lambda_score": args.lambda_score,
            "result_scale_cp": args.result_scale,
            "min_plies": args.min_plies,
            "phase_classifier": PHASE_CLASSIFIER,
            "phase_fractions_requested": fractions,
            "max_positions_requested": args.max_positions,
            "phase_codes": PHASE_CODES,
            "phase_counts": selected_phase_counts,
            "phase_targets": phase_targets,
            "arrays": {
                "indices": {"file": "indices.npy", "dtype": "int16", "shape": [None, 2, 32]},
                "side": {"file": "side.npy", "dtype": "uint8", "shape": [None]},
                "target_cp": {"file": "target_cp.npy", "dtype": "float32", "shape": [None]},
                "fen": {"file": "fen.npy", "dtype": f"S{FEN_BYTES}", "shape": [None]},
                "phase": {"file": "phase.npy", "dtype": "uint8", "shape": [None], "codes": PHASE_CODES},
            },
        }
        common = {
            "format": DATASET_FORMAT,
            "source_jsonl": str(source),
            "source_sha256": source_hash,
            "seed": args.seed,
            "valid_fraction_requested": args.valid_fraction,
            "split": "deterministic blake2b hash of game_id; all positions from a game stay together",
            "lambda_score": args.lambda_score,
            "result_scale_cp": args.result_scale,
            "min_plies": args.min_plies,
            "phase_classifier": PHASE_CLASSIFIER,
            "phase_fractions_requested": fractions,
            "max_positions_requested": args.max_positions,
            "phase_codes": PHASE_CODES,
            "phase_counts": selected_phase_counts,
            "phase_targets": phase_targets,
            "arrays": {
                "indices": {"dtype": "int16", "shape": [None, 2, 32]},
                "side": {"dtype": "uint8", "shape": [None]},
                "target_cp": {"dtype": "float32", "shape": [None]},
                "fen": {"dtype": f"S{FEN_BYTES}", "shape": [None]},
                "phase": {"dtype": "uint8", "shape": [None], "codes": PHASE_CODES},
            },
            "filters": counts_first,
            "train_positions": train_count,
            "valid_positions": valid_count,
        }
        if single_file_mode:
            metadata = {**common, "format": "Pipe single-file training dataset v1", "storage": "single uncompressed NPZ; train and valid arrays share one artifact"}
            temp_npz = output_file.with_name(output_file.name + ".tmp")
            arrays_to_save: dict[str, Any] = {"metadata_json": np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True))}
            for partition, build_dir in (("train", train_build), ("valid", valid_build)):
                for name in ("indices", "side", "target_cp", "fen", "phase"):
                    arrays_to_save[f"{partition}_{name}"] = np.load(build_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            with temp_npz.open("wb") as stream:
                np.savez(stream, **arrays_to_save)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_npz, output_file)
        else:
            atomic_json(train_build / "manifest.json", {**common, "partition": "train", "positions": train_count})
            atomic_json(valid_build / "manifest.json", {**common, "partition": "valid", "positions": valid_count})
            install_output_pair([(train_build, train_path), (valid_build, valid_path)], args.overwrite)
    except Exception:
        for path in (train_build, valid_build):
            if path.exists():
                shutil.rmtree(path)
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)
        raise

    elapsed = time.monotonic() - started
    result = {
        "format": "Pipe single-file training dataset v1" if single_file_mode else DATASET_FORMAT,
        "train_positions": train_count,
        "valid_positions": valid_count,
        "total_positions": train_count + valid_count,
        "phase_counts": selected_phase_counts,
        "phase_targets": phase_targets,
        "phase_counts_available_before_sampling": {
            phase: counts_first.get(f"phase_{phase}", 0) for phase in PHASES
        },
        "elapsed_seconds": round(elapsed, 3),
        "filters": counts_first,
        "storage": "single NPZ file" if single_file_mode else "disk-backed .npy arrays and phase-stratified byte-offset reservoirs",
    }
    if single_file_mode:
        result["dataset_file"] = str(output_file)
        shutil.rmtree(temp_root, ignore_errors=True)
    else:
        result["train_dir"] = str(train_path)
        result["valid_dir"] = str(valid_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
