#!/usr/bin/env python3
"""Build one resumable, phase-balanced NPZ training dataset from PGN files.

The internal stages remain separate (PGN sampling -> parallel UCI labelling ->
filter/feature preparation), but intermediate artifacts live in one work folder
and are deleted after a successful build. The final deliverable is one NPZ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def run_stage(label: str, command: list[str]) -> None:
    print(f"\n[pipeline] {label}", flush=True)
    print("[pipeline] " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"etapa '{label}' terminou com código {result.returncode}")


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pgn", nargs="+", type=Path, help="um ou mais PGNs de origem")
    ap.add_argument("--engine", type=Path, required=True, help="binário release da Pipe")
    ap.add_argument("--output", type=Path, required=True, help="um único arquivo NPZ final")
    ap.add_argument("--positions", type=int, required=True, help="quantidade final desejada após filtros")
    ap.add_argument("--candidate-multiplier", type=float, default=1.6,
                    help="candidatas a extrair por posição final; padrão 1.6")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--min-elo", type=int, default=2200)
    ap.add_argument("--min-plies", type=int, default=16)
    ap.add_argument("--max-plies", type=int, default=360)
    ap.add_argument("--positions-per-game", type=int, default=0,
                    help="0 = sem teto por partida; espaçamento mínimo continua ativo")
    ap.add_argument("--min-ply-gap", type=int, default=16)
    ap.add_argument("--opening-fraction", type=float, default=0.20)
    ap.add_argument("--middlegame-fraction", type=float, default=0.60)
    ap.add_argument("--endgame-fraction", type=float, default=0.20)
    ap.add_argument("--valid-fraction", type=float, default=0.05)
    ap.add_argument("--extract-workers", type=int, default=2)
    ap.add_argument("--label-workers", type=int, default=2)
    ap.add_argument("--threads-per-worker", type=int, default=1)
    ap.add_argument("--nodes", type=int, required=True,
                    help="nós do professor por posição; escolha explicitamente após comparar 3000/8000/20000")
    ap.add_argument("--hash", type=int, default=16, help="MiB por worker de rotulagem")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--label-checkpoint-every", type=int, default=1000)
    ap.add_argument("--extract-checkpoint-every", type=int, default=100)
    ap.add_argument("--max-game-attempts", type=int, default=0)
    ap.add_argument("--exclude-checking-best-moves", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.positions < 10:
        ap.error("--positions deve ser >= 10 para manter treino e validação por fase")
    if not math.isfinite(args.candidate_multiplier) or args.candidate_multiplier < 1.0:
        ap.error("--candidate-multiplier deve ser >= 1.0")
    if args.positions_per_game < 0 or args.min_ply_gap < 1:
        ap.error("positions-per-game deve ser >=0 e min-ply-gap >=1")
    if args.min_plies < 0 or args.max_plies < args.min_plies:
        ap.error("intervalo de plies inválido")
    if min(args.extract_workers, args.label_workers, args.threads_per_worker,
           args.nodes, args.hash, args.label_checkpoint_every,
           args.extract_checkpoint_every) < 1:
        ap.error("workers, threads, nodes, hash e intervalos de checkpoint devem ser positivos")
    if args.max_game_attempts < 0:
        ap.error("max-game-attempts deve ser >=0")
    if not 0.0 < args.valid_fraction < 0.5:
        ap.error("valid-fraction deve estar em (0, 0.5)")

    pgns = [path.expanduser().resolve() for path in args.pgn]
    engine = args.engine.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".npz":
        ap.error("--output deve terminar em .npz")
    for path in pgns:
        if not path.is_file() or path.stat().st_size == 0:
            ap.error(f"PGN inexistente/vazio: {path}")
    if not engine.is_file():
        ap.error(f"engine não encontrada: {engine}")

    candidate_count = math.ceil(args.positions * args.candidate_multiplier)
    work_dir = output.with_name(output.name + ".work")
    config = {
        "pgns": [{"path": str(path), "size": path.stat().st_size,
                  "mtime_ns": path.stat().st_mtime_ns} for path in pgns],
        "engine": str(engine),
        "engine_sha256": sha256_file(engine),
        "output": str(output),
        "positions": args.positions,
        "candidate_count": candidate_count,
        "candidate_multiplier": args.candidate_multiplier,
        "seed": args.seed,
        "min_elo": args.min_elo,
        "min_plies": args.min_plies,
        "max_plies": args.max_plies,
        "positions_per_game": args.positions_per_game,
        "min_ply_gap": args.min_ply_gap,
        "phase_fractions": [args.opening_fraction, args.middlegame_fraction, args.endgame_fraction],
        "valid_fraction": args.valid_fraction,
        "extract_workers": args.extract_workers,
        "label_workers": args.label_workers,
        "threads_per_worker": args.threads_per_worker,
        "nodes": args.nodes,
        "hash": args.hash,
        "timeout": args.timeout,
        "label_checkpoint_every": args.label_checkpoint_every,
        "extract_checkpoint_every": args.extract_checkpoint_every,
        # max_game_attempts may safely be increased on resume; it does not alter
        # the deterministic offset sequence or the extraction result order.
        "exclude_checking_best_moves": args.exclude_checking_best_moves,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    config_path = work_dir / "config.json"
    state_path = work_dir / "pipeline_state.json"

    if args.resume:
        if output.is_file() and not work_dir.exists():
            try:
                with np.load(output, allow_pickle=False) as archive:
                    metadata = json.loads(str(archive["metadata_json"].item()))
                if metadata.get("format") != "Pipe single-file training dataset v1":
                    raise ValueError("formato inesperado")
            except Exception as exc:
                ap.error(f"saída existente não é um dataset Pipe completo: {exc}")
            print(f"Dataset já existe e foi validado: {output}")
            return 0
        if not work_dir.is_dir() or not config_path.is_file():
            ap.error("--resume exige o diretório .work e config.json de uma execução anterior")
        previous = read_json(config_path) or {}
        if previous.get("config_hash") != config_hash:
            ap.error("PGN, engine ou parâmetros mudaram; retomada recusada")
    else:
        if (output.exists() or work_dir.exists()) and not args.overwrite:
            ap.error(f"saída/workdir já existe; use --resume ou --overwrite: {output}")
        if output.exists():
            output.unlink() if output.is_file() else shutil.rmtree(output)
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        atomic_json(config_path, {"config": config, "config_hash": config_hash})
        atomic_json(state_path, {"stage": "initialized", "config_hash": config_hash})

    work_dir.mkdir(parents=True, exist_ok=True)
    candidates = work_dir / "candidates.jsonl"
    teacher = work_dir / "teacher.jsonl"
    candidate_manifest = candidates.with_suffix(candidates.suffix + ".manifest.json")
    candidate_state = candidates.with_suffix(candidates.suffix + ".state.json")
    teacher_manifest = teacher.with_suffix(teacher.suffix + ".manifest.json")
    teacher_work = teacher.with_name(teacher.name + ".parallel-work")

    started = time.monotonic()
    try:
        # Stage 1: seeded candidate extraction.
        existing_candidate_manifest = read_json(candidate_manifest)
        if not (candidates.is_file() and existing_candidate_manifest and existing_candidate_manifest.get("complete")
                and existing_candidate_manifest.get("selected_unique_positions") == candidate_count):
            command = [sys.executable, str(HERE / "extract_pgn.py"),
                       *[str(path) for path in pgns], "--output", str(candidates),
                       "--max-positions", str(candidate_count),
                       "--min-ply-gap", str(args.min_ply_gap),
                       "--min-plies", str(args.min_plies), "--max-plies", str(args.max_plies),
                       "--min-elo", str(args.min_elo),
                       "--opening-fraction", str(args.opening_fraction),
                       "--middlegame-fraction", str(args.middlegame_fraction),
                       "--endgame-fraction", str(args.endgame_fraction),
                       "--seed", str(args.seed), "--workers", str(args.extract_workers),
                       "--checkpoint-every-games", str(args.extract_checkpoint_every)]
            if args.positions_per_game > 0:
                command += ["--positions-per-game", str(args.positions_per_game)]
            if args.max_game_attempts > 0:
                command += ["--max-game-attempts", str(args.max_game_attempts)]
            if args.resume and candidates.is_file() and candidate_state.is_file():
                command.append("--resume")
            elif candidates.exists():
                command.append("--overwrite")
            run_stage("extração PGN", command)
            manifest = read_json(candidate_manifest)
            if not manifest or not manifest.get("complete"):
                selected = (manifest or {}).get("selected_unique_positions", 0)
                raise RuntimeError(
                    f"extração terminou sem completar a cota: {selected}/{candidate_count}; "
                    "aumente o limite de tentativas ou forneça mais PGNs"
                )
        atomic_json(state_path, {"stage": "candidates_complete", "config_hash": config_hash})

        # Stage 2: independent UCI teachers in parallel.
        existing_teacher_manifest = read_json(teacher_manifest)
        if not (teacher.is_file() and existing_teacher_manifest and existing_teacher_manifest.get("complete")):
            command = [sys.executable, str(HERE / "label_positions_parallel.py"),
                       str(candidates), "--engine", str(engine), "--output", str(teacher),
                       "--nodes", str(args.nodes), "--hash", str(args.hash),
                       "--workers", str(args.label_workers),
                       "--threads", str(args.threads_per_worker),
                       "--timeout", str(args.timeout),
                       "--checkpoint-every", str(args.label_checkpoint_every)]
            if args.resume and teacher_work.is_dir():
                command.append("--resume")
            elif teacher.exists():
                command.append("--overwrite")
            run_stage("rotulagem UCI paralela", command)
            manifest = read_json(teacher_manifest)
            if not manifest or not manifest.get("complete"):
                raise RuntimeError("rotulagem paralela não publicou um manifesto completo")
            if int(manifest.get("positions_labelled", 0)) == 0:
                raise RuntimeError("nenhuma posição foi rotulada; não há dataset para preparar")
        atomic_json(state_path, {"stage": "teacher_complete", "config_hash": config_hash})

        # Stage 3: filters, phase quotas, and a single NPZ artifact.
        prepare_command = [sys.executable, str(HERE / "prepare_dataset.py"),
                           str(teacher), "--output-file", str(output),
                           "--max-positions", str(args.positions),
                           "--valid-fraction", str(args.valid_fraction),
                           "--opening-fraction", str(args.opening_fraction),
                           "--middlegame-fraction", str(args.middlegame_fraction),
                           "--endgame-fraction", str(args.endgame_fraction),
                           "--min-plies", str(args.min_plies), "--seed", str(args.seed)]
        if args.exclude_checking_best_moves:
            prepare_command.append("--exclude-checking-best-moves")
        if output.exists():
            prepare_command.append("--overwrite")
        run_stage("preparação do NPZ único", prepare_command)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("a preparação não criou o arquivo NPZ final")
        with np.load(output, allow_pickle=False) as archive:
            if "metadata_json" not in archive.files:
                raise RuntimeError("NPZ final sem metadata_json")
            metadata = json.loads(str(archive["metadata_json"].item()))
            if metadata.get("format") != "Pipe single-file training dataset v1":
                raise RuntimeError("formato do NPZ final não reconhecido")
            total_built = int(metadata.get("train_positions", 0)) + int(metadata.get("valid_positions", 0))
            if total_built != args.positions:
                raise RuntimeError(f"NPZ contém {total_built} posições, mas {args.positions} foram solicitadas")
        dataset_sha = sha256_file(output)
        candidate_games_examined = int((read_json(candidate_manifest) or {}).get("unique_games_examined", 0))
        teacher_positions = int((read_json(teacher_manifest) or {}).get("positions_labelled", 0))
        atomic_json(state_path, {
            "stage": "complete", "config_hash": config_hash,
            "dataset": str(output), "dataset_sha256": dataset_sha,
            "dataset_bytes": output.stat().st_size,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        })

        shutil.rmtree(work_dir)
        print(json.dumps({
            "status": "complete", "dataset": str(output),
            "dataset_bytes": output.stat().st_size, "dataset_sha256": dataset_sha,
            "final_positions": args.positions, "candidate_positions": candidate_count,
            "train_positions": int(metadata.get("train_positions", 0)),
            "valid_positions": int(metadata.get("valid_positions", 0)),
            "phase_counts": metadata.get("phase_counts", {}),
            "teacher_positions": teacher_positions,
            "candidate_games_examined": candidate_games_examined,
            "label_workers": args.label_workers, "threads_per_worker": args.threads_per_worker,
            "nodes_per_position": args.nodes,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "intermediate_files": "removidos após sucesso; dataset NPZ é o artefato final",
        }, ensure_ascii=False, indent=2))
        return 0

    except KeyboardInterrupt:
        print("\n[pipeline] interrompido. Os intermediários e checkpoints foram preservados.", flush=True)
        print(f"Retome repetindo o comando com --resume. Diretório: {work_dir}", flush=True)
        return 130
    except Exception as exc:
        print(f"\n[pipeline] ERRO: {exc}", file=sys.stderr, flush=True)
        print(f"Intermediários preservados em: {work_dir}", file=sys.stderr, flush=True)
        print("Corrija o problema e retome com os mesmos argumentos mais --resume.", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
