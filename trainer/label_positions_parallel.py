#!/usr/bin/env python3
"""Parallel, resumable PGN-candidate labelling with independent Pipe UCI workers.

Input candidates are split into contiguous temporary shards. Each worker owns one
independent Pipe process (normally Threads=1); the shards are merged in original
order into one labelled JSONL. Temporary shards are deleted only after the final
output and manifest have been atomically published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
from typing import Any

try:
    import chess
except ImportError:  # --help remains usable before optional Python setup.
    chess = None  # type: ignore[assignment]

from phase import PHASES, PHASE_CLASSIFIER, validate_phase


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def split_jsonl(source: Path, input_dir: Path, workers: int) -> list[Path]:
    """Split by contiguous byte ranges in one sequential pass; preserve row order."""
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True)
    paths = [input_dir / f"part_{index:03d}.jsonl" for index in range(workers)]
    total_size = max(1, source.stat().st_size)
    streams = [path.open("wb") for path in paths]
    active = 0
    try:
        with source.open("rb") as stream:
            while True:
                raw = stream.readline()
                if not raw:
                    break
                start_offset = stream.tell() - len(raw)
                while active < workers - 1 and start_offset >= (total_size * (active + 1)) // workers:
                    active += 1
                streams[active].write(raw)
        for out in streams:
            out.flush()
            os.fsync(out.fileno())
    finally:
        for out in streams:
            out.close()
    return [path for path in paths if path.stat().st_size > 0]


def label_shard(task: tuple[Any, ...]) -> dict[str, Any]:
    (worker_id, input_path_s, output_path_s, state_path_s, config_hash,
     engine_s, nnue_s, nodes, hash_mb, threads, timeout, checkpoint_every,
     resume) = task
    try:
        import chess
    except ImportError as exc:  # pragma: no cover - validated before launching workers
        raise RuntimeError("instale python-chess: python3 -m pip install -r trainer/requirements.txt") from exc
    from label_positions import UciTeacher, result_for_side

    input_path = Path(input_path_s)
    output_path = Path(output_path_s)
    state_path = Path(state_path_s)
    engine = Path(engine_s)
    nnue = Path(nnue_s) if nnue_s else None

    shard_config = {
        "config_hash": config_hash,
        "input_sha256": sha256_file(input_path),
        "worker_id": worker_id,
    }
    if resume:
        if not state_path.is_file() or not output_path.is_file():
            raise RuntimeError(f"worker {worker_id}: checkpoint parcial ausente para --resume")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if any(state.get(key) != value for key, value in shard_config.items()):
            raise RuntimeError(f"worker {worker_id}: shard/configuração mudou; retomada recusada")
        processed = int(state.get("processed_lines", 0))
        written = int(state.get("written", 0))
        skipped = int(state.get("skipped", 0))
        with output_path.open("r+b") as out:
            out.truncate(int(state.get("output_bytes", 0)))
    else:
        output_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        processed = written = skipped = 0
        atomic_json(state_path, {
            **shard_config, "processed_lines": 0, "written": 0,
            "skipped": 0, "output_bytes": 0, "complete": False,
        })

    engine_sha = sha256_file(engine)
    teacher = UciTeacher(engine, hash_mb, threads, nnue, timeout)
    started = time.monotonic()
    try:
        with input_path.open("r", encoding="utf-8") as source, output_path.open("ab") as destination:
            for line_no, raw in enumerate(source, 1):
                if line_no <= processed:
                    continue
                if not raw.strip():
                    processed = line_no
                    continue
                candidate = json.loads(raw)
                fen = candidate.get("fen")
                if not isinstance(fen, str):
                    raise ValueError(f"worker {worker_id}, linha {line_no}: FEN ausente")
                board = chess.Board(fen)
                if not board.is_valid() or board.is_check() or not any(board.legal_moves):
                    skipped += 1
                    processed = line_no
                else:
                    result = candidate.get("result")
                    if result not in ("1-0", "0-1", "1/2-1/2"):
                        skipped += 1
                        processed = line_no
                    else:
                        label = teacher.evaluate(board, nodes)
                        processed = line_no
                        if label is None:
                            skipped += 1
                        else:
                            (score_cp, mate_score, best_capture, best_promotion,
                             best_gives_check, depth, best_move_uci) = label
                            row = dict(candidate)
                            row["phase"] = validate_phase(candidate.get("phase"), fen)
                            row.update({
                                "score_cp": score_cp,
                                "result": result_for_side(result, board.turn == chess.WHITE),
                                "in_check": False,
                                "best_move_is_capture": best_capture,
                                "best_move_is_promotion": best_promotion,
                                "best_move_gives_check": best_gives_check,
                                "best_move_uci": best_move_uci,
                                "mate_score": mate_score,
                                "teacher_id": teacher.engine_id,
                                "teacher_binary_sha256": engine_sha,
                                "teacher_nodes": nodes,
                                "teacher_hash_mb": hash_mb,
                                "teacher_threads": threads,
                                "teacher_depth": depth,
                            })
                            destination.write(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
                            written += 1

                if processed % checkpoint_every == 0:
                    destination.flush()
                    os.fsync(destination.fileno())
                    atomic_json(state_path, {
                        **shard_config, "processed_lines": processed, "written": written,
                        "skipped": skipped, "output_bytes": destination.tell(), "complete": False,
                    })
                    print(f"[rotulagem worker {worker_id}] linhas={processed:,} "
                          f"rotuladas={written:,} descartadas={skipped:,}", flush=True)

            destination.flush()
            os.fsync(destination.fileno())
            final_bytes = destination.tell()
    finally:
        teacher.close()

    atomic_json(state_path, {
        **shard_config, "processed_lines": processed, "written": written,
        "skipped": skipped, "output_bytes": final_bytes, "complete": True,
    })
    return {
        "worker_id": worker_id, "processed_lines": processed,
        "written": written, "skipped": skipped,
        "output": str(output_path), "elapsed_seconds": round(time.monotonic() - started, 3),
        "teacher_id": teacher.engine_id,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--hash", type=int, default=16, help="MiB por worker")
    parser.add_argument("--workers", type=int, default=1,
                        help="processos independentes da Pipe; cada um executa --threads threads")
    parser.add_argument("--threads", type=int, default=1, help="threads dentro de cada processo UCI")
    parser.add_argument("--nnue", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if chess is None:
        parser.error("instale python-chess: python3 -m pip install -r trainer/requirements.txt")
    if min(args.nodes, args.hash, args.workers, args.threads, args.checkpoint_every) < 1:
        parser.error("nodes, hash, workers, threads e checkpoint-every devem ser positivos")

    source = args.candidates.expanduser().resolve()
    engine = args.engine.expanduser().resolve()
    output = args.output.expanduser().resolve()
    nnue = args.nnue.expanduser().resolve() if args.nnue else None
    for path in (source, engine):
        if not path.is_file():
            parser.error(f"arquivo não encontrado: {path}")
    if nnue is not None and not nnue.is_file():
        parser.error(f"NNUE não encontrada: {nnue}")

    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    work_dir = output.with_name(output.name + ".parallel-work")
    if args.resume and output.is_file() and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("complete"):
            print(f"Rotulagem já concluída: {output}")
            return 0
    if args.resume:
        if not work_dir.is_dir():
            parser.error("diretório de trabalho paralelo não encontrado; não há checkpoints para retomar")
    else:
        if output.exists() and not args.overwrite:
            parser.error(f"saída já existe: {output}; use --overwrite ou outro nome")
        if work_dir.exists():
            shutil.rmtree(work_dir)
        output.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        work_dir.mkdir(parents=True)

    source_sha = sha256_file(source)
    engine_sha = sha256_file(engine)
    nnue_sha = sha256_file(nnue) if nnue else None
    config = {
        "output_schema": "Pipe teacher-labelled JSONL parallel v2",
        "source_sha256": source_sha, "engine_sha256": engine_sha,
        "nnue_sha256": nnue_sha, "nodes": args.nodes, "hash": args.hash,
        "workers": args.workers, "threads_per_worker": args.threads,
        "timeout": args.timeout, "checkpoint_every": args.checkpoint_every,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    config_path = work_dir / "config.json"
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")).get("config_hash") != config_hash:
            parser.error("configuração/fonte/engine mudou; retomada recusada")
    else:
        atomic_json(config_path, {"config": config, "config_hash": config_hash})

    started = time.monotonic()
    input_dir = work_dir / "input_parts"
    input_parts = split_jsonl(source, input_dir, args.workers)
    output_dir = work_dir / "output_parts"
    output_dir.mkdir(exist_ok=True)
    tasks = []
    for worker_id, input_part in enumerate(input_parts):
        output_part = output_dir / f"part_{worker_id:03d}.jsonl"
        state_part = output_dir / f"part_{worker_id:03d}.state.json"
        # During a first --resume after interruption, some workers may not have
        # started yet. Resume only workers with a matching output+state pair;
        # workers with neither file start cleanly, while half-pairs are unsafe.
        has_output = output_part.is_file()
        has_state = state_part.is_file()
        if has_output != has_state:
            parser.error(f"worker {worker_id}: checkpoint incompleto (saída/estado); inspecione {work_dir}")
        task_resume = args.resume and has_output and has_state
        tasks.append((worker_id, str(input_part), str(output_part), str(state_part), config_hash,
                      str(engine), str(nnue) if nnue else None, args.nodes, args.hash,
                      args.threads, args.timeout, args.checkpoint_every, task_resume))
    if not tasks:
        parser.error("arquivo de candidatas vazio")

    context = mp.get_context("spawn")
    try:
        with context.Pool(processes=min(args.workers, len(tasks))) as pool:
            results = pool.map(label_shard, tasks)
    except KeyboardInterrupt:
        print("\nInterrompido. Checkpoints dos workers preservados; repita com --resume.", flush=True)
        return 130

    temp_output = output.with_name(output.name + ".tmp")
    output.parent.mkdir(parents=True, exist_ok=True)
    with temp_output.open("wb") as merged:
        for result in sorted(results, key=lambda item: item["worker_id"]):
            with Path(result["output"]).open("rb") as part:
                shutil.copyfileobj(part, merged, length=1024 * 1024)
        merged.flush()
        os.fsync(merged.fileno())
    os.replace(temp_output, output)

    phase_counts = {phase: 0 for phase in PHASES}
    filter_counts = {"capture": 0, "promotion": 0, "checking_move": 0, "mate": 0}
    teacher_id = results[0]["teacher_id"] if results else "unknown"
    with output.open("r", encoding="utf-8") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            row = json.loads(raw)
            phase = validate_phase(row.get("phase"), row.get("fen"))
            phase_counts[phase] += 1
            filter_counts["capture"] += int(bool(row.get("best_move_is_capture")))
            filter_counts["promotion"] += int(bool(row.get("best_move_is_promotion")))
            filter_counts["checking_move"] += int(bool(row.get("best_move_gives_check")))
            filter_counts["mate"] += int(bool(row.get("mate_score")))
    if sha256_file(source) != source_sha or sha256_file(engine) != engine_sha:
        raise RuntimeError("candidatas ou engine foram modificadas durante a rotulagem")
    total_elapsed = max(1e-9, time.monotonic() - started)
    manifest = {
        "format": "Pipe teacher-labelled JSONL parallel v2",
        "complete": True, "config": config, "config_hash": config_hash,
        "positions_labelled": sum(item["written"] for item in results),
        "positions_skipped": sum(item["skipped"] for item in results),
        "lines_processed": sum(item["processed_lines"] for item in results),
        "teacher_id": teacher_id, "phase_classifier": PHASE_CLASSIFIER,
        "phase_counts": phase_counts, "filter_candidates": filter_counts,
        "workers": results, "elapsed_seconds": round(total_elapsed, 3),
        "positions_per_second": round(sum(item["written"] for item in results) / total_elapsed, 3),
        "output": str(output),
        "note": "Cada worker usa um processo UCI independente; teacher score é relativo ao lado a jogar.",
    }
    atomic_json(manifest_path, manifest)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
