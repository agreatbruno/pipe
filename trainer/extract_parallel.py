#!/usr/bin/env python3
"""Gemini-style parallel PGN reader and UCI teacher with resumable shards.

Each worker scans PGN headers, parses only its modulo-assigned games, and
labels every eligible mainline position with an independent UCI process.
Unlike the old stratified sampler this deliberately has no phase quotas,
no random byte-offset sampling, and no mandatory ply-gap. The output schema
is accepted by prepare_dataset.py and records phase only for audit/reporting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
from uci_process import UciProcess
from phase import phase_from_fen

INFO_SCORE = re.compile(r"\bscore\s+(cp|mate)\s+(-?\d+)(?:\s+(lowerbound|upperbound))?")
ELO_RE = re.compile(r"^\d+$")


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


def result_for_side(game_result: str, white_to_move: bool) -> int:
    if game_result == "1/2-1/2":
        return 0
    white_won = game_result == "1-0"
    return 1 if white_won == white_to_move else -1


def eligible_rating(headers: chess.pgn.Headers, min_elo: int) -> bool:
    if min_elo <= 0:
        return True
    for key in ("WhiteElo", "BlackElo"):
        value = headers.get(key, "")
        if not ELO_RE.fullmatch(value):
            return False
        if int(value) < min_elo:
            return False
    return True


class UciTeacher:
    def __init__(self, binary: Path, hash_mb: int, nnue: Path | None, timeout: float):
        self.timeout = timeout
        self.uci = UciProcess([str(binary)])
        self.uci.send("uci")
        handshake = self.uci.until(lambda line: line == "uciok", timeout, "uciok")
        self.engine_id = next(
            (line[8:] for line in handshake if line.startswith("id name ")),
            "unknown",
        )
        self.uci.send(f"setoption name Hash value {hash_mb}")
        self.uci.send("setoption name Threads value 1")
        if nnue is None:
            self.uci.send("setoption name UseNN value false")
        else:
            self.uci.send(f"setoption name NNPath value {nnue.resolve()}")
            self.uci.send("setoption name UseNN value true")
        self.uci.send("isready")
        self.uci.until(lambda line: line == "readyok", timeout, "readyok")

    def new_game(self) -> None:
        # Clear cross-game state once, but retain TT entries between positions
        # from the same game. The old Gemini script cleared TT before every FEN.
        self.uci.send("ucinewgame")

    def evaluate(self, board: chess.Board, nodes: int):
        # Do not clear the transposition table for every FEN. UCI position
        # replaces the board, while the engine ages TT entries per search;
        # valid transpositions from nearby plies can accelerate later labels.
        self.uci.send("position fen " + board.fen())
        self.uci.send(f"go nodes {nodes}")
        lines = self.uci.until(
            lambda line: line.startswith("bestmove "),
            self.timeout,
            "bestmove",
        )
        fields = lines[-1].split()
        if len(fields) < 2 or fields[1] in ("(none)", "0000"):
            return None
        try:
            best_move = chess.Move.from_uci(fields[1])
        except ValueError:
            return None
        if best_move not in board.legal_moves:
            return None

        selected_score = None
        selected_depth = -1
        selected_bound = False
        for line in lines:
            if not line.startswith("info "):
                continue
            depth_match = re.search(r"\bdepth\s+(\d+)", line)
            score_match = INFO_SCORE.search(line)
            if not depth_match or not score_match:
                continue
            depth = int(depth_match.group(1))
            if depth < selected_depth:
                continue
            kind, raw_score, bound = score_match.groups()
            selected_depth = depth
            selected_score = (int(raw_score), kind == "mate")
            selected_bound = bound is not None

        if selected_score is None:
            return None

        score, mate_score = selected_score
        return {
            "score_cp": score,
            "mate_score": mate_score,
            "score_bound": selected_bound,
            "best_move_uci": best_move.uci(),
            "best_move_is_capture": board.is_capture(best_move),
            "best_move_is_promotion": best_move.promotion is not None,
            "best_move_gives_check": board.gives_check(best_move),
            "teacher_depth": selected_depth,
        }

    def close(self) -> None:
        self.uci.close()


def _worker(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        worker_id, pgn_path_str, work_dir_str, engine_str, nnue_str,
        source_sha, engine_sha, nodes, hash_mb, min_elo, min_plies,
        max_plies, ply_stride, workers, quota, timeout, checkpoint_games,
        resume,
    ) = args

    pgn_path = Path(pgn_path_str)
    work_dir = Path(work_dir_str)
    part_path = work_dir / f"worker_{worker_id:02d}.jsonl"
    state_path = work_dir / f"worker_{worker_id:02d}.state.json"
    nnue_path = Path(nnue_str) if nnue_str else None

    state: dict[str, Any] = {}
    if resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        expected = {
            "source_sha256": source_sha,
            "engine_sha256": engine_sha,
            "nodes": nodes,
            "hash_mb": hash_mb,
            "min_elo": min_elo,
            "min_plies": min_plies,
            "max_plies": max_plies,
            "ply_stride": ply_stride,
            "worker_id": worker_id,
            "workers": workers,
            "quota": quota,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"worker {worker_id}: parâmetro de retomada mudou: {key}")
        if not part_path.is_file():
            raise FileNotFoundError(f"worker {worker_id}: shard ausente durante retomada")
        if part_path.stat().st_size < int(state.get("output_bytes", 0)):
            raise ValueError(f"worker {worker_id}: shard menor que o último checkpoint confirmado")
        if state.get("complete"):
            if part_path.stat().st_size != int(state.get("output_bytes", 0)):
                raise ValueError(f"worker {worker_id}: shard completo foi alterado após o checkpoint")
            return state
        next_game_index = int(state.get("next_game_index", 0))
        written = int(state.get("positions_labelled", 0))
        output_bytes = int(state.get("output_bytes", 0))
        counters = dict(state.get("counters", {}))
    else:
        if part_path.exists() or state_path.exists():
            raise FileExistsError(
                f"worker {worker_id}: shard existe; use --resume ou --overwrite"
            )
        next_game_index = 0
        written = 0
        output_bytes = 0
        counters = {
            "games_assigned": 0,
            "games_rejected_variant_or_parse": 0,
            "games_rejected_result": 0,
            "games_rejected_rating": 0,
            "positions_outside_range": 0,
            "positions_in_check": 0,
            "positions_without_legal_bestmove": 0,
            "positions_labelled": 0,
            "mate_scores": 0,
            "bound_scores": 0,
            "best_move_captures": 0,
            "best_move_promotions": 0,
            "best_move_checks": 0,
        }

    work_dir.mkdir(parents=True, exist_ok=True)
    teacher = UciTeacher(Path(engine_str), hash_mb, nnue_path, timeout)
    game_index = 0
    games_since_checkpoint = 0
    started = time.monotonic()

    def save_checkpoint(out_f, complete: bool) -> None:
        nonlocal output_bytes, games_since_checkpoint
        out_f.flush()
        os.fsync(out_f.fileno())
        output_bytes = out_f.tell()
        payload = {
            "worker_id": worker_id,
            "workers": workers,
            "source_sha256": source_sha,
            "engine_sha256": engine_sha,
            "nodes": nodes,
            "hash_mb": hash_mb,
            "min_elo": min_elo,
            "min_plies": min_plies,
            "max_plies": max_plies,
            "ply_stride": ply_stride,
            "quota": quota,
            "next_game_index": game_index,
            "positions_labelled": written,
            "output_bytes": output_bytes,
            "counters": counters,
            "complete": complete,
            "elapsed_seconds_this_worker": round(time.monotonic() - started, 3),
        }
        atomic_json(state_path, payload)
        games_since_checkpoint = 0

    try:
        mode = "r+b" if resume and part_path.exists() else "wb"
        with pgn_path.open("r", encoding="utf-8", errors="replace") as pgn_in, part_path.open(mode) as out_f:
            if mode == "r+b":
                out_f.truncate(output_bytes)
                out_f.seek(output_bytes)

            # Resume by cheaply consuming only PGN headers up to the last fully
            # committed game. No previous game is re-evaluated.
            while game_index < next_game_index:
                headers = chess.pgn.read_headers(pgn_in)
                if headers is None:
                    raise ValueError(
                        f"worker {worker_id}: PGN terminou antes do checkpoint "
                        f"(índice {game_index}/{next_game_index})"
                    )
                game_index += 1

            while quota <= 0 or written < quota:
                current_index = game_index
                assigned = (current_index % workers) == worker_id
                if assigned:
                    game = chess.pgn.read_game(pgn_in)
                    if game is None:
                        break
                    headers = game.headers
                    counters["games_assigned"] += 1
                else:
                    headers = chess.pgn.read_headers(pgn_in)
                    if headers is None:
                        break
                    game = None

                game_index += 1
                games_since_checkpoint += 1

                if assigned:
                    variant = headers.get("Variant", "Standard").strip().casefold()
                    result = headers.get("Result", "*")
                    if variant not in ("standard", "chess") or game.errors:
                        counters["games_rejected_variant_or_parse"] += 1
                    elif result not in ("1-0", "0-1", "1/2-1/2"):
                        counters["games_rejected_result"] += 1
                    elif not eligible_rating(headers, min_elo):
                        counters["games_rejected_rating"] += 1
                    else:
                        board = game.board()
                        if getattr(board, "chess960", False):
                            counters["games_rejected_variant_or_parse"] += 1
                        else:
                            teacher.new_game()
                            game_id = f"{source_sha[:16]}:{current_index}"
                            for ply, move in enumerate(game.mainline_moves()):
                                if ply < min_plies or ply > max_plies:
                                    counters["positions_outside_range"] += 1
                                elif (ply - min_plies) % ply_stride != 0:
                                    pass
                                elif board.is_check():
                                    counters["positions_in_check"] += 1
                                else:
                                    label = teacher.evaluate(board, nodes)
                                    if label is None:
                                        counters["positions_without_legal_bestmove"] += 1
                                    else:
                                        counters["mate_scores"] += int(label["mate_score"])
                                        counters["bound_scores"] += int(label["score_bound"])
                                        counters["best_move_captures"] += int(label["best_move_is_capture"])
                                        counters["best_move_promotions"] += int(label["best_move_is_promotion"])
                                        counters["best_move_checks"] += int(label["best_move_gives_check"])
                                        fen = board.fen()
                                        row = {
                                            "game_id": game_id,
                                            "fen": fen,
                                            "score_cp": label["score_cp"],
                                            "result": result_for_side(result, board.turn == chess.WHITE),
                                            "ply": ply,
                                            "in_check": False,
                                            "best_move_uci": label["best_move_uci"],
                                            "best_move_is_capture": label["best_move_is_capture"],
                                            "best_move_is_promotion": label["best_move_is_promotion"],
                                            "best_move_gives_check": label["best_move_gives_check"],
                                            "mate_score": label["mate_score"],
                                            "score_bound": label["score_bound"],
                                            "teacher_id": teacher.engine_id,
                                            "teacher_binary_sha256": engine_sha,
                                            "source_pgn_sha256": source_sha,
                                            "teacher_nodes": nodes,
                                            "teacher_hash_mb": hash_mb,
                                            "teacher_threads": 1,
                                            "teacher_depth": label["teacher_depth"],
                                            "phase": phase_from_fen(fen),
                                            "worker_id": worker_id,
                                        }
                                        out_f.write((json.dumps(row, ensure_ascii=True) + "\n").encode("utf-8"))
                                        written += 1
                                        counters["positions_labelled"] += 1
                                        if written % 1000 == 0:
                                            print(
                                                f"[worker {worker_id}] partidas={game_index:,} "
                                                f"rotuladas={written:,}/{quota if quota > 0 else 'todas'}",
                                                flush=True,
                                            )
                                        if quota > 0 and written >= quota:
                                            break
                                board.push(move)

                if games_since_checkpoint >= checkpoint_games:
                    save_checkpoint(out_f, False)

            # Last committed game / quota / EOF is durable.
            save_checkpoint(out_f, True)
    finally:
        teacher.close()

    final_state = json.loads(state_path.read_text(encoding="utf-8"))
    final_state["elapsed_seconds_this_worker"] = round(time.monotonic() - started, 3)
    atomic_json(state_path, final_state)
    print(
        f"[worker {worker_id}] concluído: {written:,} posições, "
        f"{counters['games_assigned']:,} partidas atribuídas",
        flush=True,
    )
    return final_state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=3000)
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--min-elo", type=int, default=0,
                        help="0 desativa filtro; se >0 exige ambos jogadores com Elo >= valor")
    parser.add_argument("--min-plies", type=int, default=16)
    parser.add_argument("--max-plies", type=int, default=240)
    parser.add_argument("--ply-stride", type=int, default=1,
                        help="rotula cada N plies dentro do intervalo; 1 usa todos")
    parser.add_argument("--max-positions", type=int, default=1_000_000,
                        help="meta global; 0 rotula todas as posições elegíveis")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--checkpoint-games", type=int, default=100)
    parser.add_argument("--nnue", type=Path, default=None,
                        help="opcional: usa uma rede Pipe para o professor; padrão é HCE")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.nodes < 1 or args.hash < 1 or args.workers < 1:
        parser.error("nodes, hash e workers devem ser positivos")
    if args.max_positions > 0:
        args.workers = min(args.workers, args.max_positions)
    if args.min_elo < 0 or args.min_plies < 0 or args.max_plies < args.min_plies:
        parser.error("faixa de plies/min-elo inválida")
    if args.ply_stride < 1 or args.max_positions < 0 or args.checkpoint_games < 1:
        parser.error("ply-stride/checkpoint-games devem ser positivos; max-positions >= 0")
    for path, label in ((args.pgn, "PGN"), (args.engine, "executável")):
        if not path.is_file():
            parser.error(f"{label} não encontrado: {path}")
    if not os.access(args.engine, os.X_OK):
        parser.error(f"executável sem permissão de execução: {args.engine}")
    if args.nnue is not None and not args.nnue.is_file():
        parser.error(f"NNUE não encontrada: {args.nnue}")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output.with_suffix(output.suffix + ".work")
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    source_sha = sha256_file(args.pgn)
    engine_sha = sha256_file(args.engine)
    nnue_sha = sha256_file(args.nnue) if args.nnue else None

    base = args.max_positions // args.workers if args.max_positions else 0
    extra = args.max_positions % args.workers if args.max_positions else 0
    tasks = []
    for worker_id in range(args.workers):
        quota = base + (1 if worker_id < extra else 0) if args.max_positions else 0
        tasks.append((
            worker_id, str(args.pgn.resolve()), str(work_dir), str(args.engine.resolve()),
            str(args.nnue.resolve()) if args.nnue else None,
            source_sha, engine_sha, args.nodes, args.hash, args.min_elo,
            args.min_plies, args.max_plies, args.ply_stride, args.workers,
            quota, args.timeout, args.checkpoint_games, args.resume,
        ))

    config = {
        "format": "Pipe Gemini-style parallel teacher v2",
        "source_sha256": source_sha,
        "engine_sha256": engine_sha,
        "nnue_sha256": nnue_sha,
        "nodes": args.nodes,
        "hash_mb_per_worker": args.hash,
        "workers": args.workers,
        "threads_per_worker": 1,
        "min_elo": args.min_elo,
        "min_plies": args.min_plies,
        "max_plies": args.max_plies,
        "ply_stride": args.ply_stride,
        "max_positions": args.max_positions,
        "tt_policy": "clear once per PGN game; retain transpositions between plies within each game",
        "phase_quotas": False,
        "global_deduplication": False,
    }

    if manifest_path.is_file() and not args.resume and not args.overwrite:
        parser.error(f"manifesto já existe; use --resume ou --overwrite: {manifest_path}")
    if output.exists() and not args.resume and not args.overwrite:
        parser.error(f"saída já existe; use --resume ou --overwrite: {output}")
    if work_dir.exists() and not args.resume and not args.overwrite:
        parser.error(f"diretório de shards já existe; use --resume ou --overwrite: {work_dir}")
    if args.overwrite:
        if output.exists():
            output.unlink()
        if manifest_path.exists():
            manifest_path.unlink()
        if work_dir.exists():
            shutil.rmtree(work_dir)

    work_dir.mkdir(parents=True, exist_ok=True)
    config_path = work_dir / "config.json"
    if config_path.is_file():
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        if old_config != config:
            parser.error("PGN/engine/parâmetros mudaram; não é possível retomar os shards existentes")
    else:
        atomic_json(config_path, config)

    started = time.monotonic()
    context = mp.get_context("fork")
    with context.Pool(processes=args.workers) as pool:
        results = pool.map(_worker, tasks)

    positions = sum(int(result.get("positions_labelled", 0)) for result in results)
    counters: dict[str, int] = {}
    for result in results:
        for key, value in result.get("counters", {}).items():
            counters[key] = counters.get(key, 0) + int(value)

    # Merge only fully checkpointed worker shards. A partial worker raises above;
    # no incomplete output is published under the final path.
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as merged:
        for worker_id in range(args.workers):
            part_path = work_dir / f"worker_{worker_id:02d}.jsonl"
            if not part_path.is_file():
                raise RuntimeError(f"shard ausente: {part_path}")
            with part_path.open("rb") as part:
                shutil.copyfileobj(part, merged, length=1024 * 1024)
        merged.flush()
        os.fsync(merged.fileno())
    os.replace(temporary, output)

    complete = all(bool(result.get("complete")) for result in results)
    target_reached = args.max_positions == 0 or positions >= args.max_positions
    manifest = {
        **config,
        "complete": complete,
        "target_reached": target_reached,
        "requested_positions": args.max_positions,
        "positions_labelled": positions,
        "counters": counters,
        "workers_summary": [
            {
                "worker_id": result["worker_id"],
                "positions_labelled": result["positions_labelled"],
                "games_assigned": result["counters"]["games_assigned"],
                "complete": result["complete"],
                "elapsed_seconds": result["elapsed_seconds_this_worker"],
            }
            for result in results
        ],
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "output": str(output),
        "work_dir": str(work_dir),
        "phase_policy": "no quotas; phase stored for audit only",
        "selection_policy": "sequential PGN traversal; each worker labels every ply matching min/max/stride in assigned games",
        "transposition_policy": "TT retained across FENs within a worker; position replaces board and each go ages the search generation",
        "resume_policy": "per-worker JSONL shard and atomic state file; uncommitted tail truncated on resume",
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
