#!/usr/bin/env python3
"""Rotula um JSONL de posições FEN usando um professor UCI (Pipe HCE por padrão).

Esta etapa é separada da extração do PGN. Lê e escreve linha a linha, mantém um
checkpoint retomável e nunca carrega o conjunto inteiro na memória.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from uci_process import UciProcess
from phase import PHASES, PHASE_CLASSIFIER, validate_phase

try:
    import chess
except ImportError as exc:  # pragma: no cover - host setup
    raise SystemExit("Instale python-chess: python3 -m pip install -r trainer/requirements.txt") from exc

INFO_SCORE = re.compile(r"\bscore\s+(cp|mate)\s+(-?\d+)")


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


class UciTeacher:
    def __init__(self, binary: Path, hash_mb: int, threads: int,
                 nnue: Path | None, timeout: float):
        self.timeout = timeout
        self.uci = UciProcess([str(binary)])
        self.uci.send("uci")
        handshake = self.until(lambda line: line == "uciok", "uciok")
        self.engine_id = next((line[8:] for line in handshake if line.startswith("id name ")), "unknown")
        self.send(f"setoption name Hash value {hash_mb}")
        self.send(f"setoption name Threads value {threads}")
        if nnue is None:
            self.send("setoption name UseNN value false")
        else:
            self.send(f"setoption name NNPath value {nnue}")
            self.send("setoption name UseNN value true")
        self.send("isready")
        self.until(lambda line: line == "readyok", "readyok")

    def send(self, command: str) -> None:
        self.uci.send(command)

    def until(self, predicate, description: str) -> list[str]:
        return self.uci.until(predicate, self.timeout, description)

    def evaluate(self, board: chess.Board, nodes: int) -> tuple[int, bool, bool, bool, bool, int, str] | None:
        self.send("ucinewgame")
        self.send("position fen " + board.fen())
        self.send(f"go nodes {nodes}")
        lines = self.until(lambda line: line.startswith("bestmove "), "bestmove")
        best_tokens = lines[-1].split()
        if len(best_tokens) < 2 or best_tokens[1] in ("(none)", "0000"):
            return None
        try:
            bestmove = chess.Move.from_uci(best_tokens[1])
        except ValueError:
            return None
        if bestmove not in board.legal_moves:
            raise RuntimeError(f"Pipe devolveu lance ilegal: {bestmove} em {board.fen()}")
        selected_score: tuple[int, bool] | None = None
        selected_depth = -1
        for line in lines:
            if not line.startswith("info "):
                continue
            # UCI bound scores are not exact root evaluations. Prefer the
            # final unbounded score at the greatest completed depth.
            if " lowerbound" in line or " upperbound" in line:
                continue
            depth_match = re.search(r"\bdepth\s+(\d+)", line)
            score_match = INFO_SCORE.search(line)
            if not depth_match or not score_match:
                continue
            depth = int(depth_match.group(1))
            if depth < selected_depth:
                continue
            kind, raw_score = score_match.groups()
            selected_depth = depth
            selected_score = (int(raw_score), kind == "mate")
        if selected_score is None:
            return None
        score_cp, mate_score = selected_score
        return (
            score_cp,
            mate_score,
            board.is_capture(bestmove),
            bestmove.promotion is not None,
            board.gives_check(bestmove),
            selected_depth,
            bestmove.uci(),
        )

    def close(self) -> None:
        self.uci.close()


def result_for_side(result: str, white_to_move: bool) -> int:
    if result == "1/2-1/2":
        return 0
    white_won = result == "1-0"
    return 1 if white_won == white_to_move else -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="caminho do JSONL rotulado de saída")
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--hash", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--nnue", type=Path, help="rede anterior validada; omitido = professor HCE clássico")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.nodes, args.hash, args.threads, args.checkpoint_every) < 1:
        parser.error("nodes, hash, threads e checkpoint-every devem ser positivos")
    source = args.candidates.expanduser().resolve()
    engine = args.engine.expanduser().resolve()
    output = args.output.expanduser().resolve()
    nnue = args.nnue.expanduser().resolve() if args.nnue else None
    for path in (source, engine):
        if not path.is_file():
            parser.error(f"arquivo não encontrado: {path}")
    if nnue is not None and not nnue.is_file():
        parser.error(f"NNUE não encontrada: {nnue}")
    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = output.with_suffix(output.suffix + ".state.json")
    config = {"output_schema": "Pipe teacher-labelled JSONL v3",
              "source_sha256": sha256_file(source), "engine_sha256": sha256_file(engine),
              "nnue_sha256": sha256_file(nnue) if nnue else None,
              "nodes": args.nodes, "hash": args.hash, "threads": args.threads,
              "timeout": args.timeout, "checkpoint_every": args.checkpoint_every}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    if args.resume:
        if not state_path.is_file() or not output.is_file():
            parser.error("--resume exige saída e checkpoint existentes")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config_hash") != config_hash:
            parser.error("PGN/candidatos, engine ou parâmetros mudaram; retomada recusada")
        if state.get("complete"):
            print(f"Rotulagem já concluída: {output}")
            return 0
        processed = int(state.get("processed_lines", 0))
        with output.open("r+b") as stream:
            stream.truncate(int(state.get("output_bytes", 0)))
    else:
        if output.exists() and not args.overwrite:
            parser.error(f"saída já existe: {output}; use --overwrite ou outro nome")
        state_path.unlink(missing_ok=True)
        output.with_suffix(output.suffix + ".manifest.json").unlink(missing_ok=True)
        output.write_bytes(b"")
        processed = 0
        state = {"config_hash": config_hash, "processed_lines": 0, "written": 0,
                 "skipped": 0, "output_bytes": 0, "complete": False}
        atomic_json(state_path, state)

    started = time.monotonic()
    teacher = UciTeacher(engine, args.hash, args.threads, nnue, args.timeout)
    written = int(state.get("written", 0)) if args.resume else 0
    skipped = int(state.get("skipped", 0)) if args.resume else 0
    try:
        with source.open("r", encoding="utf-8") as input_stream, output.open("ab") as destination:
            for line_no, raw in enumerate(input_stream, 1):
                if line_no <= processed:
                    continue
                if not raw.strip():
                    processed = line_no
                    continue
                candidate = json.loads(raw)
                fen = candidate.get("fen")
                if not isinstance(fen, str):
                    raise ValueError(f"linha {line_no}: FEN ausente")
                board = chess.Board(fen)
                if not board.is_valid() or board.is_check() or not any(board.legal_moves):
                    skipped += 1
                    processed = line_no
                    continue
                result = candidate.get("result")
                if result not in ("1-0", "0-1", "1/2-1/2"):
                    skipped += 1
                    processed = line_no
                    continue
                label = teacher.evaluate(board, args.nodes)
                processed = line_no
                if label is not None:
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
                        "teacher_binary_sha256": config["engine_sha256"],
                        "teacher_nodes": args.nodes,
                        "teacher_hash_mb": args.hash,
                        "teacher_threads": args.threads,
                        "teacher_depth": depth,
                    })
                    destination.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                    written += 1
                else:
                    skipped += 1

                if processed % args.checkpoint_every == 0 or line_no % args.checkpoint_every == 0:
                    destination.flush()
                    os.fsync(destination.fileno())
                    state = {"config_hash": config_hash, "processed_lines": processed,
                             "written": written, "skipped": skipped,
                             "output_bytes": destination.tell(), "complete": False}
                    atomic_json(state_path, state)
                    print(f"[rotulagem] linhas={processed:,} rotuladas={written:,} descartadas={skipped:,}", flush=True)
            destination.flush()
            os.fsync(destination.fileno())
            output_bytes = destination.tell()
    finally:
        teacher.close()

    if sha256_file(source) != config["source_sha256"]:
        raise RuntimeError("JSONL de candidatas foi modificado durante a rotulagem")
    elapsed_seconds = max(0.0, time.monotonic() - started)
    atomic_json(state_path, {"config_hash": config_hash, "processed_lines": processed,
                             "written": written, "skipped": skipped,
                             "output_bytes": output_bytes, "complete": True})
    manifest = {"format": "Pipe teacher-labelled JSONL v3", "config": config,
                "positions_labelled": written, "positions_skipped": skipped,
                "elapsed_seconds": round(elapsed_seconds, 3),
                "positions_per_second": round(written / elapsed_seconds, 3) if elapsed_seconds > 0 else None,
                "teacher_id": teacher.engine_id, "output": str(output),
                "phase_classifier": PHASE_CLASSIFIER,
                "phase_counts": {phase: 0 for phase in PHASES},
                "filter_candidates": {"capture": 0, "promotion": 0, "checking_move": 0, "mate": 0},
                "note": "score_cp is from the side-to-move perspective; game result is also side-to-move relative. Phase is derived from remaining non-pawn material."}
    with output.open("r", encoding="utf-8") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            row = json.loads(raw)
            phase = validate_phase(row.get("phase"), row.get("fen"))
            manifest["phase_counts"][phase] += 1
            if row.get("best_move_is_capture"):
                manifest["filter_candidates"]["capture"] += 1
            if row.get("best_move_is_promotion"):
                manifest["filter_candidates"]["promotion"] += 1
            if row.get("best_move_gives_check"):
                manifest["filter_candidates"]["checking_move"] += 1
            if row.get("mate_score"):
                manifest["filter_candidates"]["mate"] += 1
    atomic_json(output.with_suffix(output.suffix + ".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
