#!/usr/bin/env python3
"""Extract seeded positions by visiting random PGN games on demand.

This stage does NOT scan/count the complete PGN. It chooses seeded random byte
offsets, locates a nearby [Event "..."] header using a bounded mmap search,
parses only that game, selects spaced non-check positions, and stops as soon as
--max-positions is met. A byte-offset sampler is intentionally approximate
(longer games occupy more bytes and therefore have a slightly higher selection
probability); it avoids a full-file game index and keeps RAM use bounded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any, Iterator

from phase import PHASES, PHASE_CLASSIFIER, allocate_phase_quotas, phase_from_fen, phase_units_from_fen

try:  # Imported lazily in practice; low-level sampling tests need no python-chess.
    import chess
    import chess.pgn
except ImportError:  # pragma: no cover - checked in main()
    chess = None  # type: ignore[assignment]

SAMPLER_VERSION = "seeded-random-game-offset-v5-phase-stratified"
EVENT_MARKER = b'[Event "'
EVENT_LINE_RE = re.compile(rb'^\[Event\s+"(?:[^"\\]|\\.)*"\]\s*$')
FINGERPRINT_CHUNK = 64 * 1024
INITIAL_BACKTRACK_WINDOW = 64 * 1024
MAX_BACKTRACK_WINDOW = 8 * 1024 * 1024
FORWARD_HEADER_WINDOW = 1024 * 1024


def require_chess() -> None:
    if chess is None:
        raise SystemExit(
            "Dependência ausente. Ative o ambiente Python e execute: "
            "python3 -m pip install -r trainer/requirements.txt"
        )


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def quick_file_fingerprint(path: Path) -> tuple[str, int]:
    """Fingerprint using metadata plus three bounded samples, never a full-file read."""
    stat = path.stat()
    size = stat.st_size
    digest = hashlib.sha256()
    digest.update(f"{size}:{stat.st_mtime_ns}".encode("ascii"))
    if size:
        offsets = sorted({0, max(0, size // 2 - FINGERPRINT_CHUNK // 2), max(0, size - FINGERPRINT_CHUNK)})
        with path.open("rb") as stream:
            for offset in offsets:
                stream.seek(offset)
                chunk = stream.read(FINGERPRINT_CHUNK)
                digest.update(offset.to_bytes(8, "little"))
                digest.update(len(chunk).to_bytes(4, "little"))
                digest.update(chunk)
    return digest.hexdigest(), size


def _is_event_header(mapping: mmap.mmap, position: int) -> bool:
    if position < 0 or position + len(EVENT_MARKER) > len(mapping):
        return False
    if mapping[position:position + len(EVENT_MARKER)] != EVENT_MARKER:
        return False
    if position > 0 and mapping[position - 1] not in (10, 13):
        if not (position == 3 and mapping[:3] == b"\xef\xbb\xbf"):
            return False
    line_end = mapping.find(b"\n", position)
    if line_end < 0:
        line_end = len(mapping)
    line = mapping[position:line_end].rstrip(b"\r\n")
    return EVENT_LINE_RE.match(line) is not None


def find_game_start(mapping: mmap.mmap, byte_offset: int) -> int | None:
    """Find a nearby preceding Event header without searching the whole prefix.

    Searches backwards in exponentially growing, non-overlapping windows. The
    maximum backward distance is bounded so a pathological giant/malformed PGN
    record cannot turn one random sample into a scan of hundreds of megabytes.
    """
    size = len(mapping)
    if not size:
        return None
    byte_offset = max(0, min(byte_offset, size - 1))

    # Include a marker that begins exactly at the random offset.
    right = min(size, byte_offset + len(EVENT_MARKER))
    backtrack_floor = max(0, byte_offset - MAX_BACKTRACK_WINDOW)
    window = INITIAL_BACKTRACK_WINDOW
    left = max(backtrack_floor, right - window)
    while True:
        position = mapping.rfind(EVENT_MARKER, left, right)
        while position >= left:
            if _is_event_header(mapping, position):
                return position
            position = mapping.rfind(EVENT_MARKER, left, position)

        if left == backtrack_floor:
            break

        # Continue into the next earlier region. Keep only a marker-sized
        # overlap so a header crossing the window boundary is not missed.
        right = min(size, left + len(EVENT_MARKER) - 1)
        window = min(window * 2, MAX_BACKTRACK_WINDOW)
        left = max(backtrack_floor, right - window)

    # Only when the random offset is close to the beginning can the byte lie
    # before the first game. Search forward a bounded distance for that header.
    if byte_offset <= FORWARD_HEADER_WINDOW:
        forward_end = min(size, byte_offset + FORWARD_HEADER_WINDOW)
        position = mapping.find(EVENT_MARKER, byte_offset, forward_end)
        while position >= 0:
            if _is_event_header(mapping, position):
                return position
            position = mapping.find(EVENT_MARKER, position + 1, forward_end)
    return None


def deterministic_u64(seed: int, attempt: int, salt: str = "") -> int:
    payload = f"{SAMPLER_VERSION}:{seed}:{attempt}:{salt}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def select_game_positions(candidates: list[tuple[int, str, str]], *, seed: int,
                          game_key: str, positions_per_game: int,
                          min_ply_gap: int) -> list[tuple[int, str, str]]:
    """Seeded random greedy selection with a minimum distance between sampled plies."""
    if not candidates:
        return []
    rng = random.Random(deterministic_u64(seed, 0, game_key))
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    selected: list[tuple[int, str]] = []
    for candidate in shuffled:
        ply = candidate[0]
        if all(abs(ply - previous_ply) >= min_ply_gap for previous_ply, _, _ in selected):
            selected.append(candidate)
            if positions_per_game > 0 and len(selected) >= positions_per_game:
                break
    selected.sort(key=lambda item: item[0])
    return selected


def parse_elo(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        rating = int(value)
    except (TypeError, ValueError):
        return None
    return rating if 0 < rating < 4000 else None


def game_is_eligible(game: Any, min_elo: int, include_time_forfeit: bool = False) -> bool:
    variant = game.headers.get("Variant", "Standard").strip().casefold()
    if variant not in ("standard", "chess") or game.errors:
        return False
    if game.headers.get("Result", "*") not in ("1-0", "0-1", "1/2-1/2"):
        return False
    termination = game.headers.get("Termination", "").casefold()
    low_quality_terminations = ("time forfeit", "abandoned", "aborted", "rules infraction")
    if not include_time_forfeit and any(term in termination for term in low_quality_terminations):
        return False
    if min_elo > 0:
        white_elo = parse_elo(game.headers.get("WhiteElo"))
        black_elo = parse_elo(game.headers.get("BlackElo"))
        if white_elo is None or black_elo is None or min(white_elo, black_elo) < min_elo:
            return False
    return True


def read_game_at(path: Path, game_offset: int) -> Any | None:
    """Parse exactly one game from a byte offset using python-chess."""
    with path.open("rb") as raw:
        raw.seek(game_offset)
        text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=None)
        try:
            return chess.pgn.read_game(text)
        finally:
            # Keep ownership/closing deterministic through the raw context.
            try:
                text.detach()
            except (ValueError, OSError):
                pass


def collect_game_candidates(game: Any, *, source_fingerprint: str, file_index: int,
                             source_path: Path, game_offset: int, min_elo: int,
                             min_plies: int, max_plies: int, seed: int,
                             positions_per_game: int, min_ply_gap: int,
                             include_time_forfeit: bool) -> list[dict[str, Any]]:
    if not game_is_eligible(game, min_elo, include_time_forfeit):
        return []

    moves = list(game.mainline_moves())
    board = game.board()
    structural: list[tuple[int, str, str]] = []
    for ply, move in enumerate(moves):
        if min_plies <= ply <= max_plies:
            if board.is_valid() and not board.is_check() and any(board.legal_moves):
                fen = board.fen()
                structural.append((ply, fen, phase_from_fen(fen)))
        board.push(move)

    game_key = f"{source_fingerprint}:{file_index}:{game_offset}"
    selected = select_game_positions(
        structural, seed=seed, game_key=game_key,
        positions_per_game=positions_per_game, min_ply_gap=min_ply_gap,
    )
    if not selected:
        return []

    headers = game.headers
    return [
        {
            "game_id": game_key,
            "source_file": source_path.name,
            "source_pgn_fingerprint": source_fingerprint,
            "source_file_index": file_index,
            "game_offset_bytes": game_offset,
            "ply": ply,
            "fen": fen,
            "position_hash": hashlib.blake2b(" ".join(fen.split()[:4]).encode("ascii"), digest_size=16).hexdigest(),
            "result": headers.get("Result", "*"),
            "white_elo": parse_elo(headers.get("WhiteElo")),
            "black_elo": parse_elo(headers.get("BlackElo")),
            "white": headers.get("White", ""),
            "black": headers.get("Black", ""),
            "event": headers.get("Event", ""),
            "date": headers.get("UTCDate", headers.get("Date", "")),
            "phase": phase,
            "phase_units": phase_units_from_fen(fen),
        }
        for ply, fen, phase in selected
    ]




# Process-local PGN mappings used by the optional parallel sampler. Each worker
# owns its own file handles and mmaps; the OS shares cached file pages.
_PARALLEL_SOURCES: list[tuple[mmap.mmap, Path, str, int, Any]] = []
_PARALLEL_CONFIG: dict[str, Any] = {}

def _read_game_from_handle(handle: Any, game_offset: int) -> Any | None:
    handle.seek(game_offset)
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", errors="replace", newline=None)
    try:
        return chess.pgn.read_game(text)
    finally:
        try:
            text.detach()
        except (ValueError, OSError):
            pass

def _parallel_worker_init(inputs: list[tuple[str, str, int]], config: dict[str, Any]) -> None:
    global _PARALLEL_SOURCES, _PARALLEL_CONFIG
    _PARALLEL_CONFIG = config
    _PARALLEL_SOURCES = []
    for path_string, fingerprint, size in inputs:
        path = Path(path_string)
        handle = path.open("rb")
        mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        _PARALLEL_SOURCES.append((mapping, path, fingerprint, size, handle))

def _parallel_extract_attempt(attempt: int) -> dict[str, Any]:
    cfg = _PARALLEL_CONFIG
    total_bytes = cfg["total_bytes"]
    absolute = deterministic_u64(cfg["seed"], attempt, "global-offset") % total_bytes
    file_index = 0
    local = absolute
    for index, (_, _, _, size, _) in enumerate(_PARALLEL_SOURCES):
        if local < size:
            file_index = index
            break
        local -= size
    mapping, path, fingerprint, _size, handle = _PARALLEL_SOURCES[file_index]
    game_offset = find_game_start(mapping, int(local))
    if game_offset is None:
        return {"attempt": attempt, "game_id": None, "status": "no_header", "rows": []}
    game_id = f"{fingerprint[:16]}:{file_index}:{game_offset}"
    game = _read_game_from_handle(handle, game_offset)
    if game is None or not game_is_eligible(game, cfg["min_elo"], cfg["include_time_forfeit"]):
        return {"attempt": attempt, "game_id": game_id, "status": "rejected", "rows": []}
    rows = collect_game_candidates(
        game, source_fingerprint=fingerprint, file_index=file_index, source_path=path,
        game_offset=game_offset, min_elo=cfg["min_elo"], min_plies=cfg["min_plies"],
        max_plies=cfg["max_plies"], seed=cfg["seed"],
        positions_per_game=cfg["positions_per_game"], min_ply_gap=cfg["min_ply_gap"],
        include_time_forfeit=cfg["include_time_forfeit"],
    )
    return {"attempt": attempt, "game_id": game_id,
            "status": "ok" if rows else "no_candidates", "rows": rows}


def rebuild_indexes(database: sqlite3.Connection, output: Path) -> dict[str, int]:
    phase_counts = {phase: 0 for phase in PHASES}
    with output.open("r", encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            position_hash = row.get("position_hash")
            game_id = row.get("game_id")
            if not isinstance(position_hash, str) or len(position_hash) != 32:
                raise ValueError(f"JSONL de retomada inválido na linha {line_no}: position_hash")
            if not isinstance(game_id, str) or not game_id:
                raise ValueError(f"JSONL de retomada inválido na linha {line_no}: game_id")
            database.execute("INSERT OR IGNORE INTO seen(position_hash) VALUES (?)", (position_hash,))
            database.execute("INSERT OR IGNORE INTO visited_games(game_id) VALUES (?)", (game_id,))
            phase = row.get("phase") or phase_from_fen(row["fen"])
            if phase in phase_counts:
                phase_counts[phase] += 1
    database.commit()
    return phase_counts


def checkpoint_state(state_path: Path, *, config_hash: str, attempts: int,
                     selected_count: int, output_bytes: int, complete: bool,
                     stats: dict[str, int] | None = None) -> None:
    payload = {
        "sampler_version": SAMPLER_VERSION,
        "config_hash": config_hash,
        "attempts": attempts,
        "selected_count": selected_count,
        "output_bytes": output_bytes,
        "complete": complete,
    }
    if stats:
        payload.update(stats)
    atomic_json(state_path, payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", nargs="+", type=Path, help="um ou mais arquivos PGN")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSONL de saída (caminho explícito)")
    parser.add_argument("--max-positions", type=int, required=True,
                        help="número máximo de posições únicas; a extração para ao atingir esse total")
    parser.add_argument("--positions-per-game", type=int, default=0,
                        help="máximo por jogo; padrão 0 = todas as posições espaçadas; valor positivo limita")
    parser.add_argument("--min-ply-gap", type=int, default=16,
                        help="distância mínima entre posições da mesma partida; padrão 16 meios-lances")
    parser.add_argument("--min-plies", type=int, default=16)
    parser.add_argument("--max-plies", type=int, default=240)
    parser.add_argument("--min-elo", type=int, default=2200,
                        help="rating mínimo dos dois jogadores; 0 desativa")
    parser.add_argument("--opening-fraction", type=float, default=0.20,
                        help="fração-alvo de posições de abertura; padrão 0.20")
    parser.add_argument("--middlegame-fraction", type=float, default=0.60,
                        help="fração-alvo de posições de meio-jogo; padrão 0.60")
    parser.add_argument("--endgame-fraction", type=float, default=0.20,
                        help="fração-alvo de posições de final; padrão 0.20")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--workers", type=int, default=1,
                        help="processos para analisar partidas sorteadas em paralelo; padrão 1")
    parser.add_argument("--include-time-forfeit", action="store_true")
    parser.add_argument("--max-game-attempts", type=int, default=0,
                        help="máximo de offsets tentados; 0 calcula um limite automático")
    parser.add_argument("--checkpoint-every-games", type=int, default=25,
                        help="salva retomada a cada N partidas únicas; padrão 25")
    parser.add_argument("--progress-every-games", type=int, default=0,
                        help="imprime progresso a cada N partidas únicas; 0 desativa")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    require_chess()

    if args.max_positions < 1:
        parser.error("--max-positions deve ser maior que zero")
    if args.positions_per_game < 0 or args.min_ply_gap < 1:
        parser.error("positions-per-game deve ser >=0 e min-ply-gap deve ser >=1")
    if args.min_plies < 0 or args.max_plies < args.min_plies:
        parser.error("intervalo de plies inválido")
    if args.min_elo < 0 or args.max_game_attempts < 0 or args.workers < 1:
        parser.error("min-elo/max-game-attempts não podem ser negativos e workers deve ser positivo")
    phase_fractions = {
        "opening": args.opening_fraction,
        "middlegame": args.middlegame_fraction,
        "endgame": args.endgame_fraction,
    }
    try:
        phase_quotas = allocate_phase_quotas(args.max_positions, phase_fractions)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.checkpoint_every_games < 1 or args.progress_every_games < 0:
        parser.error("checkpoint-every-games deve ser positivo e progress-every-games >=0")

    inputs = [p.expanduser().resolve() for p in args.pgn]
    for path in inputs:
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f"PGN inexistente ou vazio: {path}")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = output.with_suffix(output.suffix + ".state.json")
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    database_path = output.with_suffix(output.suffix + ".seen.sqlite3")

    fingerprints_sizes = [quick_file_fingerprint(path) for path in inputs]
    fingerprints = [item[0] for item in fingerprints_sizes]
    sizes = [item[1] for item in fingerprints_sizes]
    total_bytes = sum(sizes)
    config = {
        "sampler_version": SAMPLER_VERSION,
        "inputs": [str(path) for path in inputs],
        "fingerprints": fingerprints,
        "sizes_bytes": sizes,
        "max_positions": args.max_positions,
        "positions_per_game": args.positions_per_game,
        "min_ply_gap": args.min_ply_gap,
        "min_plies": args.min_plies,
        "max_plies": args.max_plies,
        "min_elo": args.min_elo,
        "include_time_forfeit": args.include_time_forfeit,
        "phase_fractions": phase_fractions,
        "phase_quotas": phase_quotas,
        "phase_classifier": PHASE_CLASSIFIER,
        "seed": args.seed,
        "workers": args.workers,
        "sampling": "seeded_random_byte_offsets_to_nearby_Event_header_bounded_backtrack",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()

    if args.max_game_attempts:
        max_attempts = args.max_game_attempts
    else:
        per_game = args.positions_per_game or max(1, (args.max_plies - args.min_plies + 1) // args.min_ply_gap)
        estimated_games = math.ceil(args.max_positions / max(1, per_game))
        max_attempts = max(1000, estimated_games * 60)

    if args.resume:
        if not output.is_file() or not state_path.is_file():
            parser.error("--resume exige JSONL parcial e .state.json")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config_hash") != config_hash:
            parser.error("PGN, seed ou parâmetros mudaram; retomada recusada")
        if state.get("complete"):
            print(f"Extração já concluída: {output} ({state.get('selected_count', 0)} posições).")
            return 0
        attempts = int(state.get("attempts", 0))
        selected_count = int(state.get("selected_count", 0))
        stats = {
            "unique_games_examined": int(state.get("unique_games_examined", 0)),
            "rejected_games": int(state.get("rejected_games", 0)),
            "games_without_structural_candidates": int(state.get("games_without_structural_candidates", 0)),
            "duplicate_positions_skipped": int(state.get("duplicate_positions_skipped", 0)),
            "phase_quota_skipped": int(state.get("phase_quota_skipped", 0)),
        }
        with output.open("r+b") as stream:
            stream.truncate(int(state.get("output_bytes", 0)))
    else:
        if output.exists() and not args.overwrite:
            parser.error(f"saída já existe: {output}; use --overwrite ou outro nome")
        for path in (state_path, manifest_path, database_path):
            path.unlink(missing_ok=True)
        output.write_bytes(b"")
        attempts = 0
        selected_count = 0
        stats = {
            "unique_games_examined": 0,
            "rejected_games": 0,
            "games_without_structural_candidates": 0,
            "duplicate_positions_skipped": 0,
            "phase_quota_skipped": 0,
        }
        checkpoint_state(state_path, config_hash=config_hash, attempts=0,
                         selected_count=0, output_bytes=0, complete=False, stats=stats)

    # Keep the on-disk visited-game index across --resume. It stores rejected
    # and candidate-empty games too, preventing the same random games from
    # being reparsed after interruption. If the DB was removed, rebuild from
    # the committed JSONL prefix (which still guarantees position deduplication).
    if not args.resume:
        database_path.unlink(missing_ok=True)
    database = sqlite3.connect(database_path)
    database.execute("PRAGMA journal_mode=OFF")
    database.execute("PRAGMA synchronous=OFF")
    database.execute("CREATE TABLE IF NOT EXISTS seen(position_hash TEXT PRIMARY KEY) WITHOUT ROWID")
    database.execute("CREATE TABLE IF NOT EXISTS visited_games(game_id TEXT PRIMARY KEY) WITHOUT ROWID")
    phase_counts = rebuild_indexes(database, output)

    sources: list[tuple[Any, Path, str, int]] = []
    try:
        for path, fingerprint, size in zip(inputs, fingerprints, sizes):
            raw = path.open("rb")
            mapping = mmap.mmap(raw.fileno(), 0, access=mmap.ACCESS_READ)
            sources.append((mapping, path, fingerprint, size))

        started = time.monotonic()
        new_games_examined = 0
        last_checkpoint_games = 0

        def consume_attempt(result: dict[str, Any], destination: Any) -> None:
            nonlocal attempts, selected_count, new_games_examined, last_checkpoint_games
            game_id = result.get("game_id")
            attempts += 1
            if game_id is None:
                return
            seen_game = database.execute(
                "INSERT OR IGNORE INTO visited_games(game_id) VALUES (?)", (game_id,)
            ).rowcount
            if not seen_game:
                return

            new_games_examined += 1
            stats["unique_games_examined"] += 1
            status = result["status"]
            if status == "rejected":
                stats["rejected_games"] += 1
            elif status == "no_candidates":
                stats["games_without_structural_candidates"] += 1
            elif status == "ok":
                for row in result["rows"]:
                    if selected_count >= args.max_positions:
                        break
                    phase = row["phase"]
                    if phase_counts[phase] >= phase_quotas[phase]:
                        stats["phase_quota_skipped"] += 1
                        continue
                    inserted = database.execute(
                        "INSERT OR IGNORE INTO seen(position_hash) VALUES (?)",
                        (row["position_hash"],),
                    ).rowcount
                    if not inserted:
                        stats["duplicate_positions_skipped"] += 1
                        continue
                    destination.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                    selected_count += 1
                    phase_counts[phase] += 1

            if (new_games_examined - last_checkpoint_games) >= args.checkpoint_every_games:
                destination.flush()
                os.fsync(destination.fileno())
                checkpoint_state(state_path, config_hash=config_hash, attempts=attempts,
                                 selected_count=selected_count, output_bytes=destination.tell(),
                                 complete=False, stats=stats)
                database.commit()
                last_checkpoint_games = new_games_examined
            if args.progress_every_games and new_games_examined % args.progress_every_games == 0:
                print(f"[amostragem] partidas examinadas={new_games_examined:,}; "
                      f"posições={selected_count:,}/{args.max_positions:,}", flush=True)

        with output.open("ab") as destination:
            if args.workers == 1:
                while selected_count < args.max_positions and attempts < max_attempts:
                    attempt = attempts
                    absolute = deterministic_u64(args.seed, attempt, "global-offset") % total_bytes
                    file_index = 0
                    local = absolute
                    for index, (_, _, _, size) in enumerate(sources):
                        if local < size:
                            file_index = index
                            break
                        local -= size
                    mapping, path, fingerprint, _ = sources[file_index]
                    game_offset = find_game_start(mapping, int(local))
                    if game_offset is None:
                        consume_attempt({"attempt": attempt, "game_id": None, "status": "no_header", "rows": []}, destination)
                        continue
                    game_id = f"{fingerprint[:16]}:{file_index}:{game_offset}"
                    game = read_game_at(path, game_offset)
                    if game is None or not game_is_eligible(game, args.min_elo, args.include_time_forfeit):
                        result = {"attempt": attempt, "game_id": game_id, "status": "rejected", "rows": []}
                    else:
                        rows = collect_game_candidates(
                            game, source_fingerprint=fingerprint, file_index=file_index,
                            source_path=path, game_offset=game_offset, min_elo=args.min_elo,
                            min_plies=args.min_plies, max_plies=args.max_plies, seed=args.seed,
                            positions_per_game=args.positions_per_game, min_ply_gap=args.min_ply_gap,
                            include_time_forfeit=args.include_time_forfeit,
                        )
                        result = {"attempt": attempt, "game_id": game_id,
                                  "status": "ok" if rows else "no_candidates", "rows": rows}
                    consume_attempt(result, destination)
            else:
                worker_inputs = [(str(path), fingerprint, size)
                                 for path, fingerprint, size in zip(inputs, fingerprints, sizes)]
                worker_config = {
                    "seed": args.seed, "total_bytes": total_bytes, "min_elo": args.min_elo,
                    "min_plies": args.min_plies, "max_plies": args.max_plies,
                    "positions_per_game": args.positions_per_game, "min_ply_gap": args.min_ply_gap,
                    "include_time_forfeit": args.include_time_forfeit,
                }
                context = mp.get_context("spawn")
                with context.Pool(processes=args.workers, initializer=_parallel_worker_init,
                                  initargs=(worker_inputs, worker_config)) as pool:
                    while selected_count < args.max_positions and attempts < max_attempts:
                        batch_size = min(args.workers * 4, max_attempts - attempts)
                        batch = range(attempts, attempts + batch_size)
                        for result in pool.imap(_parallel_extract_attempt, batch, chunksize=1):
                            consume_attempt(result, destination)
                            if selected_count >= args.max_positions:
                                break

            destination.flush()
            os.fsync(destination.fileno())
            output_bytes = destination.tell()
            checkpoint_state(state_path, config_hash=config_hash, attempts=attempts,
                             selected_count=selected_count, output_bytes=output_bytes,
                             complete=False, stats=stats)
            database.commit()

        if [quick_file_fingerprint(path) for path in inputs] != fingerprints_sizes:
            raise RuntimeError("um PGN foi modificado durante a amostragem; extração cancelada")
        complete = selected_count >= args.max_positions and phase_counts == phase_quotas
        checkpoint_state(state_path, config_hash=config_hash, attempts=attempts,
                         selected_count=selected_count, output_bytes=output_bytes,
                         complete=complete, stats=stats)
        manifest = {
            "format": "Pipe random-game candidate positions JSONL v5",
            "sampler_version": SAMPLER_VERSION,
            "config": config,
            "config_hash": config_hash,
            "requested_positions": args.max_positions,
            "selected_unique_positions": selected_count,
            "unique_games_examined": stats["unique_games_examined"],
            "rejected_games": stats["rejected_games"],
            "games_without_structural_candidates": stats["games_without_structural_candidates"],
            "duplicate_positions_skipped": stats["duplicate_positions_skipped"],
            "phase_quota_skipped": stats["phase_quota_skipped"],
            "phase_classifier": PHASE_CLASSIFIER,
            "phase_fractions_requested": phase_fractions,
            "phase_quotas": phase_quotas,
            "phase_positions_selected": phase_counts,
            "random_offset_attempts": attempts,
            "max_game_attempts": max_attempts,
            "max_header_backtrack_bytes": MAX_BACKTRACK_WINDOW,
            "selection": "seeded byte-offset sampling; bounded header lookup; parse only selected games; phase-stratified quotas; per-game spaced plies; SQLite deduplication",
            "workers": args.workers,
            "sampling_bias": "byte-weighted, not exactly uniform by game; longer PGN games have proportionally more bytes; offsets requiring more than 8 MiB backward header search are skipped",
            "dedupe_key": "first four FEN fields (piece placement, side, castling, en-passant)",
            "output": str(output),
            "output_bytes": output_bytes,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "complete": complete,
            "attempt_limit_reached": attempts >= max_attempts and selected_count < args.max_positions,
            "teacher_labels": False,
        }
        atomic_json(manifest_path, manifest)
        if selected_count < args.max_positions:
            print(f"AVISO: limite solicitado não alcançado ({selected_count}/{args.max_positions}). "
                  f"Tentativas: {attempts}/{max_attempts}. Pode retomar com --resume ou aumentar "
                  f"--max-game-attempts.", flush=True)
        print(json.dumps({
            "requested_positions": args.max_positions,
            "selected_unique_positions": selected_count,
            "unique_games_examined": stats["unique_games_examined"],
            "rejected_games": stats["rejected_games"],
            "games_without_structural_candidates": stats["games_without_structural_candidates"],
            "duplicate_positions_skipped": stats["duplicate_positions_skipped"],
            "phase_quota_skipped": stats["phase_quota_skipped"],
            "phase_positions_selected": phase_counts,
            "phase_quotas": phase_quotas,
            "random_offset_attempts": attempts,
            "elapsed_seconds": manifest["elapsed_seconds"],
            "output": str(output),
            "manifest": str(manifest_path),
        }, ensure_ascii=False, indent=2))
        return 0 if selected_count == args.max_positions else 2
    except KeyboardInterrupt:
        with output.open("ab") as stream:
            stream.flush()
            os.fsync(stream.fileno())
            output_bytes = stream.tell()
        checkpoint_state(state_path, config_hash=config_hash, attempts=attempts,
                         selected_count=selected_count, output_bytes=output_bytes,
                         complete=False, stats=stats)
        database.commit()
        print("\nInterrompido. Estado salvo; retome com os mesmos argumentos e --resume.", flush=True)
        return 130
    finally:
        database.close()
        for mapping, _, _, _ in sources:
            try:
                mapping.close()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
