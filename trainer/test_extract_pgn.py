#!/usr/bin/env python3
"""Integration smoke for random-access seeded PGN game extraction."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import chess
    import chess.pgn
except ImportError:
    print("test_extract_pgn=SKIP: python-chess não instalado")
    raise SystemExit(0)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


PHASE_FENS = {
    "opening": chess.STARTING_FEN,
    "middlegame": "r3k2r/ppp2ppp/8/3p4/3P4/8/PPP2PPP/R3K2R w KQkq - 0 1",
    # K+R vs K: still a genuine non-terminal endgame. K vs K is
    # automatically drawn as insufficient material, so it cannot generate
    # legal continuation positions for this integration fixture.
    "endgame": "8/8/8/8/8/2k5/8/R1K5 w - - 0 1",
}


# Guard against accidentally using an automatically drawn synthetic endgame.
_endgame_board = chess.Board(PHASE_FENS["endgame"])
if _endgame_board.is_insufficient_material():
    raise RuntimeError("fixture endgame deve permitir continuação (use K+R vs K, não K vs K)")

def make_game(seed: int, phase: str) -> chess.pgn.Game:
    rng = random.Random(seed)
    game = chess.pgn.Game()
    board = chess.Board(PHASE_FENS[phase])
    game.setup(board)
    node = game
    for _ in range(72):
        legal = list(board.legal_moves)
        if not legal:
            break
        candidates = []
        for move in legal:
            if board.is_capture(move) or move.promotion is not None:
                continue
            board.push(move)
            terminal = board.is_game_over()
            board.pop()
            if not terminal:
                candidates.append(move)
        if not candidates:
            break
        move = rng.choice(candidates)
        node = node.add_variation(move)
        board.push(move)
        if board.is_game_over():
            break
    game.headers.update({
        "Event": "Pipe random-offset smoke",
        "Site": "local",
        "Date": "2026.12.22",
        "Round": str(seed),
        "White": f"W{seed}",
        "Black": f"B{seed}",
        "Result": "1/2-1/2",
        "WhiteElo": "2400",
        "BlackElo": "2400",
        "Variant": "Standard",
        "Termination": "Normal",
    })
    return game


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"falha: {' '.join(command)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-pgn-random-extract-") as tmp:
        work = Path(tmp)
        pgn = work / "games.pgn"
        with pgn.open("w", encoding="utf-8") as stream:
            game_number = 0
            for phase in ("opening", "middlegame", "endgame"):
                for seed in range(1, 13):
                    game_number += 1
                    game = make_game(seed + game_number * 100, phase)
                    stream.write(game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False)))
                    stream.write("\n\n")

        outputs = [work / "seed-a.jsonl", work / "seed-b-parallel.jsonl",
                   work / "seed-b-parallel-repeat.jsonl"]
        run_specs = ((20261222, 1), (20261223, 2), (20261223, 2))
        for index, (seed, workers) in enumerate(run_specs):
            output = outputs[index]
            command = [sys.executable, str(HERE / "extract_pgn.py"), str(pgn),
                       "--output", str(output), "--max-positions", "20",
                       "--positions-per-game", "4", "--min-ply-gap", "8",
                       "--min-plies", "8", "--max-plies", "60", "--min-elo", "2200",
                       "--seed", str(seed), "--workers", str(workers),
                       "--max-game-attempts", "600", "--checkpoint-every-games", "2"]
            run(command)
            if index == 0:
                run(command + ["--resume"])

        rows = []
        for output in outputs:
            with output.open("r", encoding="utf-8") as stream:
                rows.append([json.loads(line) for line in stream if line.strip()])
        for sample in rows:
            hashes = [item["position_hash"] for item in sample]
            if len(hashes) != len(set(hashes)):
                raise AssertionError("extração emitiu posições duplicadas")
            if len(sample) != 20:
                raise AssertionError(f"esperadas 20 posições, recebidas {len(sample)}")
        if rows[1] != rows[2]:
            raise AssertionError("a mesma seed paralela não reproduziu os mesmos registros")
        if {item["fen"] for item in rows[0]} == {item["fen"] for item in rows[1]}:
            raise AssertionError("seeds diferentes não alteraram a amostra")
        unique_games = len({item["game_id"] for item in rows[0]})
        if unique_games < 2:
            raise AssertionError("a amostra não usou partidas distintas")
        manifest = json.loads(outputs[0].with_suffix(outputs[0].suffix + ".manifest.json").read_text())
        if manifest["unique_games_examined"] >= 24:
            raise AssertionError("o extrator examinou todos os jogos; deveria parar antecipadamente")
        if manifest["selected_unique_positions"] != 20:
            raise AssertionError("manifesto não registra a meta exata")
        if manifest["phase_positions_selected"] != {"opening": 4, "middlegame": 12, "endgame": 4}:
            raise AssertionError(f"cotas de fase não foram cumpridas: {manifest['phase_positions_selected']}")
        print("test_extract_pgn=PASS: offsets, modo paralelo, parada antecipada, limite exato, seed e retomada")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
