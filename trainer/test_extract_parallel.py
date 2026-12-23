#!/usr/bin/env python3
"""Integration test for Gemini-style PGN parsing + independent Pipe UCI workers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import chess
    import chess.pgn
except ImportError:
    print("test_extract_parallel=SKIP: python-chess não instalado")
    raise SystemExit(0)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-gemini-extract-") as temp:
        work = Path(temp)
        pgn_path = work / "games.pgn"
        with pgn_path.open("w", encoding="utf-8") as stream:
            for game_no in range(4):
                game = chess.pgn.Game()
                game.headers["Event"] = f"Synthetic {game_no}"
                game.headers["White"] = f"White {game_no}"
                game.headers["Black"] = f"Black {game_no}"
                game.headers["Result"] = "1-0"
                board = game.board()
                moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]
                node = game
                for move_text in moves:
                    move = chess.Move.from_uci(move_text)
                    if move not in board.legal_moves:
                        raise AssertionError(f"movimento sintético ilegal: {move_text}")
                    node = node.add_variation(move)
                    board.push(move)
                stream.write(str(game) + "\n\n")

        fake_engine = work / "fake_pipe_uci.py"
        fake_engine.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, chess\n"
            "board = chess.Board()\n"
            "for raw in sys.stdin:\n"
            " c = raw.strip()\n"
            " if c == 'uci':\n"
            "  print('id name Pipe Fake UCI', flush=True); print('uciok', flush=True)\n"
            " elif c == 'isready': print('readyok', flush=True)\n"
            " elif c.startswith('position fen '): board = chess.Board(c[13:])\n"
            " elif c.startswith('go nodes '):\n"
            "  moves = list(board.legal_moves)\n"
            "  if not moves: print('bestmove 0000', flush=True)\n"
            "  else:\n"
            "   move = moves[0].uci()\n"
            "   print('info depth 1 score cp 37 nodes 1 pv ' + move, flush=True)\n"
            "   print('bestmove ' + move, flush=True)\n"
            " elif c == 'quit': break\n",
            encoding="utf-8",
        )
        fake_engine.chmod(0o755)

        output = work / "teacher.jsonl"
        command = [
            sys.executable, str(HERE / "extract_parallel.py"), str(pgn_path),
            "--engine", str(fake_engine), "--output", str(output),
            "--nodes", "3000", "--hash", "1", "--workers", "2",
            "--min-elo", "0", "--min-plies", "0", "--max-plies", "5",
            "--ply-stride", "1", "--max-positions", "0",
            "--checkpoint-games", "1", "--timeout", "5",
        ]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"extrator Gemini-style falhou:\n{result.stdout}\n{result.stderr}")

        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line]
        manifest_path = output.with_suffix(output.suffix + ".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(rows) != 24 or manifest.get("positions_labelled") != 24:
            raise AssertionError(f"esperadas 24 posições, obtidas {len(rows)}")
        if not manifest.get("complete") or not manifest.get("target_reached"):
            raise AssertionError("manifesto não marcou a varredura completa")
        if manifest.get("phase_quotas") is not False:
            raise AssertionError("extrator aplicou quotas de fase inesperadas")
        if any(row.get("score_cp") != 37 for row in rows):
            raise AssertionError("score do professor incorreto")
        if any(row.get("score_bound") is not False for row in rows):
            raise AssertionError("score sem bound marcado incorretamente")
        if len({row["game_id"] for row in rows}) != 4:
            raise AssertionError("game_id não preservou as quatro partidas")

        # Re-run through --resume: complete worker shards must be reusable.
        resume_command = command + ["--resume"]
        resumed = subprocess.run(resume_command, cwd=ROOT, text=True, capture_output=True, timeout=60)
        if resumed.returncode != 0:
            raise RuntimeError(f"retomada de shards completos falhou:\n{resumed.stdout}\n{resumed.stderr}")
        rows_after = [line for line in output.read_text(encoding="utf-8").splitlines() if line]
        if len(rows_after) != 24:
            raise AssertionError("retomada duplicou ou perdeu posições")

    print("test_extract_parallel=PASS: PGN/header scanning, 2 UCI workers, no phase quotas, score bounds, resumable shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
