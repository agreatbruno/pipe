#!/usr/bin/env python3
"""Integration smoke for multiple independent UCI labeler processes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import chess  # noqa: F401
except ImportError:
    print("test_parallel_labeler=SKIP: python-chess não instalado")
    raise SystemExit(0)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-parallel-label-") as temp:
        work = Path(temp)
        fake_engine = work / "fake_uci.py"
        fake_engine.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "for raw in sys.stdin:\n"
            " c=raw.strip()\n"
            " if c == 'uci':\n"
            "  print('id name Pipe Fake UCI', flush=True); print('uciok', flush=True)\n"
            " elif c == 'isready': print('readyok', flush=True)\n"
            " elif c.startswith('go nodes '):\n"
            "  print('info depth 1 score cp 25 nodes 1', flush=True)\n"
            "  print('bestmove e2e4', flush=True)\n"
            " elif c == 'quit': break\n",
            encoding="utf-8",
        )
        fake_engine.chmod(0o755)
        candidates = work / "candidates.jsonl"
        with candidates.open("w", encoding="utf-8") as stream:
            for index in range(8):
                stream.write(json.dumps({
                    "game_id": f"game-{index}", "fen": STARTPOS,
                    "result": "1-0", "ply": 24, "phase": "opening",
                }) + "\n")
        output = work / "teacher.jsonl"
        command = [sys.executable, str(HERE / "label_positions_parallel.py"),
                   str(candidates), "--engine", str(fake_engine), "--output", str(output),
                   "--nodes", "3000", "--hash", "16", "--workers", "2",
                   "--threads", "1", "--checkpoint-every", "1"]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"labeler paralelo falhou:\n{result.stdout}\n{result.stderr}")
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
        manifest = json.loads(output.with_suffix(output.suffix + ".manifest.json").read_text(encoding="utf-8"))
        if len(rows) != 8 or manifest.get("positions_labelled") != 8:
            raise AssertionError("quantidade rotulada divergente")
        if any(row.get("score_cp") != 25 or row.get("teacher_id") != "Pipe Fake UCI"
               or row.get("best_move_uci") != "e2e4" for row in rows):
            raise AssertionError("rótulos UCI do worker incorretos")
        if manifest.get("config", {}).get("workers") != 2:
            raise AssertionError("manifesto não registrou dois workers")
        if output.with_name(output.name + ".parallel-work").exists():
            raise AssertionError("arquivos temporários paralelos não foram removidos após sucesso")
    print("test_parallel_labeler=PASS: 2 processos UCI, merge ordenado, manifesto e limpeza temporários")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
