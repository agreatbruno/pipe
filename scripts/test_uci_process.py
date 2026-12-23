#!/usr/bin/env python3
"""Regression test for batched stdout and multiple UCI lines per flush."""
from __future__ import annotations
import sys
from uci_process import UciProcess


def main() -> int:
    child = (
        "import sys\n"
        "for raw in sys.stdin:\n"
        " cmd = raw.strip()\n"
        " if cmd == 'uci':\n"
        "  sys.stdout.write('id name Dummy\\nid author Test\\noption name Hash type spin default 64 min 1 max 4096\\nuciok\\n')\n"
        "  sys.stdout.flush()\n"
        " elif cmd == 'isready':\n"
        "  sys.stdout.write('readyok\\n'); sys.stdout.flush()\n"
        " elif cmd == 'quit':\n"
        "  break\n"
    )
    engine = UciProcess([sys.executable, "-u", "-c", child])
    try:
        engine.send("uci")
        lines = engine.until(lambda line: line == "uciok", 3, "uciok")
        assert lines == [
            "id name Dummy",
            "id author Test",
            "option name Hash type spin default 64 min 1 max 4096",
            "uciok",
        ], lines
        engine.send("isready")
        ready = engine.until(lambda line: line == "readyok", 3, "readyok")
        assert ready == ["readyok"], ready
        print("UCI transport regression: PASS")
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
