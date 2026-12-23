#!/usr/bin/env python3
"""Unit tests for seeded random-game sampling without scanning a complete PGN."""
from __future__ import annotations

import mmap
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_pgn import (
    MAX_BACKTRACK_WINDOW, deterministic_u64, find_game_start, select_game_positions,
)  # noqa: E402


class TrackedMapping:
    """Small mmap-like test double that records searched byte ranges."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.ranges: list[tuple[int, int]] = []

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

    def rfind(self, sub: bytes, start: int = 0, end: int | None = None) -> int:
        right = len(self.data) if end is None else end
        self.ranges.append((start, right))
        return self.data.rfind(sub, start, right)

    def find(self, sub: bytes, start: int = 0, end: int | None = None) -> int:
        right = len(self.data) if end is None else end
        self.ranges.append((start, right))
        return self.data.find(sub, start, right)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pipe-random-offset-") as tmp:
        path = Path(tmp) / "games.pgn"
        payload = (
            b'[Event "one"]\n[White "A"]\n\n1. e4 e5 2. Nf3 *\n\n'
            b'[Event "two"]\n[White "B"]\n\n1. d4 d5 2. c4 *\n\n'
            b'[Event "three"]\n[White "C"]\n\n1. c4 e5 2. Nc3 *\n'
        )
        path.write_bytes(payload)
        with path.open("rb") as stream:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                offsets = [payload.index(b'1. e4'), payload.index(b'1. d4'), payload.index(b'1. c4')]
                starts = [find_game_start(mapped, offset) for offset in offsets]
                expected = [payload.index(b'[Event "one"]'), payload.index(b'[Event "two"]'),
                            payload.index(b'[Event "three"]')]
                if starts != expected:
                    raise AssertionError(f"headers encontrados incorretamente: {starts} != {expected}")

    # A random offset deep in a malformed/oversized record must not cause an
    # rfind from byte zero across hundreds of MiB. Header lookup is bounded.
    sparse = TrackedMapping(b'[Event "first"]\n' + b"x" * (10 * 1024 * 1024))
    far_offset = 9 * 1024 * 1024
    if find_game_start(sparse, far_offset) is not None:
        raise AssertionError("um cabeçalho além da janela deveria ser ignorado")
    if not sparse.ranges or min(start for start, _ in sparse.ranges) == 0:
        raise AssertionError("a busca do cabeçalho voltou a percorrer desde o início")
    if max(end - start for start, end in sparse.ranges) > MAX_BACKTRACK_WINDOW:
        raise AssertionError("uma janela de busca excedeu o limite configurado")

    same_a = deterministic_u64(42, 17, "source")
    same_b = deterministic_u64(42, 17, "source")
    other = deterministic_u64(43, 17, "source")
    if same_a != same_b or same_a == other:
        raise AssertionError("offsets não são determinísticos por seed")

    candidates = [(ply, f"fen-{ply}", "middlegame") for ply in range(16, 120)]
    first = select_game_positions(candidates, seed=7, game_key="game-a",
                                  positions_per_game=8, min_ply_gap=8)
    repeat = select_game_positions(candidates, seed=7, game_key="game-a",
                                   positions_per_game=8, min_ply_gap=8)
    other_seed = select_game_positions(candidates, seed=8, game_key="game-a",
                                       positions_per_game=8, min_ply_gap=8)
    if first != repeat or first == other_seed:
        raise AssertionError("seleção das posições não reproduz a seed")
    if len(first) > 8 or any(b[0] - a[0] < 8 for a, b in zip(first, first[1:])):
        raise AssertionError("limite por partida ou distância mínima foi violado")

    unlimited = select_game_positions(candidates, seed=7, game_key="game-a",
                                      positions_per_game=0, min_ply_gap=8)
    if any(b[0] - a[0] < 8 for a, b in zip(unlimited, unlimited[1:])):
        raise AssertionError("seleção sem limite ignorou o espaçamento mínimo")

    print("test_sampling=PASS: offsets aleatórios, busca local limitada do header, seed e espaçamento entre plies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
