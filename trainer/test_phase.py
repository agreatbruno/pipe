#!/usr/bin/env python3
"""Testes da classificação material e da alocação determinística por fase."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase import allocate_phase_quotas, phase_from_fen, phase_units_from_fen  # noqa: E402

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MIDDLE = "r3k2r/ppp2ppp/8/3p4/3P4/8/PPP2PPP/R3K2R w KQkq - 0 1"
END = "8/8/8/8/8/2k5/2P5/2K5 w - - 0 1"


def main() -> int:
    if phase_units_from_fen(START) != 24 or phase_from_fen(START) != "opening":
        raise AssertionError("posição inicial não foi classificada como abertura")
    if phase_units_from_fen(MIDDLE) != 8 or phase_from_fen(MIDDLE) != "middlegame":
        raise AssertionError("posição material intermediária não foi classificada como meio-jogo")
    if phase_from_fen(END) != "endgame":
        raise AssertionError("posição simplificada não foi classificada como final")
    expected = {"opening": 10_000, "middlegame": 30_000, "endgame": 10_000}
    if allocate_phase_quotas(50_000, {"opening": .2, "middlegame": .6, "endgame": .2}) != expected:
        raise AssertionError("cotas de 50 mil posições incorretas")
    if sum(allocate_phase_quotas(17, {"opening": .2, "middlegame": .6, "endgame": .2}).values()) != 17:
        raise AssertionError("restos maiores não preservaram a soma exata")
    print("test_phase=PASS: fase por material, limiares e cotas 20/60/20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
