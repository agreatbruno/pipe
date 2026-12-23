#!/usr/bin/env python3
"""Reproducible material-phase classification and stratified quota helpers.

The phase is a heuristic based on remaining non-pawn material, not on the move
number. Standard phase units: queen=4, rook=2, bishop=1, knight=1. Starting
position = 24. Thresholds are intentionally explicit and recorded in manifests.
"""
from __future__ import annotations

from collections.abc import Mapping

PHASES = ("opening", "middlegame", "endgame")
PHASE_CODES = {"opening": 0, "middlegame": 1, "endgame": 2}
PHASE_NAMES_BY_CODE = {value: key for key, value in PHASE_CODES.items()}
PHASE_WEIGHTS = {"q": 4, "r": 2, "b": 1, "n": 1}
OPENING_MIN_UNITS = 18
MIDDLEGAME_MIN_UNITS = 7
PHASE_CLASSIFIER = "material-phase-v1:q4-r2-b1-n1;opening>=18;middlegame>=7;endgame<7"


def phase_units_from_fen(fen: str) -> int:
    fields = fen.split()
    if len(fields) != 6:
        raise ValueError("FEN deve conter seis campos para classificar a fase")
    units = 0
    for char in fields[0]:
        lower = char.lower()
        units += PHASE_WEIGHTS.get(lower, 0)
    return units


def classify_phase_units(units: int) -> str:
    if units >= OPENING_MIN_UNITS:
        return "opening"
    if units >= MIDDLEGAME_MIN_UNITS:
        return "middlegame"
    return "endgame"


def phase_from_fen(fen: str) -> str:
    return classify_phase_units(phase_units_from_fen(fen))


def allocate_phase_quotas(total: int, fractions: Mapping[str, float]) -> dict[str, int]:
    """Largest-remainder allocation; sums exactly to total, tie order is stable."""
    if total < 0:
        raise ValueError("total não pode ser negativo")
    values = [float(fractions[name]) for name in PHASES]
    if any(value < 0 for value in values):
        raise ValueError("frações de fase não podem ser negativas")
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValueError("frações de fase precisam somar 1.0")
    exact = {name: total * float(fractions[name]) for name in PHASES}
    quotas = {name: int(exact[name]) for name in PHASES}
    remainder = total - sum(quotas.values())
    priority = sorted(PHASES, key=lambda name: (-(exact[name] - quotas[name]), PHASES.index(name)))
    for name in priority[:remainder]:
        quotas[name] += 1
    return quotas


def validate_phase(value: object, fen: str | None = None) -> str:
    if isinstance(value, str) and value in PHASE_CODES:
        return value
    if fen is not None:
        return phase_from_fen(fen)
    raise ValueError(f"fase inválida: {value!r}")
