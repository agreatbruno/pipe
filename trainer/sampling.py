"""Deterministic, seed-controlled sampling helpers independent of chess parsing."""
from __future__ import annotations

import hashlib

SAMPLER_VERSION = "seeded-random-game-offset-v3"


def game_seed(seed: int, source_hash: str, game_index: int) -> int:
    material = f"{SAMPLER_VERSION}:{seed}:{source_hash}:{game_index}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")


def stratum_bounds(sample_index: int, total_candidates: int,
                   target_count: int) -> tuple[int, int]:
    if total_candidates < 1 or target_count < 1 or target_count > total_candidates:
        raise ValueError("total_candidates/target_count fora do intervalo")
    if not 0 <= sample_index < target_count:
        raise ValueError("sample_index fora do intervalo")
    start = (sample_index * total_candidates) // target_count
    end_exclusive = ((sample_index + 1) * total_candidates) // target_count
    return start, max(start, end_exclusive - 1)


def selected_ordinal(sample_index: int, total_candidates: int,
                     target_count: int, seed: int) -> tuple[int, int]:
    """Pick a seeded ordinal inside this sample's disjoint global stratum."""
    start, end = stratum_bounds(sample_index, total_candidates, target_count)
    material = (f"{SAMPLER_VERSION}:{seed}:{sample_index}:"
                f"{total_candidates}:{target_count}").encode("ascii")
    offset = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")
    return start + offset % (end - start + 1), end
