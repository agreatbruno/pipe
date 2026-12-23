# Architecture — Pipe 1

## Overview

Pipe 1 is a UCI engine in Rust composed of bitboard-based move generation,
alpha-beta search, a transposition table, its own classical evaluation, and
optional PNUE NNUE. The classical mode remains available without a network
file; NNUE is enabled explicitly through `UseNN` and `NNPath`.

## Classical evaluation

The evaluation accumulates material and piece-square tables into separate
middlegame and endgame components, uses a tapered phase, and combines pawn
subsystems, contextual material, activity/mobility, threats, and king safety.
`AttackMap` is a signal of geometric control and does not prove capture
legality: pinned pieces can appear as attackers. Tactical resolution remains
the responsibility of search and SEE.

The relative value of bishops and knights depends on the position: center
structure, mobility, squares occupied by friendly pawns, bishop pair, and
supported advanced outposts. The terms are tunable and should be evaluated
with positions and games, not by aesthetic preference.

## Search

The search uses iterative deepening, PVS, aspiration windows, TT, quiescence
search, SEE, selective pruning, LMR, and history/correction history
heuristics. Move ordering incorporates information from the previous move and
the move two plies earlier (*follow-up history*). Selective heuristics should
be treated as experimental parameters: tactical regressions and paired games
are required to approve changes.

## Parallelism and transposition table

`Threads` runs search workers with a shared TT (Lazy SMP). Scalability must be
measured per configuration; duplicated work and contention prevent assuming a
linear gain. The TT uses a per-slot sequence so readers validate consistent
snapshots even when writers contend for an entry.

## Sliding attacks

Magic multipliers are constants generated offline by
`scripts/generate_magics.cpp`. `AttackTables::new()` populates the lookup
tables deterministically and locally; it does not perform an unbounded random
magic search during startup.

## NNUE

The runtime accepts PNUE v2 and v3. V3 uses 768 features, a 256-unit hidden
layer, SCReLU, integer accumulators, and incremental updates by piece
differences. The implementation has SIMD dispatch when supported and a scalar
fallback. Python/Rust parity verifies format/quantization; it does not prove
that the network is stronger than the classical evaluation.

## UCI protocol

In addition to the usual position and search commands, Pipe 1 supports
`searchmoves`, node/time limits, `stop`, and `Ponder`. During `go ponder`, the
search uses the hypothetical position supplied by the GUI. On `ponderhit`, the
same search continues and starts accounting for the current turn clock,
preserving TT and heuristics.

## Data generation

The `trainer/extract_parallel.py` extractor distributes PGN games among
independent workers, using the Pipe 1 executable itself as the UCI teacher.
Data is prepared with validation separated by game and trained in minibatches
with checkpoints. See `docs/DATA_GENERATION.md` and
`docs/DATASET_FORMAT.md`.

## Validation

- `cargo fmt --all -- --check`
- `cargo test --release --locked`
- `cargo build --release --locked`
- perft and UCI smoke
- tactical/positional suites
- profiling in release
- paired games and SPRT for strength claims
