# Pipe 1 — technical report

This document defines the official identity of the project: **Pipe 1 is the
first official release**, and the only public name of the engine is Pipe 1.
The project, Cargo package, executable, UCI identification, and documentation
use this identity. The distribution contains no history files or documentation
for previous names/versions.

## Identity

- Project/folder: `Pipe-1/`
- Public name: `Pipe 1`
- Technical identifier: `pipe-1`
- Cargo package: `pipe-1`
- Release tag: `1`
- Automatic source archives: `pipe-1.zip` and `pipe-1.tar.gz`
- Executable: `target/release/pipe-1`
- UCI identification: `id name Pipe 1`
- UCI author identification: `Pipe 1`

## Components

- UCI engine in Rust, alpha-beta search, and modular classical evaluation.
- Optional PNUE v2/v3 NNUE, with incremental v3 accumulators, SIMD dispatch,
  and scalar fallback.
- `Ponder`/`ponderhit` preserves the same search and transposition data when
  the predicted move is confirmed.
- Magic bitboards use pre-generated multipliers and deterministic tables.
- The TT validates consistent snapshots under concurrency.
- Parallel PGN-based data generation; the Pipe 1 executable itself provides
  the teacher evaluations via UCI.

## Data pipeline

The main flow uses `trainer/extract_parallel.py`,
`trainer/prepare_dataset.py`, and `trainer/train.py`. The extractor's initial
profile is 3,000 nodes per position, four workers, and one thread per process.
It does not require a minimum rating or fixed per-phase quotas, and supports
per-worker resume. The dataset separates training/validation by game.

## Validation

The project includes Rust unit tests, Python pipeline tests, UCI smoke tests,
perft, search diagnostics, startup benchmarks, and scripts for Fastchess.
Approval of strength requires paired games and statistical analysis; NPS,
depth, or numerical parity alone do not prove an Elo increase.

**Status of this distribution:** code and scripts are included; verifications
must be run on the build machine with Rust stable, Python, training
dependencies, and, for strength tests, Fastchess/Cutechess. No SPRT result is
claimed by this report.
