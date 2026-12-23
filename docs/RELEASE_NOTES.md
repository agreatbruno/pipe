# Pipe 1 — release notes

## Summary

Pipe 1 is the first stable release of the Pipe 1 UCI chess engine (Cargo
package `pipe-1`). The engine is implemented in Rust and includes alpha-beta
search, a modular classical evaluation, and an optional PNUE v2/v3 neural
network runtime.

- Public engine identity: `Pipe 1`
- Release tag: `pipe-1`
- Recommended download asset: `pipe-1.zip`
- Release executable after a local build: `target/release/pipe-1`
- Default evaluation: classical (`UseNN=false`)
- Default network path option: `pipe.nnue` (no trained weights included)
- License: GNU GPL-3.0-or-later

## Features

- Alpha-beta search with iterative deepening, PVS, aspiration windows,
  transposition table, move-ordering heuristics, and selective pruning.
- Modular classical evaluation and optional PNUE v2/v3 network loading.
- UCI `Ponder`/`ponderhit`, `searchmoves`, node/time limits, and `stop`.
- Deterministic pre-generated magic bitboard attack tables.
- Parallel NNUE data-generation and training pipeline using Pipe 1 itself as
  the UCI teacher, with resumable extraction, per-game validation splits,
  PyTorch training, PNUE export, and Rust/Python parity checking.

## Build and test

Requirements: Rust stable and Cargo.

```bash
cargo fmt --all -- --check
CARGO_BUILD_JOBS=2 cargo test --release --locked -- --test-threads=2
CARGO_BUILD_JOBS=2 cargo build --release --locked
```

See [`../README.md`](../README.md) for UCI usage, NNUE training instructions,
dependency separation (the engine runtime does not depend on PyTorch), and the
validation scripts.

## Validation performed for this release

Locally verified on 2026-12-23:

- 99 Rust tests passed (`cargo test --release --locked`);
- the release build completed (`cargo build --release --locked`);
- Fastchess compliance passed all 40 steps;
- perft passed on the reference positions;
- the Python trainer/pipeline tests passed;
- UCI smoke and the `searchmoves` regression tests passed.

These results describe software tests executed locally on that date. No Elo
rating, playing strength, or superiority is claimed.

## Known limitations and notes

- No Elo rating or strength guarantee is claimed; search/evaluation changes
  require regression tests, tactical suites, and paired games.
- `UseNN` is `false` by default. Exported networks are not activated
  automatically; the chosen filename/path must match `NNPath` when enabling
  `UseNN=true`.
- The recommended clean source distribution is the `pipe-1.zip` asset attached
  to the `pipe-1` release. It contains no PGNs, datasets, checkpoints, trained
  NNUE weights, compiled binaries, local validation logs/reports, or `.git`
  directory. GitHub's automatically generated source archives are also
  available on the release page.
- External tactical and conversion suites referenced by scripts are not
  bundled; each source remains subject to its own license.

## License

Copyright (C) 2026 Bruno Rodrigues. Licensed under GNU GPL-3.0-or-later. See
[`../LICENSE`](../LICENSE) for the complete license text.
