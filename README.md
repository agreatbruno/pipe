<p align="center">
  <img src="assets/pipe1.svg" alt="Pipe 1 logo" width="420">
</p>

# Pipe 1

[![CI](https://github.com/agreatbruno/pipe/actions/workflows/ci.yml/badge.svg)](https://github.com/agreatbruno/pipe/actions/workflows/ci.yml)
[![Release: pipe-1](https://img.shields.io/badge/release-pipe--1-blue)](https://github.com/agreatbruno/pipe/releases/tag/pipe-1)
![Rust](https://img.shields.io/badge/Rust-stable-orange?logo=rust)
![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or-later-blue)

Pipe 1 is a UCI chess engine written in Rust, with alpha-beta search, its own
classical evaluation, and an optional PNUE v2/v3 neural network runtime.
**Pipe 1 is the first official release and the single public identity of this
project.** The project name, Cargo package `pipe-1`, executable, UCI
identification, and documentation all use Pipe 1. The current stable release
is tagged `pipe-1`.

The recommended distribution is [`pipe-1.zip`](https://github.com/agreatbruno/pipe/releases/download/pipe-1/pipe-1.zip),
a clean source export attached to the [`pipe-1` release](https://github.com/agreatbruno/pipe/releases/tag/pipe-1).
GitHub also provides automatically generated "Source code" zip and tar.gz
links on the release page; those are separate from the recommended
`pipe-1.zip` asset.

No Elo rating, playing strength, or superiority is claimed. Any search or
evaluation change should be validated with regression tests, tactical suites,
and paired games.

## Features

- Alpha-beta search with iterative deepening, PVS, aspiration windows, a
  transposition table (TT), move-ordering heuristics, and selective pruning.
- Modular classical evaluation and optional PNUE v2/v3 support; `UseNN=false`
  remains the default.
- UCI `Ponder` support: search during the opponent's turn; `ponderhit` keeps
  the same search and accumulated data and then starts accounting for the
  engine's own turn clock.
- Transposition table reads protected against inconsistent snapshots under
  concurrency.
- Sliding attack tables using pre-generated magic multipliers, with no random
  magic search at startup.
- Parallel NNUE pipeline using the Pipe 1 executable itself as the UCI teacher,
  with per-worker checkpoints, resume support, dataset preparation without
  rigid phase quotas, and PyTorch training.

## Requirements and build

Requirements: Rust stable and Cargo. Python is needed only for the validation
scripts and the training pipeline, not for the engine runtime.

```bash
cargo fmt --all -- --check
CARGO_BUILD_JOBS=2 cargo test --release --locked -- --test-threads=2
CARGO_BUILD_JOBS=2 cargo build --release --locked
```

The release executable is `target/release/pipe-1`.

`CARGO_BUILD_JOBS=2` keeps compilation conservative on the development
machine; you may adjust it to match your hardware. To build a variant
optimized for the local CPU without replacing the portable binary:

```bash
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" \
  CARGO_BUILD_JOBS=2 cargo build --release --locked
```

Do not distribute the `target-cpu=native` binary to CPUs with different
capabilities.

## Tests and validation

The integrated local validation script runs Python checks, Rust formatting,
unit tests, the release build, startup benchmark, perft, UCI smoke tests,
searchmoves regression, benchmarks, and Fastchess compliance when Fastchess is
installed:

```bash
bash scripts/run_local_validation.sh
```

On 2026-12-23, the following were verified locally on the project machine:

- 99 Rust tests passed with `cargo test --release --locked`;
- the release build with `cargo build --release --locked` completed;
- Fastchess compliance passed all 40 steps;
- perft passed on the reference positions;
- the Python trainer/pipeline tests passed;
- UCI smoke and the `searchmoves` regression tests passed.

These are results of tests executed locally on that date, not an Elo
estimate or a guarantee of playing strength. The GitHub Actions workflow runs
formatting, the locked release tests and build, Python syntax checks, and the
trainer/script tests on pushes to `main` and pull requests.

## UCI usage and options

The engine announces `id name Pipe 1` and `id author Pipe 1`. It speaks the UCI
protocol and supports the usual position/search commands, `searchmoves`,
node/time limits, `stop`, and `Ponder`/`ponderhit`.

Current options exposed by `uci`:

| Option | Type | Default | Range / notes |
|---|---|---|---|
| `Hash` | spin | `64` | 1 to 4096 MiB |
| `Threads` | spin | `1` | 1 to 64 |
| `MoveOverhead` | spin | `50` | 0 to 2000 ms |
| `UseNN` | check | `false` | Enables the PNUE runtime |
| `NNPath` | string | `pipe.nnue` | Path to the network file |
| `Ponder` | check | `false` | Enables `go ponder` handling |

A GUI must enable `Ponder`, send the hypothetical position with the predicted
opponent reply, and use `go ponder`. When the prediction is confirmed it sends
`ponderhit`; Pipe 1 continues the same search, preserving the TT and
heuristics, and begins accounting for the current turn's time budget. If the
prediction fails, the GUI sends `stop`, updates to the actual position, and
starts a new search. See [`docs/UCI_PROTOCOL.md`](docs/UCI_PROTOCOL.md).

The engine compiles and runs without PyTorch. The classical evaluation is
available without any network file. To use an exported network, point
`NNPath` at it and enable `UseNN`:

```text
setoption name NNPath value pipe1.nnue
setoption name UseNN value true
```

The default `NNPath` remains `pipe.nnue`, while the training quickstart below
exports `pipe1.nnue`. The exported file name/path must match `NNPath` when
enabling `UseNN=true`. No trained NNUE weights are included in this
repository or release.

## NNUE training

The training pipeline is separate from the engine runtime. It uses the Pipe 1
executable as a UCI teacher and runs:

```text
PGN -> Pipe 1 UCI teacher evaluations (JSONL) -> prepared dataset
    -> PyTorch training -> PNUE export -> Rust/Python parity check
```

### Training dependencies

Use a virtual environment and install the lightweight requirements first.
PyTorch is installed separately so you can choose a CPU or CUDA build for your
machine; do not install CUDA unnecessarily:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r trainer/requirements.txt
# Install PyTorch separately for your CPU/CUDA environment, for example CPU:
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For a CUDA build, follow the official PyTorch installation selector for your
driver/CUDA version. The trainer selects CUDA only when
`torch.cuda.is_available()` is true. The engine runtime does not depend on
PyTorch. Measure GPU value on the real model: quantization/export uses FP64
operations, and not every GPU accelerates that path.

### Quickstart

The example below uses `--workers 2` for extraction and `--threads 2` for
training as a conservative configuration for modest machines. Adjust these
values to your available CPU, memory, and storage; do not assume that using
all logical cores is safe or optimal.

```bash
ENGINE="$PWD/target/release/pipe-1"
PGN="/path/to/games.pgn"

python3 trainer/extract_parallel.py "$PGN" \
  --engine "$ENGINE" --output data/teacher.jsonl \
  --nodes 3000 --hash 16 --workers 2 \
  --min-elo 0 --min-plies 16 --max-plies 240 \
  --ply-stride 1 --max-positions 1000000 \
  --checkpoint-games 100

python3 trainer/prepare_dataset.py data/teacher.jsonl \
  --output-file data/pipe_dataset.npz \
  --valid-fraction 0.05 --seed 20261223 \
  --lambda-score 0.60 --result-scale 400

python3 trainer/train.py \
  --dataset data/pipe_dataset.npz \
  --output pipe1.nnue \
  --checkpoint checkpoints/pipe1_training.pt \
  --epochs 10 --batch-size 512 --threads 2 --device auto \
  --learning-rate 0.001 --checkpoint-every 100

python3 trainer/check_parity.py \
  "$ENGINE" pipe1.nnue data/pipe_dataset.npz \
  --samples 256 --tolerance 0
```

- `extract_parallel.py` distributes PGN games across independent workers; each
  starts its own UCI Pipe 1 process. The initial profile labels positions with
  3,000 nodes, one thread per UCI process, no minimum Elo filter by default,
  and no rigid phase quotas. `--max-positions 0` processes all eligible
  positions. `--resume` continues from the `data/teacher.jsonl.work/` shards
  with matching parameters.
- `prepare_dataset.py` filters invalid or unsuitable labels, separates
  validation by `game_id` (never by position), and writes a disk-backed or
  single-file NPZ dataset. Phases are audit metadata and do not impose quotas.
- The default target combines 60% of the teacher evaluation with 40% of the
  game result. These are empirical initial values to compare through
  validation loss and games.
- `train.py` reads minibatches, saves resumable checkpoints, and exports PNUE
  v3. The exported network is not activated automatically by the engine.
- `check_parity.py` compares Python integer quantization with the Rust runtime.
  Use `--tolerance 0` when the network and dataset are compatible. Parity
  proves the exporter and runtime implement the same arithmetic; it does not
  prove chess strength. Enable an NNUE by default only after paired games
  against the classical evaluation and statistical analysis.

For details see [`docs/DATA_GENERATION.md`](docs/DATA_GENERATION.md),
[`docs/DATASET_FORMAT.md`](docs/DATASET_FORMAT.md),
[`docs/NNUE_FORMAT.md`](docs/NNUE_FORMAT.md),
[`docs/NNUE_POSITION_SELECTION.md`](docs/NNUE_POSITION_SELECTION.md),
[`trainer/README.md`](trainer/README.md), and
[`trainer/QUICKSTART.md`](trainer/QUICKSTART.md).

## Distribution notes

PGNs, datasets, training checkpoints, and NNUE weights are not included in
the repository or release. The `.gitignore` excludes local environments,
build output, logs, reports, datasets, checkpoints, generated networks, and
downloaded test suites. External tactical and conversion suites referenced by
scripts are not bundled; the scripts download them from their original
sources, and each source keeps its own license.

Architecture, benchmarking, search diagnostics, and UCI details are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/BENCHMARKING.md`](docs/BENCHMARKING.md),
[`docs/SEARCH_DIAGNOSTICS.md`](docs/SEARCH_DIAGNOSTICS.md), and
[`docs/UCI_PROTOCOL.md`](docs/UCI_PROTOCOL.md). Project status and release
notes are in [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) and
[`docs/RELEASE_NOTES.md`](docs/RELEASE_NOTES.md).

## License

Copyright (C) 2026 Bruno Rodrigues.

Pipe 1 is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. See [`LICENSE`](LICENSE) for the complete license text.

Pipe 1 is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See the GNU General Public License for more details.

GPL-3.0-or-later is a copyleft license. If you modify and convey a covered
derivative work, the license requires the derivative to be distributed under
the same license and requires corresponding source code to be made available
to recipients. The GPL does not require publishing changes that remain
private, does not automatically make an independent program that does not
derive from Pipe 1 subject to the GPL, and does not prohibit commercial use or
selling copies. This summary is not legal advice; the full license text in
[`LICENSE`](LICENSE) governs.

## Contributing and security

Contributions are welcome through issues and pull requests; see
[`CONTRIBUTING.md`](CONTRIBUTING.md). Please report vulnerabilities privately
as described in [`SECURITY.md`](SECURITY.md), preferably through GitHub
Security Advisories.
