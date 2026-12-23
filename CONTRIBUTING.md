# Contributing to Pipe 1

Thank you for considering a contribution to Pipe 1.

## Development workflow

1. Open an issue or describe the purpose of the change before starting a large
   modification.
2. Work on a feature branch and open a pull request against `main`. The `main`
   branch is protected and requires CI checks to pass.
3. Keep changes focused and preserve the project's GPL-3.0-or-later licensing.
   Do not add third-party code unless its license is compatible and its
   provenance is documented.
4. Do not commit local virtual environments, build output, logs, reports,
   credentials, datasets, PGNs, checkpoints, generated NNUE weights, or
   downloaded external test suites. The `.gitignore` covers these local
   artifacts.

## Before opening a pull request

Run the formatting, Rust tests, and release build from the repository root:

```bash
cargo fmt --all -- --check
CARGO_BUILD_JOBS=2 cargo test --release --locked -- --test-threads=2
CARGO_BUILD_JOBS=2 cargo build --release --locked
```

For changes to the training pipeline or scripts, also run the relevant Python
tests and syntax checks with a local environment containing
`trainer/requirements.txt` and PyTorch (CPU or CUDA as appropriate). The GitHub
Actions CI workflow lists the exact test commands and runs them on every pull
request.

Behavioural changes to search or evaluation should include regression tests
and, where relevant, tactical or paired-game evidence. Avoid strength claims
based only on NPS, depth, or numerical parity.

## Licensing of contributions

By submitting a contribution, you agree that it may be distributed under the
GNU General Public License, version 3.0 or any later version
(`GPL-3.0-or-later`), consistent with [`LICENSE`](LICENSE). Keep existing
copyright and author notices intact.
