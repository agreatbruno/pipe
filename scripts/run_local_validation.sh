#!/usr/bin/env bash
# Validação reproduzível Pipe 1. Não faz alegação de Elo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG_DIR="${LOG_DIR:-logs/local-validation-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$LOG_DIR"
BIN="$ROOT/target/release/pipe-1"

bash scripts/measure_environment.sh "$LOG_DIR/environment.txt"
{
  echo "=== SINTAXE DOS SCRIPTS ==="
  for file in scripts/*.sh; do bash -n "$file"; done
  python3 -m py_compile scripts/*.py trainer/*.py
  python3 scripts/test_uci_process.py
  if python3 -c "import numpy, torch" >/dev/null 2>&1; then
    python3 trainer/test_pipeline.py
    python3 trainer/test_resume.py
    python3 trainer/test_e2e_synthetic.py
    python3 trainer/test_position_filters.py
    python3 trainer/test_compare_teacher_labels.py
  else
    echo "PyTorch/NumPy ausentes: testes do treinador não executados."
  fi
  if python3 -c "import chess" >/dev/null 2>&1; then
    python3 trainer/test_extract_pgn.py
    python3 trainer/test_parallel_labeler.py
    python3 trainer/test_extract_parallel.py
  else
    echo "python-chess ausente: testes PGN/labeler serão SKIP."
  fi
} 2>&1 | tee "$LOG_DIR/python-and-script-tests.log"
{
  echo "=== TOOLCHAIN ==="
  rustc --version
  cargo --version
  echo "=== FORMAT ==="
  cargo fmt --all -- --check
  echo "=== TESTES UNITÁRIOS (até 2 threads) ==="
  CARGO_BUILD_JOBS=2 cargo test --release --locked -- --test-threads=2
  echo "=== BUILD RELEASE (até 2 jobs) ==="
  CARGO_BUILD_JOBS=2 cargo build --release --locked
  echo "=== HASH DO BINÁRIO ==="
  sha256sum "$BIN"
} 2>&1 | tee "$LOG_DIR/build-and-unit-tests.log"

python3 scripts/startup_benchmark.py "$BIN" --runs 10 2>&1 | tee "$LOG_DIR/startup-benchmark.log"
python3 scripts/perft_suite.py "$BIN" --max-depth 4 2>&1 | tee "$LOG_DIR/perft.log"
python3 scripts/uci_smoke.py "$BIN" 2>&1 | tee "$LOG_DIR/uci-smoke.log"
python3 scripts/test_searchmoves.py "$BIN" 2>&1 | tee "$LOG_DIR/searchmoves-regression.log"
bash scripts/benchmark.sh "$BIN" "$LOG_DIR" "pipe1.nnue" 2>&1 | tee "$LOG_DIR/bench-wrapper.log"

if command -v fastchess >/dev/null 2>&1; then
  bash scripts/fastchess_compliance.sh "$BIN" 2>&1 | tee "$LOG_DIR/fastchess-compliance.log"
else
  echo "fastchess não encontrado; conformidade UCI não executada." | tee "$LOG_DIR/fastchess-compliance.log"
fi

echo "Validação local finalizada. Logs: $LOG_DIR"
echo "SPRT/força em partidas permanece uma etapa explícita, não executada por este script."
