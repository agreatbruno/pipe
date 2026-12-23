#!/usr/bin/env bash
set -euo pipefail
ENGINE="${1:-target/release/pipe-1}"
OUT="${2:-logs}"
NNUE_PATH="${3:-pipe1.nnue}"
mkdir -p "$OUT"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$OUT/bench-$STAMP.log"

run_bench() {
  local expected_mode="$1"
  local commands="$2"
  local output
  output="$(printf '%s\n' "$commands" | "$ENGINE")"
  printf '%s\n' "$output"
  if ! grep -q "bench mode=$expected_mode" <<<"$output"; then
    echo "ERRO: bench não confirmou modo=$expected_mode" >&2
    return 1
  fi
}

{
  echo "UTC=$STAMP"
  echo "ENGINE=$ENGINE"
  echo "NNUE_PATH=$NNUE_PATH"
  echo "HOST=$(uname -a)"
  echo "CPU=$(lscpu | grep -m1 'Model name' || true)"
  echo "RUSTC=$(rustc --version)"
  echo "CARGO=$(cargo --version)"
  sha256sum "$ENGINE"
  echo "===== BENCH HCE (UseNN=false) ====="
  run_bench classical $'uci\nisready\nsetoption name Threads value 1\nsetoption name Hash value 64\nsetoption name UseNN value false\nbench\nquit'

  if [[ -f "$NNUE_PATH" ]]; then
    echo "===== BENCH NNUE (UseNN=true) ====="
    nnue_commands="$(printf 'uci\nisready\nsetoption name Threads value 1\nsetoption name Hash value 64\nsetoption name NNPath value %s\nsetoption name UseNN value true\nbench\nquit' "$NNUE_PATH")"
    run_bench nnue "$nnue_commands"
  else
    echo "AVISO: NNUE não encontrada ($NNUE_PATH); benchmark NNUE adiado."
  fi
} 2>&1 | tee "$LOG"
echo "Log salvo em $LOG"
