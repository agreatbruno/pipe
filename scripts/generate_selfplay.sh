#!/usr/bin/env bash
# Gera partidas de autojogo com Pipe contra Pipe, em nós fixos e livro externo.
# Não baixa nem redistribui livros: o usuário informa um EPD/PGN com licença verificada.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ENGINE="${ENGINE:-$ROOT/target/release/pipe-1}"
BOOK="${BOOK:?Defina BOOK para EPD/PGN de aberturas com licença verificada}"
FASTCHESS="${FASTCHESS:-fastchess}"
ROUNDS="${ROUNDS:-1000}"
NODES="${NODES:-20000}"
HASH="${HASH:-16}"
THREADS="${THREADS:-1}"
SEED="${SEED:-20261220}"
OPENINGS_FORMAT="${OPENINGS_FORMAT:-epd}"
OUT="${OUT:-data/selfplay/pipe-classical-selfplay.pgn}"
LOG="${LOG:-${OUT%.pgn}.log}"

[[ -x "$ENGINE" ]] || { echo "Engine não executável: $ENGINE" >&2; exit 2; }
[[ -f "$BOOK" ]] || { echo "Livro não encontrado: $BOOK" >&2; exit 2; }
command -v "$FASTCHESS" >/dev/null || { echo "fastchess não encontrado" >&2; exit 2; }
mkdir -p "$(dirname "$OUT")" "$(dirname "$LOG")"
{
  echo "UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "HOST=$(uname -a)"
  echo "CPU=$(lscpu | grep -m1 'Model name' || true)"
  echo "FASTCHESS=$($FASTCHESS -version 2>&1 | head -1)"
  echo "ROUNDS=$ROUNDS NODES=$NODES HASH=$HASH THREADS=$THREADS SEED=$SEED USE_NN=false"
  echo "BOOK=$BOOK FORMAT=$OPENINGS_FORMAT"
  sha256sum "$BOOK" "$ENGINE"
  printf 'uci\nquit\n' | "$ENGINE" 2>&1 | grep -E '^id name|^id author' || true
} > "$OUT.manifest.txt"

"$FASTCHESS" \
  -engine cmd="$ENGINE" name=Pipe-A nodes="$NODES" option.UseNN=false option.Threads="$THREADS" option.Hash="$HASH" \
  -engine cmd="$ENGINE" name=Pipe-B nodes="$NODES" option.UseNN=false option.Threads="$THREADS" option.Hash="$HASH" \
  -openings file="$BOOK" format="$OPENINGS_FORMAT" order=random \
  -srand "$SEED" \
  -repeat \
  -rounds "$ROUNDS" -concurrency 1 \
  -pgnout file="$OUT" notation=san nodes=true seldepth=true nps=true timeleft=true \
  -log file="$LOG" engine=true

printf 'PGN: %s\nLog: %s\n' "$OUT" "$LOG"
