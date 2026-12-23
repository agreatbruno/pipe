#!/usr/bin/env bash
# Teste de ruído/viés de cor: a mesma build joga contra si própria.
set -euo pipefail
ENGINE="${ENGINE:-target/release/pipe-1}"
BOOK="${BOOK:?Defina BOOK para um livro balanceado e com licença verificada}"
BOOK_FORMAT="${BOOK_FORMAT:-epd}"
FASTCHESS="${FASTCHESS:-fastchess}"
ROUNDS="${ROUNDS:-1000}"
SEED="${SEED:-20261220}"
TC="${TC:-60+0.6}"
OUT="${OUT:-logs/self-noise-pipe-1}"
mkdir -p "$(dirname "$OUT")"
[[ -x "$ENGINE" ]] || { echo "Engine não executável: $ENGINE" >&2; exit 2; }
[[ -f "$BOOK" ]] || { echo "Livro não encontrado: $BOOK" >&2; exit 2; }
{
  echo "UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "HOST=$(uname -a)"
  echo "CPU=$(lscpu | grep -m1 'Model name' || true)"
  echo "FASTCHESS=$($FASTCHESS -version 2>&1 | head -1)"
  echo "ROUNDS=$ROUNDS TC=$TC SEED=$SEED HASH=64 THREADS=1 BOOK_FORMAT=$BOOK_FORMAT"
  echo "BOOK=$BOOK"
  sha256sum "$BOOK" "$ENGINE"
  printf 'uci\nquit\n' | "$ENGINE" 2>&1 | grep -E '^id name|^id author' || true
} > "$OUT.manifest.txt"
"$FASTCHESS" \
  -engine cmd="$ENGINE" name=Pipe-1-A option.Threads=1 option.Hash=64 \
  -engine cmd="$ENGINE" name=Pipe-1-B option.Threads=1 option.Hash=64 \
  -each tc="$TC" \
  -openings file="$BOOK" format="$BOOK_FORMAT" order=random \
  -srand "$SEED" -repeat \
  -rounds "$ROUNDS" -concurrency 1 \
  -pgnout file="$OUT.pgn" notation=san nodes=true seldepth=true nps=true timeleft=true \
  -log file="$OUT.log" engine=true
