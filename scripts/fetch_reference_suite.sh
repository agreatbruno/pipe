#!/usr/bin/env bash
# Obtém a suíte pública de finais do repositório oficial Stockfish Books.
# O dataset é CC0-1.0; o hash é o Git blob SHA-1 publicado pelo GitHub.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/tests/conversion/reference"
ARCHIVE="$DEST/endgames.epd.zip"
EXPECTED_GIT_BLOB="e5a3eecdab0ffcfdb1586595cf8dafe1d722c448"
URL="https://raw.githubusercontent.com/official-stockfish/books/master/endgames.epd.zip"

mkdir -p "$DEST"
if [[ -e "$ARCHIVE" ]]; then
  echo "Arquivo já existe: $ARCHIVE" >&2
  exit 2
fi
command -v curl >/dev/null || { echo "curl é obrigatório" >&2; exit 1; }
command -v unzip >/dev/null || { echo "unzip é obrigatório" >&2; exit 1; }
command -v git >/dev/null || { echo "git é obrigatório para verificar o Git blob SHA" >&2; exit 1; }
TMP="$ARCHIVE.part"
trap 'rm -f "$TMP"' EXIT
curl --fail --location --retry 3 "$URL" -o "$TMP"
ACTUAL="$(git hash-object "$TMP")"
if [[ "$ACTUAL" != "$EXPECTED_GIT_BLOB" ]]; then
  echo "Hash Git blob inválido: $ACTUAL (esperado $EXPECTED_GIT_BLOB)" >&2
  exit 1
fi
mv "$TMP" "$ARCHIVE"
unzip -o "$ARCHIVE" -d "$DEST"
echo "Origem: $URL"
echo "Git blob SHA-1: $ACTUAL"
echo "Licença: CC0-1.0 (official-stockfish/books/LICENSE)"
echo "Extração concluída em $DEST"
