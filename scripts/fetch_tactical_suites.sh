#!/usr/bin/env bash
# Baixa as fontes originais das suítes tática, estratégica e de mate.
# Os datasets completos não são redistribuídos dentro do ZIP do Pipe 1.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/tests/tactical/downloaded"
mkdir -p "$DEST"
command -v curl >/dev/null || { echo "curl é obrigatório" >&2; exit 1; }
command -v git >/dev/null || { echo "git é obrigatório para verificar Git blob SHA" >&2; exit 1; }

fetch_git_blob() {
  local url="$1" path="$2" expected="$3"
  local tmp="$path.part"
  curl --fail --location --retry 3 "$url" -o "$tmp"
  local actual
  actual="$(git hash-object "$tmp")"
  if [[ "$actual" != "$expected" ]]; then
    rm -f "$tmp"
    echo "Git blob SHA inválido para $(basename "$path"): $actual (esperado $expected)" >&2
    exit 1
  fi
  mv "$tmp" "$path"
  echo "OK $(basename "$path") Git blob $actual"
}

# Arasan2026: 200 posições, atualizado em 21-Jul-2026. O site não publica
# um Git blob; validamos a quantidade e a presença da posição diagnóstica.
ARASAN="$DEST/arasan2026.epd"
if [[ ! -f "$ARASAN" ]]; then
  curl --fail --location --retry 3 \
    "https://www.arasanchess.org/arasan2026.epd" -o "$ARASAN"
fi
ARASAN_LINES="$(grep -cve '^[[:space:]]*$' "$ARASAN")"
[[ "$ARASAN_LINES" -eq 200 ]] || {
  echo "Arasan2026: esperado 200 posições; encontrado $ARASAN_LINES" >&2
  exit 1
}
grep -q 'id "arasan2026.4"' "$ARASAN" || {
  echo "Arasan2026 não contém a posição diagnóstica .4" >&2
  exit 1
}
echo "OK arasan2026.epd: $ARASAN_LINES posições; SHA-256 $(sha256sum "$ARASAN" | awk '{print $1}')"

fetch_git_blob \
  "https://raw.githubusercontent.com/fsmosca/STS-Rating/master/epd/STS1-STS15_LAN_v6.epd" \
  "$DEST/STS1-STS15_LAN_v6.epd" \
  "c31bfea8005ccc2cc27b21a61f693851101b384b"

fetch_git_blob \
  "https://raw.githubusercontent.com/vondele/matetrack/master/matetrack.epd" \
  "$DEST/matetrack.epd" \
  "e25f3b1279638ae248a9fa0bbcf76467218386c5"

cat > "$DEST/SOURCES.txt" <<'SOURCES'
Arasan 2026: https://www.arasanchess.org/arasan2026.epd
  200 posições; atualização publicada em 21-Jul-2026.
  O site consultado não declara licença específica do dataset; arquivo buscado diretamente e não incluído na distribuição.

Strategic Test Suite v6: https://github.com/fsmosca/STS-Rating
  epd/STS1-STS15_LAN_v6.epd; 1.188 posições; repositório com licença MIT.
  Git blob SHA-1: c31bfea8005ccc2cc27b21a61f693851101b384b

MateTrack: https://github.com/vondele/matetrack
  matetrack.epd; 6.554 problemas de mate; repositório com licença GPL-3.0.
  Git blob SHA-1: e25f3b1279638ae248a9fa0bbcf76467218386c5

Os datasets são obtidos de suas fontes originais. Consulte as licenças e condições dos respectivos repositórios antes de redistribuir.
SOURCES

echo "Suítes baixadas em: $DEST"
