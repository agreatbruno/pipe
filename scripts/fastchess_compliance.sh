#!/usr/bin/env bash
set -euo pipefail
ENGINE="${1:-target/release/pipe-1}"
FASTCHESS="${FASTCHESS:-fastchess}"
"$FASTCHESS" --compliance "$ENGINE"
