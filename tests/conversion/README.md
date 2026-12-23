# Conversion suite — preparation

The suite is deliberately separate from perft and the tactical suite. It
should contain positions where the side to move has a demonstrable win or a
convertible advantage, and positions where Pipe 1 lost a game despite having
an advantage.

## Sources and inclusion criteria

1. The initial reference is `endgames.epd.zip`, from the official
   [Stockfish Books](https://github.com/official-stockfish/books) repository,
   at the `master` revision consulted on 2026-12-20. The published file has
   Git blob SHA-1 `e5a3eecdab0ffcfdb1586595cf8dafe1d722c448` and the
   repository license is CC0-1.0. Download and validate it with
   `scripts/fetch_reference_suite.sh`; the bytes are not included in this
   delivery's ZIP.
2. Extract positions from real Pipe-vs-opponent games, with PGN and binary
   version identification.
3. Include basic KQK, KRK, KPK, and KBNK endgames, plus Lucena and Philidor,
   only after validating each position's result with an independent oracle.
   The EPD corpus is starting material; it does not replace oracle labelling.
4. Use Syzygy WDL50/DTZ50 only in positions with up to seven pieces and no
   castling rights; DTZ must be interpreted with the 50-move rule. Do not mix
   plain WDL with WDL50.
5. Do not assign win/draw labels based on Pipe's own evaluation. The oracle
   and coverage limitation must accompany each position.

## Input format for `trace_positions.py`

One position per line, in UTF-8:

```text
lucena-example<TAB>FEN_WITH_SIX_FIELDS
philidor-example<TAB>FEN_WITH_SIX_FIELDS
```

The file is not filled with unverified synthetic FENs. Each position must
include: complete FEN, origin, oracle result, material, WDL50/DTZ50 limit if
applicable, and source license/provenance.

To obtain the original public corpus:

```sh
scripts/fetch_reference_suite.sh
```

The script verifies the Git blob SHA-1 before extracting the file into
`tests/conversion/reference/`. If the repository changes content, the check
fails instead of silently accepting another dataset.

## Reproducible tracing

```sh
python3 scripts/trace_positions.py target/release/pipe-1 tests/conversion/positions.tsv \
  --nodes 250000 --hash 64 --output logs/conversion-pipe-1.jsonl
```

The script fixes `Threads=1`, uses a node limit, restarts the engine between
positions, and keeps the full UCI output of each search. It does not itself
compute a conversion rate or prove that an advantage was converted; that
requires complete games with PGN and independent adjudication.
