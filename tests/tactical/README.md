# Pipe 1 — position suite

## Bishop sacrifice diagnostics

`diagnostic-sacrifices.epd` contains two positions annotated with best move
`Bxh7`/`Bxh7+` in public suites:

- Eljanov–Van Wely, Sochi 2008 (`arasan2026.4`): case observed by the user;
  the runner verifies `Bxh7`.
- Polugaevsky–Torre, London 1984 (`arasan2026.42`): second case of an attack
  with `Bxh7+`.

The first position is difficult: a public analysis records 30 minutes, about
35.98 billion nodes, and depth 52 to obtain score +4.60 with `Bxh7 Ndxe5`.
This shows that not finding the combination in a few seconds does not by
itself prove a defect; the artificial `seldepth=127` and Pipe's evaluation
oscillation, however, require correction and investigation.

## Downloading the full suites

At the project root:

```bash
scripts/fetch_tactical_suites.sh
```

Downloads are made from original sources and validated (Git blob SHA for STS
and MateTrack; count and reference position for Arasan). The datasets are not
embedded in this distribution.

## Running

Create and activate a virtual environment and install `python-chess`:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install python-chess
```

Then run:

```bash
python3 scripts/tactical_suite.py target/release/pipe-1 \
  tests/tactical/diagnostic-sacrifices.epd --nodes 2000000 --hash 64
```

For a single position from the Arasan suite:

```bash
python3 scripts/tactical_suite.py target/release/pipe-1 \
  tests/tactical/downloaded/arasan2026.epd --filter arasan2026.4 \
  --nodes 2000000 --hash 64
```

`bm` requires finding one of the annotated best moves. `am` requires avoiding
the forbidden moves. `bm #N` checks whether the engine reports mate in N or
fewer moves. The runner saves the raw log and metadata in JSONL.

## Still-open categories

The final battery will be organized by piece sacrifice, queen sacrifice,
positional/quality sacrifice, forced mate, only move, defensive tactics,
strategy, conversion, and endgames. Positions only enter the curated
collection when FEN, solution, and source have been reviewed. STS offers
strategic themes; MateTrack offers mate problems; Arasan offers tactical
positions from real games.
