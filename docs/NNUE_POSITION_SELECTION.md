# Pipe 1 — NNUE position selection

## Principles

The initial priority is to generate many useful examples without imposing an
artificial distribution that discards data. The parallel extractor traverses
PGN games and sends eligible positions to the Pipe 1 UCI teacher.

## Basic rules

- Standard/Chess variant, parseable game, and known result.
- Configurable ply interval.
- `ply_stride=1` attempts every eligible ply by default.
- The minimum Elo is optional and disabled by default.
- There are no mandatory opening, middlegame, and endgame quotas.
- Game phase may be recorded as metadata for auditing.
- Validation is separated by game, not by position.

## Filters after labelling

The preparer checks FEN/feature validity and the teacher's move. By default it
does not use positions in check, best moves that are captures or promotions,
or mate/bound scores as ordinary static targets. The option to exclude moves
that give check should be treated as a separate experiment.

## Diversity and redundancy

Successive positions from the same game are correlated; `ply_stride` allows
controlling the density. Higher density increases volume but does not create
the same amount of independent information. The number of games and the
distribution of sources should be recorded in the manifest.

## Validation

Compare the results of different filters, strides, and node budgets on a
separate set of games. Do not choose a configuration solely by the number of
positions or extraction speed.
