# Pipe 1 — parallel NNUE data generation

## Objective

The Pipe 1 executable itself is the UCI teacher. The extractor traverses PGNs
in parallel, labels positions, and writes resumable shards. The model does not
depend on Stockfish or an external evaluator at runtime.

## How it works

1. Each worker traverses the PGN header sequence and parses in full only the
   games assigned to it.
2. Each worker starts an independent Pipe 1 UCI process, with `Threads=1` and
   its own Hash.
3. For each eligible position on the main line, it requests `go nodes N`.
4. The script reads the UCI evaluation, best move, and metadata; mate scores,
   bounds, captures, and promotions are handled by the pipeline filters.
5. The transposition table is cleared at the start of each game and may reuse
   transpositions between positions of that game.
6. Shards, checkpoints, and a manifest allow resuming execution with the same
   parameters.

## Default profile

- 4 workers (adjustable)
- 1 thread per UCI process
- 3,000 nodes per position
- 16 MiB Hash per process
- No minimum Elo filter
- No rigid phase quotas
- `ply_stride=1`, subject to the ply limits defined by the user
- `--max-positions 0` processes all eligible positions

Example: see [`../trainer/QUICKSTART.md`](../trainer/QUICKSTART.md).

## Selection and quality

The opening/middlegame/endgame phases are audit metadata, not mandatory
features or retention quotas. The train/validation split is made by `game_id`,
preventing positions from the same game from leaking between partitions. The
Elo filter is optional; for PGNs from strong engines it may remain disabled.

3,000 nodes is a throughput profile, not an equivalence to deeper searches.
Compare different node budgets on a paired sample and validate networks in
strength games before choosing the definitive profile.

## Resume

Preserve the `<output>.work/` folder, shards, and each worker's state. Use
`--resume` with the same parameters and the same PGN/binary. The manifest
records hashes and configuration; an incompatible resume must fail instead of
mixing data from different origins.

## Training

The initial target combines the teacher evaluation and the game result. The
trainer supports CPU and automatic CUDA selection when the PyTorch installation
has CUDA available. GPU usefulness must be measured on the real model,
especially because of the FP64 operations used in quantization/export.
