# Pipe 1 — NNUE training quickstart

The example below uses `--workers 2` for extraction and `--threads 2` for
training as a conservative configuration. Adjust these values to your hardware
and available memory; do not assume that using all logical cores is safe or
optimal. The exported file name must match `NNPath` when enabling `UseNN=true`
(the default path is `pipe.nnue`; this example exports `pipe1.nnue`).

```bash
ENGINE="$PWD/target/release/pipe-1"
PGN="/path/to/games.pgn"

python3 trainer/extract_parallel.py "$PGN" \
  --engine "$ENGINE" --output data/teacher.jsonl \
  --nodes 3000 --hash 16 --workers 2 \
  --min-elo 0 --min-plies 16 --max-plies 240 \
  --ply-stride 1 --max-positions 1000000 \
  --checkpoint-games 100

python3 trainer/prepare_dataset.py data/teacher.jsonl \
  --output-file data/pipe_dataset.npz \
  --valid-fraction 0.05 --seed 20261223 \
  --lambda-score 0.60 --result-scale 400

python3 trainer/train.py \
  --dataset data/pipe_dataset.npz \
  --output pipe1.nnue \
  --checkpoint checkpoints/pipe1_training.pt \
  --epochs 10 --batch-size 512 --threads 2 --device auto

python3 trainer/check_parity.py "$ENGINE" pipe1.nnue \
  data/pipe_dataset.npz --samples 256 --tolerance 0
```

To resume extraction, repeat the first command with `--resume` and preserve
`data/teacher.jsonl.work/`. To resume training, use `--resume` and preserve the
checkpoint. The same dataset and configuration must be used.

`--max-positions 0` processes all eligible positions. There are no mandatory
phase quotas. Density can be reduced with `--ply-stride 2` or a larger stride;
that choice should be measured in validation and games.
