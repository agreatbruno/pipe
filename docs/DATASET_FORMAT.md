# Pipe 1 — dataset format and training

No PGN, real dataset, or trained weights accompany the distribution. The flow
is: PGN → JSONL labels → train/validation dataset → training → PNUE export →
Rust/Python parity.

## 1. Labeled JSONL

Each record includes the FEN, `game_id`, teacher evaluation from the
side-to-move perspective, game result from the side-to-move perspective, best
move, and origin/search metadata. Mate scores and UCI bounds are not ordinary
CP targets. The preparer filters invalid positions, positions in check, best
moves that are captures/promotions, and mate/bound labels. Moves that give
check may be kept.

The `game_id` field is essential: all positions from a game must remain in the
same training or validation partition.

## 2. Dataset

`trainer/prepare_dataset.py` prepares the format supported by the trainer. The
recommended format for large sets uses disk-mapped `.npy` arrays with
features, side, target, FEN, and phase metadata. A single-file NPZ is also
supported.

The split by game is deterministic by hash of `game_id`, not by position.
Thus adjacent positions from the same game do not appear simultaneously in
training and validation. Phases are audit metadata, not mandatory quotas.

## 3. Composite target

The initial target combines the teacher evaluation and the game result:

```text
target_cp = lambda_score * score_cp
          + (1 - lambda_score) * result * result_scale
```

The initial parameters are `lambda_score=0.60` and `result_scale=400` cp. They
are empirical hypotheses and should be compared using validation loss and
games.

## 4. Training and checkpoints

`trainer/train.py` reads minibatches, saves checkpoints with the state needed
for resuming, and exports PNUE v3. The final file is not activated
automatically by the engine; configure `NNPath` and `UseNN=true` for a
controlled experiment.

## 5. Parity and strength

`trainer/check_parity.py` compares the Python integer quantization calculation
with the Rust runtime. Use zero tolerance when the network and dataset are
compatible. Parity demonstrates the same arithmetic in the exporter and
runtime, not chess strength. Strength requires paired games, balanced colors,
time/resource control, and statistical evaluation.
