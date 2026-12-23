# Pipe 1 — NNUE data pipeline

The pipeline's teacher is the Pipe 1 executable itself, accessed through UCI.
Each worker is an independent process, usually with one thread and its own
Hash. The initial profile uses four workers and 3,000 nodes per position;
adjust these values to the available vCPUs and memory. See
[`QUICKSTART.md`](QUICKSTART.md) for a conservative example using two workers
and two training threads.

## Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r trainer/requirements.txt
# Install PyTorch CPU or CUDA separately according to the environment.
```

## Quick flow

See [`QUICKSTART.md`](QUICKSTART.md) for extraction, preparation, training,
and parity.

## Parallel extraction

`extract_parallel.py` distributes games among workers, uses the Pipe 1 UCI
executable, and writes per-worker checkpoints. The default does not require a
minimum rating or phase quotas. `--max-positions 0` requests all eligible
positions. To resume, repeat the same command with `--resume` and keep the
`<output>.work/` folder.

## Preparation

`prepare_dataset.py` filters unsuitable labels, separates validation by
`game_id`, and writes a memory-mapped or NPZ dataset. It does not split
positions randomly, to avoid leaking between positions from the same game.

## Training

`train.py` accepts `--device auto|cpu|cuda`. `auto` chooses CUDA only if
PyTorch reports usable support. Checkpoints allow resuming the model, optimizer,
scheduler, permutation, and random states with the same configuration and
dataset.

## Parity

`check_parity.py` compares the Python integer simulation with the Rust
evaluation. Use `--tolerance 0` for exact parity. Parity does not imply
strength; the NNUE should be compared against the classical evaluation in
paired games before becoming the default.
