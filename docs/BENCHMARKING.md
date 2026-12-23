# Pipe 1 — benchmark methodology

Do not infer strength from NPS or depth alone. Every comparison must keep
hardware, build, Hash, Threads, network, opening, and time/node control
constant.

## Independent measurements

- Initialization: repeat the UCI handshake in fresh processes; separate
  startup time from search time.
- Perft: known positions, reproducible depths, and exact node counts.
- Search: fixed FEN suite, recording nodes, time, NPS, depth, seldepth, score,
  and PV.
- Profile: use `perf`, flamegraph, or an equivalent in release to find the
  costs of move generation/legality, make/unmake, ordering, SEE, evaluation,
  qsearch, TT, and synchronization.
- Strength: paired games with balanced colors, fixed openings, and
  SPRT/statistical confidence.

## Scripts

- `scripts/measure_environment.sh`: system, CPU, and toolchain.
- `scripts/startup_benchmark.py`: startup latency.
- `scripts/perft_suite.py`: perft.
- `scripts/uci_smoke.py`: UCI protocol and commands, including ponder.
- `scripts/benchmark.sh`: HCE and NNUE bench.
- `scripts/tactical_suite.py`: validation of EPD suites.
- `scripts/fastchess_compliance.sh`: compliance when Fastchess is installed.

A change should only be approved after passing regressions and demonstrating
stability/strength under controlled conditions. Record the binary hash, net,
compiler, flags, CPU, system, Hash, Threads, and time configuration.
