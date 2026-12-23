# Pipe 1 — search diagnostics

This document describes the optional diagnostic instrumentation enabled by the
Cargo feature `trace-search`. With the feature disabled, the instrumentation is
not compiled and the UCI option list is unchanged.

## Build

```bash
CARGO_BUILD_JOBS=2 cargo build --release --locked --features trace-search
```

The executable is `target/release/pipe-1`.

## Diagnostic matrix

```bash
python3 scripts/grok_trace_pipe.py target/release/pipe-1
```

The script runs searches with the Hash, depths, and `searchmoves` restrictions
defined in its default arguments. Each run receives an independent position;
the full output is written to JSONL to preserve the results of each case.

For a reduced check:

```bash
python3 scripts/grok_trace_pipe.py target/release/pipe-1 \
  --hashes 16 --depths 16 --output /tmp/pipe1-trace-smoke.jsonl
```

The `info string trace` lines show score, completed depth, nodes, PV data, and
counters for pruning, LMR, quiescence, and TT. Interpret null-window bounds
according to the search type; do not treat them as exact evaluations.

## Interpretation

The instrumentation adds work and may reduce NPS. Do not compare its numbers
directly with a build without trace. The counters help locate bottlenecks and
form hypotheses; strength must be evaluated with regressions, tactical
suites, and paired games.
