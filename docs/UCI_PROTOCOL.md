# Pipe 1 — protocolo UCI

## Unbounded search

- `go` without `wtime`, `btime`, `movetime`, `depth`, `nodes`, or `infinite` is treated as an unbounded analysis search. It continues until `stop`.
- `go infinite` has the same stop-driven behavior. `MAX_PLY - 4` is an internal indexing/safety ceiling, not a normal completion condition; the search remains alive at that ceiling until stopped.
- An explicit `depth` or `nodes` limit remains effective.

## Ponder (opponent-time search)

- A GUI may enable `option name Ponder value true`, send `position` containing the predicted opponent reply, and then issue `go ponder`.
- During pondering, the same iterative-deepening search runs and may populate the shared transposition table and worker heuristics. Clock-based soft/hard limits are frozen until `ponderhit`; explicit `nodes` limits remain active.
- On `ponderhit`, the existing search is retained and its move clock starts at the hit instant. The engine does not restart the search or clear the TT. It emits `bestmove` only after the search reaches its normal limit or receives `stop`.
- If the prediction is wrong, the GUI should send `stop`, then the actual `position` and a new `go`. `stop` also releases a ponder result that completed under an explicit `depth` or `nodes` limit.
