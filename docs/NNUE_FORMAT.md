# Pipe 1 — NNUE format and runtime

## Standard PNUE v3 format

All multibyte integers are little-endian. The file contains a fixed header
followed by the payload:

| Offset | Size | Field | Expected value |
|---:|---:|---|---|
| 0 | 8 | magic | `PNUE 03 00 00 00` |
| 8 | 4 | `input_dim` | 768 |
| 12 | 4 | `hidden_dim` | 256 |
| 16 | 4 | `architecture_id` | 1 (piece-square, two perspectives, SCReLU) |
| 20 | 4 | `QA` | 255 |
| 24 | 4 | `QB` | 64 |
| 28 | 4 | `SCALE` | 400 |
| 32 | 4 | `payload_bytes` | 394754 |
| 36 | 4 | `crc32` | CRC-32/ISO-HDLC of the payload |
| 40 | 393216 | `l1_weights` | `[i16; 768 * 256]`, feature-major |
| 393256 | 512 | `l1_biases` | `[i16; 256]` |
| 393768 | 1024 | `l2_weights` | `[i16; 256 * 2]`, us followed by them |
| 394792 | 2 | `l2_bias` | `i16` |

Total v3 file size: **394794 bytes**. The checksum uses CRC-32/ISO-HDLC
(reflected polynomial `0xEDB88320`, init/final XOR `0xFFFFFFFF`). The checksum
detects accidental corruption; it is not a cryptographic signature or proof of
provenance.

The loader verifies magic, dimensions, quantization, declared size, actual
size, and checksum before accepting weights. Header errors, a truncated
network, extra bytes, or an invalid checksum produce an explicit error.
`UseNN` remains off by default; `NNPath` defines the path, and classical mode
does not require a file.

## PNUE v2 compatibility

The loader still accepts the legacy v2 format so existing networks are not
broken:

- magic `PNUE 02 00 00 00`;
- `input_dim` and `hidden_dim` (u32 little-endian);
- the same 394754-byte payload.

The total v2 size is 394770 bytes. V2 has no quantization parameters in the
header and no checksum; it is only accepted with exact size and dimensions.
This version's trainer exports v3.

## Architecture and quantization

- Features: 768 (color × piece type × square), with two perspectives.
- Hidden layer: 256 activation weights stored as `i16`; PNUE v3 accumulators
  are `i32`.
- Activation: SCReLU, `clip(acc, 0, QA)^2`.
- `QA=255`, `QB=64`, `SCALE=400`.
- V3 accumulators use `i32` without intermediate saturation; the limit occurs
  in the SCReLU activation `[0, QA]`. The feature order in the dataset matches
  the runtime order. The legacy v2 network keeps the old saturating `i16` sum.
- The output sums the products of the two perspectives in `i64`, truncates
  toward zero, adds `l2_bias`, applies `SCALE/(QA*QB)` with truncation, and
  clamps the result to `[-20000, 20000]` cp.

## Implementation status

In search, Pipe keeps one accumulator per ply in each worker. When entering a
child node, it copies the parent's accumulator and applies bitboard differences
(removed/added pieces); null-move nodes do not change features. The root
position and standalone UCI `eval` calls still perform full reconstruction.
There are no king buckets in this format. A Rust test compares the incremental
result with full reconstruction on 2,000 synthetic/random legal positions, but
it needs to be run locally. The v3 format and trainer do not prove strength.
The network may only become the default after: training on your own data,
exact Rust/Python parity, NPS evaluation, and SPRT against the classical mode.
