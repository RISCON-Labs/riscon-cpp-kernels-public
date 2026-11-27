# Core 21: SIMD columnar scan and bit-packing

## What was studied (public material only)

- Lemire & Boytsov, "Decoding billions of integers per second through vectorization"
  (Software: Practice and Experience, 2015): the 128-integer vertical layout (SIMD-BP128).
- Lemire, Boytsov, Kurz, "SIMD compression and the intersection of sorted integers" (2016).
- Willhalm et al., "SIMD-Scan: ultra fast in-memory table scan using on-chip vector
  processing units" (VLDB 2009): scanning packed columns without full decompression.
- Abadi, Madden, Ferreira, "Integrating compression and execution in column-oriented
  database systems" (SIGMOD 2006).
- ClickHouse and DuckDB public documentation on codecs (Delta, DoubleDelta, Gorilla, T64, FOR,
  bit-packing) and min/max zone maps. The authors did not consult third-party source
  repositories; algorithms were written from published papers, public documentation, and
  published algorithmic descriptions in the cited references (an author attestation).

## Design

- Block = 128 values. Lane `i % 4`, slot `i / 4`. A block of width B is B vectors.
- Pack/unpack bodies are fully unrolled per width with `static_for`, so every shift is a
  compile-time constant. A 33-entry function table dispatches on the runtime width.
- Frame of reference per block: store `v - min`, width `bits(max - min)`.
- Zone maps: for bitmap filtering (`filter_range`), a block outside `[lo, hi]` is skipped,
  a block wholly inside `[lo, hi]` is accepted whole without decoding, and only straddling
  blocks are decoded. For aggregation (`sum_where_range`), out-of-range blocks are skipped,
  every non-skipped full 128-row block is decoded in a fused register pass, and any partial
  tail block (`< 128` rows) is unpacked to a stack buffer and summed scalarly.
- Fused kernels: decode, compare with the unsigned trick `(v - lo) <= (hi - lo)` (guarded
  up front for `lo > hi`), and either fold to a bitmap (8 slots per horizontal add) or
  accumulate count and sum.
- An empty `asm` register barrier prevents Clang from hoisting all 32 unpacks of a block
  ahead of their consumers and spilling them to the stack (observed in disassembly; no
  barrier-off timing log is archived in `docs/`).

## Current-Revision Measurements on Apple M2 Max (67,108,864 rows, best of 7, `docs/bench21_current_m2max.txt`)

Measured on `2026-11-27` with the portable Release build (`-DCMAKE_BUILD_TYPE=Release -DQC_WERROR=ON -DQC_NATIVE=OFF`, Apple clang 21.0.0, `libc++`), with source and `CMakeLists.txt` SHA-256 provenance configured to be checked 1-to-1 in `.github/workflows/ci.yml`. Plain u32 column = 268 MB; current 64-bit `size_t` block offsets use 17 B/block of metadata. Units: billions of rows per second (`Grows/s`). Query bounds are chosen from a 1M-row prefix sample; full-column measured hit selectivities are shown explicitly below.

| Data | Packed size (17 B/block) | Query (measured selectivity) | Plain scalar | Plain SIMD | Packed + zone map |
|------|--------------------------|------------------------------|--------------|------------|-------------------|
| Price random walk (ticks) | 55.3 MB (4.85x) | filter, 0.258% (173,384 hits) | 2.47 | 12.67 | 219.31 |
| Price random walk | | count+sum, 0.258% (173,384 hits) | 1.41 | 4.99 (autovec) | 233.29 |
| Price random walk | | filter, 8.315% (5,579,983 hits) | 1.88 | 12.25 | 197.57 |
| Price random walk | | count+sum, 8.315% (5,579,983 hits) | 1.42 | 5.02 (autovec) | 53.00 |
| Price random walk | | count+sum, 8.315%, 12 threads | — | 12.15 (autovec) | 75.98 |
| Uniform 12-bit | 109.6 MB (2.45x) | filter, 50.009% (33.56M hits) | 0.29 | 12.56 | 7.80 |
| Uniform 12-bit | | count+sum, 50.009%, 12 threads | — | 25.51 (autovec) | 38.03 |
| Uniform 32-bit | 277.3 MB (0.97x) | filter, 1.011% (678,449 hits) | 2.11 | 12.45 | 10.64 |
| Uniform 32-bit | | filter, 49.919% (33.50M hits) | 0.30 | 12.20 | 10.74 |
| Uniform 32-bit | | count+sum, 49.919%, 12 threads | — | 24.90 (autovec) | 25.53 |

How to read this:

1. **Explicit SIMD over scalar loops: approximately 5.1x to 42.9x on u32 filters, and 3.1x on plain f64**
   (`27.15/5.30 ≈ 5.1x` on narrow ticks up to `229.32/5.34 ≈ 42.9x` on wide uniform 12-bit and
   `226.14/5.50 ≈ 41.1x` on wide uniform 32-bit; `5.27` vs `1.72 Grows/s`, `38.96/12.73 ≈ 3.1x`
   on plain f64 in `docs/bench21_current_m2max.txt`). The speed ratios are measured;
   attributing the large u32 ratios at 50% selectivity to scalar branch mispredictions is an
   architectural interpretation of those ratios, not a measurement (the log records elapsed time
   and throughput only, no branch-miss counters).
2. **Zone maps win on selective queries when the predicate column is locally clustered or sorted.**
   In `docs/bench21_current_m2max.txt`, the locally bounded price random walk achieves 219.31 vs
   12.67 Grows/s on the 0.258%-selectivity filter, 233.29 vs 4.99 Grows/s on the 0.258%-selectivity
   count+sum, 53.00 vs 5.02 Grows/s on the 8.315%-selectivity single-thread count+sum, and 75.98 vs
   12.15 Grows/s on 12-thread count+sum because most 128-row blocks fall wholly outside or inside
   the narrow price band (by contrast, a full-range aggregate still decodes non-skipped full
   blocks, and shuffled uniform data gets zero zone-map pruning).
3. **On one core, decoding costs more than it saves for random 12-bit data, while multi-core packed scans overtake plain scans.**
   On uniform 12-bit wide-band queries, single-core packed filter runs at 7.80 vs 12.56 Grows/s for
   plain SIMD, whereas 12-thread count+sum overtakes plain autovec (`38.03` vs `25.51 Grows/s`,
   measured, with the 2.45x smaller packed representation). Our interpretation is that memory-bus
   bandwidth saturates across all cores; this is likewise an architectural reading of the timing
   ratios, not hardware-counter data (no bandwidth or cache-miss counters were recorded). On x86
   servers with less bandwidth per core the crossover may come earlier; this needs measuring on
   that hardware.
4. **Incompressible worst case (uniform 32-bit random) incurs metadata overhead.**
   With 64-bit block offsets (17 B/block), 67,108,864 rows occupy `277.3 MB` (`0.97x` vs 268 MB
   plain); single-core packed filter ran ~15% slower than plain SIMD at 1.011% selectivity
   (`10.64` vs `12.45 Grows/s`) and ~12% slower at 49.919% selectivity (`10.74` vs
   `12.20 Grows/s`), while 12-thread count+sum measured `25.53` vs `24.90 Grows/s`.

## Historical v0 Reference (`docs/bench21_m2max.txt`)

The raw stdout in `docs/bench21_m2max.txt` is preserved unmodified from the initial v0 baseline
run (not in this repository's history) before 64-bit `size_t` block offsets (17 B/block vs
13 B/block in v0), checked `uint64_t` accumulation, full-word bitmap verification, and explicit
hit percentages; v0 reported `5.04x` / `2.50x` / `0.98x` compression ratios, `210.65 Grows/s` on
narrow-tick filter, `48.25 Grows/s` on wide-tick count+sum, and `36.25 Grows/s` on 12-thread
uniform-12-bit count+sum. Two v0 figures were higher than the current revision: the
12-thread tick count+sum was `163.03 Grows/s` in v0 (`docs/bench21_m2max.txt:24`) and is
`75.98 Grows/s` now (`docs/bench21_current_m2max.txt:33`), and the plain 12-thread baseline was
`28.11 Grows/s` and is `12.15 Grows/s` now.

## Next steps for core 21

- x86 run (AVX2 / AVX-512) of the same benchmark; AVX-512 `vpcompress` for selection
  vectors.
- Delta / delta-of-delta for timestamps, XOR (Gorilla-style) for float prices.
- Compare packed codes directly without full decode (SIMD-Scan) for wide selections.
- Late materialisation: bitmap -> gather from a second column (e.g. sum(qty) where price
  in band).
