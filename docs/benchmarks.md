# Benchmarks

## How it is measured

```bash
cargo xtask bench P1 0 64 128     # 0: choose the number of steps
```

The command builds OpenLB and openlb-rs on the same machine, runs the programs in alternation, five rounds of three runs each, and keeps the best rate. Every program uses one thread, one block and no statistics.

- **openlb-sisd, openlb-simd:** OpenLB's scalar and SIMD platforms with its own generated kernels, GCC 15, `-O3 -march=native`.
- **openlb-rs-exact:** the default kernels. They round like OpenLB's scalar code, bit by bit.
- **openlb-rs-fast:** `optimiser = "fast"` in the case file. The same formulas, rearranged, with fused multiply-add.

Rates are million cell updates per second of **processor time**. The machine was busy with other work, and wall-clock rates scattered by a factor of two. Processor time leaves interruptions out, for both sides alike; competition for cache and memory remains. The ratio is therefore more reliable than the rates, which an idle machine will exceed.

## P1: closed box, D3Q19 BGK, bounce-back walls

Intel Core i3-8100, macOS, 2026-12-22. Load is the 1, 5 and 15 minute average on 4 cores.

| Edge | Scalar | openlb-sisd | openlb-simd | openlb-rs-exact | openlb-rs-fast | fast / SIMD | Load |
|---|---|---:|---:|---:|---:|---:|---|
| 64 | f64 | 17.4 | 31.0 | 30.7 | 33.3 | 1.07 | 54.33 34.81 29.18 |
| 64 | f32 | 18.3 | 51.5 | 50.7 | 53.5 | 1.04 | 54.33 34.81 29.18 |
| 128 | f64 | 17.4 | 32.6 | 35.9 | 40.5 | 1.24 | 19.63 32.90 30.01 |
| 128 | f32 | 18.7 | 55.5 | 64.2 | 70.5 | 1.27 | 19.63 32.90 30.01 |

The same half an hour later:

| Edge | Scalar | openlb-sisd | openlb-simd | openlb-rs-exact | openlb-rs-fast | fast / SIMD | Load |
|---|---|---:|---:|---:|---:|---:|---|
| 64 | f64 | 17.5 | 31.7 | 32.4 | 35.5 | 1.12 | 19.07 28.92 29.71 |
| 64 | f32 | 18.7 | 53.1 | 52.7 | 54.8 | 1.03 | 19.07 28.92 29.71 |
| 128 | f64 | 17.5 | 32.5 | 36.6 | 42.1 | 1.29 | 10.51 20.74 26.15 |
| 128 | f32 | 18.5 | 55.9 | 65.4 | 70.4 | 1.26 | 10.51 20.74 26.15 |

2026-12-23, `cargo xtask bench P1 64`. The first two rows are from the end of Phase 3, the others from the end of Phase 4, where the kernels moved behind the trait `BulkKernel`:

| Edge | Scalar | openlb-sisd | openlb-simd | openlb-rs-exact | openlb-rs-fast | fast / SIMD | Load |
|---|---|---:|---:|---:|---:|---:|---|
| 64 | f64 | not noted | 31.3 | 31.2 | 34.1 | 1.09 | about 150 (1 minute) |
| 64 | f32 | not noted | 51.6 | 51.1 | 54.0 | 1.05 | about 150 (1 minute) |
| 64 | f64 | 17.5 | 31.0 | 31.5 | 35.3 | 1.14 | 19.63 31.03 39.53 |
| 64 | f32 | 18.3 | 51.5 | 51.3 | 54.6 | 1.06 | 19.63 31.03 39.53 |

2026-12-23, `cargo xtask bench P1 64`, after the exchange between blocks was rewritten for Phase 7:

| Edge | Scalar | openlb-sisd | openlb-simd | openlb-rs-exact | openlb-rs-fast | fast / SIMD | Load |
|---|---|---:|---:|---:|---:|---:|---|
| 64 | f64 | 17.7 | 32.4 | 33.3 | 36.9 | 1.14 | 15.54 18.55 21.49 |
| 64 | f32 | 18.7 | 53.5 | 54.3 | 57.9 | 1.08 | 15.54 18.55 21.49 |

Gate G2 asks for 0.95 or more in the ratio column. The exact kernels reach 0.98 to 1.17 of OpenLB SIMD.

An earlier version of the same day read the end of each row first. It reached a ratio of 1.04 to 1.25 in some runs and only 0.85 to 1.05 in others, when other programs used the memory (finding F25). The tables show the corrected version. A run at 256³ was stopped, because the machine was short of memory and had begun to swap.

## P2: the same box on MPI processes

`cargo xtask bench P2 64`, one block and one thread per process, million cell updates per second of wall time, best of 5 x 5 runs. Machine: a runner of GitHub Actions with an AMD EPYC 9V74, of which it gets 2 cores with 2 threads each. Run [51178001863](https://github.com/rismanmattotorang/openlb-rs/actions/runs/51178001863), commit `73971fb`, 2026-12-22.

| Edge | Scalar | Processes | OpenLB SIMD | openlb-rs | Ratio |
|---|---|---|---|---|---|
| 64 | f64 | 1 | 43.3 | 57.3 | 1.32 |
| 64 | f64 | 2 | 84.6 | 94.6 | 1.12 |
| 64 | f64 | 4 | 98.4 | 86.1 | 0.87 |
| 64 | f32 | 1 | 82.4 | 102.8 | 1.25 |
| 64 | f32 | 2 | 159.0 | 172.3 | 1.08 |
| 64 | f32 | 4 | 194.1 | 151.7 | 0.78 |

All process counts gave the same bits. Four processes share two cores here, so the last rows say nothing about scaling on real cores. They do show that openlb-rs loses more than OpenLB when it exchanges halos: the ratio falls from one process to two as well. At that commit the exchange copied single numbers. It now moves rows of them.

The same command with the new exchange, run [51298410300](https://github.com/rismanmattotorang/openlb-rs/actions/runs/51298410300). The runner was another machine (AMD EPYC 9V45, 4 logical processors), so only the ratios can be compared with the table above:

| Edge | Scalar | Processes | OpenLB SIMD | openlb-rs | Ratio | Load |
|---|---|---|---|---|---|---|
| 64 | f64 | 1 | 71.6 | 79.3 | 1.11 | 2.50 1.74 0.77 |
| 64 | f64 | 2 | 118.9 | 141.1 | 1.19 | 2.50 1.74 0.77 |
| 64 | f64 | 4 | 120.6 | 107.0 | 0.89 | 2.50 1.74 0.77 |
| 64 | f32 | 1 | 120.4 | 180.3 | 1.50 | 2.50 1.74 0.77 |
| 64 | f32 | 2 | 223.6 | 311.6 | 1.39 | 2.50 1.74 0.77 |
| 64 | f32 | 4 | 300.6 | 266.8 | 0.89 | 2.50 1.74 0.77 |

With two processes openlb-rs is now ahead; with four processes on two cores it is still behind. A measurement on a machine with many cores is still missing.

## V1: planes of a large flow

`cargo test --release -p olb-serve -- --ignored --nocapture`: planes of the speed in a cavity with 256³ cells, from `olb-serve` over HTTP to a client on the same machine, 60 planes in a row per axis. The time to paint them in a browser is not part of it. OpenLB has no counterpart.

| Normal of the plane | Planes per second |
|---|---:|
| x | 96 |
| y | 147 |
| z | 155 |

Intel Core i3-8100, macOS, 2026-12-23, load average 39 on 4 cores. The target is 30. The first version reached 1 plane per second, because every request searched the whole picture for its lowest and highest value; now that happens once per picture.

## Arithmetic per cell

`cargo run -p olb-codegen --example operations`. "As written" counts the collision in the source, "exact" after sharing common subexpressions, "fast" after the rearrangement. For comparison, OpenLB's generated kernels need 128 (D2Q9) and 267 (D3Q19) operations for BGK, 210 and 451 for BGK with force, 303 for RLB on D3Q19, and 770 for the forced Smagorinsky model on D3Q27.

| Model | Lattice | as written | exact | fast | fast: add, mul, div, sqrt |
|---|---|---|---|---|---|
| bgk | D2Q9 | 243 | 121 | 86 | 48, 37, 1, 0 |
| const_rho_bgk | D2Q9 | 274 | 152 | 90 | 51, 38, 1, 0 |
| trt | D2Q9 | 338 | 195 | 109 | 66, 39, 4, 0 |
| rlb | D2Q9 | 416 | 150 | 89 | 57, 29, 3, 0 |
| smagorinsky_bgk | D2Q9 | 385 | 165 | 119 | 62, 51, 4, 2 |
| forced_bgk | D2Q9 | 486 | 203 | 115 | 62, 52, 1, 0 |
| forced_trt | D2Q9 | 581 | 277 | 137 | 80, 53, 4, 0 |
| smagorinsky_forced_bgk | D2Q9 | 654 | 263 | 161 | 82, 73, 4, 2 |
| forced_trt_split | D2Q9 | 574 | 297 | 138 | 81, 53, 4, 0 |
| bgk | D3Q15 | 464 | 214 | 147 | 90, 56, 1, 0 |
| const_rho_bgk | D3Q15 | 513 | 263 | 151 | 93, 57, 1, 0 |
| trt | D3Q15 | 619 | 336 | 182 | 120, 58, 4, 0 |
| rlb | D3Q15 | 947 | 299 | 180 | 128, 49, 3, 0 |
| smagorinsky_bgk | D3Q15 | 815 | 304 | 209 | 126, 77, 4, 2 |
| forced_bgk | D3Q15 | 1014 | 377 | 189 | 114, 74, 1, 0 |
| forced_trt | D3Q15 | 1169 | 499 | 223 | 144, 75, 4, 0 |
| smagorinsky_forced_bgk | D3Q15 | 1413 | 498 | 278 | 162, 110, 4, 2 |
| forced_trt_split | D3Q15 | 1092 | 510 | 224 | 145, 75, 4, 0 |
| bgk | D3Q19 | 584 | 260 | 175 | 106, 68, 1, 0 |
| const_rho_bgk | D3Q19 | 645 | 321 | 179 | 109, 69, 1, 0 |
| trt | D3Q19 | 779 | 414 | 218 | 144, 70, 4, 0 |
| rlb | D3Q19 | 1183 | 329 | 187 | 131, 53, 3, 0 |
| smagorinsky_bgk | D3Q19 | 1011 | 340 | 232 | 137, 89, 4, 2 |
| forced_bgk | D3Q19 | 1274 | 441 | 215 | 130, 84, 1, 0 |
| forced_trt | D3Q19 | 1469 | 595 | 257 | 168, 85, 4, 0 |
| smagorinsky_forced_bgk | D3Q19 | 1749 | 552 | 299 | 173, 120, 4, 2 |
| forced_trt_split | D3Q19 | 1368 | 620 | 258 | 169, 85, 4, 0 |
| bgk | D3Q27 | 824 | 381 | 252 | 158, 93, 1, 0 |
| const_rho_bgk | D3Q27 | 909 | 466 | 256 | 161, 94, 1, 0 |
| trt | D3Q27 | 1099 | 599 | 311 | 212, 95, 4, 0 |
| rlb | D3Q27 | 1655 | 502 | 280 | 215, 62, 3, 0 |
| smagorinsky_bgk | D3Q27 | 1403 | 505 | 333 | 213, 114, 4, 2 |
| forced_bgk | D3Q27 | 1794 | 655 | 292 | 186, 105, 1, 0 |
| forced_trt | D3Q27 | 2069 | 873 | 350 | 240, 106, 4, 0 |
| smagorinsky_forced_bgk | D3Q27 | 2421 | 810 | 400 | 253, 141, 4, 2 |
| forced_trt_split | D3Q27 | 1920 | 885 | 351 | 241, 106, 4, 0 |

## Phase 1, for the record

Before code generation and SIMD, openlb-rs reached 0.70 (f64) and 0.48 (f32) of OpenLB's scalar rate at 64³ on the same machine.
