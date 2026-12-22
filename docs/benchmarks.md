# Benchmarks

`cargo xtask bench P1` builds OpenLB and openlb-rs on the same machine, runs them in alternation and keeps the best rate of each. OpenLB runs with its own generated kernels and `-march=native`, openlb-rs with `target-cpu=native`; both use one thread and one block.

## P1: closed box 64³, D3Q19 BGK, bounce-back walls

| Date | CPU | Load | Precision | OpenLB SISD | openlb-rs | Ratio |
|---|---|---|---|---:|---:|---:|
| 2026-12-22 | Intel Core i3-8100 | 23 | f64 | 7.87 MLUPS | 5.52 MLUPS | 0.70 |
| 2026-12-22 | Intel Core i3-8100 | 23 | f32 | 11.24 MLUPS | 5.43 MLUPS | 0.48 |

**These rates are provisional.** The machine was busy with other work (load 23 on 4 cores), so the absolute rates are far below what the processor can do. A second run at load 44 gave 0.70 and 0.61. Repeat on an idle machine before using any of these numbers.

What they show: openlb-rs is slower than OpenLB today. It evaluates the generic formulas cell by cell, while OpenLB runs kernels with common subexpressions removed. Closing this gap is the content of Phase 2 (`olb-codegen`, SIMD); the target is gate G2.
