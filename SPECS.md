# openlb-rs — Technical Specification

| | |
|---|---|
| **Status** | v1.2 — Phases 0 to 5 implemented, 6 to 8 in part (Section 13.1); corrected by what the implementation measured (supersedes v1.1) |
| **Date** | 2026-12-24 |
| **Owner** | Gaussian R&D Team (Gaussian.id) |
| **Upstream baseline** | OpenLB `1.9r0`: head of `gitlab.com/openlb/release` at commit `11b5b76e` (2026-12-07), GPL-2.0-or-later, vendored in `vendors/openlb`. This head is newer than the archived release 1.9.0 (Zenodo 10.5281/zenodo.17899765, December 2025) and already contains the SYCL platform |
| **Companion documents** | `paper/openlb-rs.pdf` (design rationale with proofs), `CLAUDE.md` (development rules), `proofs/verify_propositions.py` (machine checks) |

**How to read this document.** Section 1 records what was measured in the upstream source. Section 2 states the design goals as testable requirements. Section 3 lists every architectural decision together with the proposition that justifies it; proofs are in the paper (Section IV) and each proposition has a machine check. Sections 4–10 specify the system. Sections 11–14 specify the port, its validation, the roadmap and the risks.

**Evidence labels.** `[S]` verified in the vendored source tree; `[P]` proved in the paper and machine-checked; `[L]` taken from peer-reviewed literature (cited in the paper); `[E]` engineering estimate that must be measured before it is relied on. A requirement resting only on `[E]` is a target, not a fact.

**What changed.** Building the phases against the running oracle showed where v1.0 was wrong or incomplete. The findings are listed in Section 3.1 with the section each one changed. The roadmap (Section 13) now has checkable exit criteria and work packets, and the development process is described in `docs/agents.md`.

**What changed from draft v0.1.** The draft was written without access to the source. It has been checked against the clone and corrected: the module inventory is now measured (Section 1.2); the source tree paths were wrong in several places (`src/descriptor/`, not `src/dynamics/latticeDescriptors.h`; `tinyxml2`, not `tinyxml`); SYCL is a first-class platform in the tree, not a future item; sparse tile storage, FSI, UQ, structural mechanics and two refinement schemes exist upstream and were missing; the licence consequence of Apache-2.0 dependencies was missing; frontends, visualisation, the Smiley Core integration and the two target industries were not specified; and no decision carried a proof.

---

## 1. Upstream system as measured

### 1.1 Identity `[S]`

OpenLB is a C++20 lattice Boltzmann framework. Its README lists MPI and OpenMP parallelism, AVX2/AVX-512 vectorisation, CUDA and HIP (ROCm) GPU support, and an integrated common-subexpression-elimination (CSE) code generator based on Python, SymPy and Mako. The build uses GNU Make with per-site files in `config/` (37 files, including `gpu_sycl_aurora.mk`, `gpu_hip_lumi.mk` and `emscripten.mk`). The licence header of every source file is GPL version 2 "or (at your option) any later version".

### 1.2 Module inventory `[S]`

Lines are physical lines of `.h`, `.hh` and `.cpp` files, counted with `wc -l` on the vendored tree.

| Module (`src/…`) | Files | Lines | Content | Port class |
|---|---:|---:|---|---|
| `core` | 187 | 50,242 | `SuperLattice`, `BlockLattice`, `Cell`, field arrays, platforms (`platform/cpu/{sisd,simd}`, `platform/gpu/{cuda,hip,sycl}`), operators, stages, unit converter, serialiser, sparse tiles | Rewrite |
| `descriptor` | 12 | 3,125 | D2Q4/5/8/9, D3Q7/13/15/19/27, fields, MRT and cumulant tables, RTLBM variants | Rewrite |
| `dynamics` | 92 | 36,618 | `dynamics::Tuple`, momenta, equilibria, collisions (BGK, TRT, MRT, HRR, KBC, cumulant, entropic, LES), forcing, power-law, Carreau–Yasuda, Casson, porous, Shan–Chen, free energy, free surface, phase field | Rewrite |
| `boundary` | 129 | 23,926 | Bounce-back, local and interpolated velocity/pressure, convection, Bouzidi, partial slip, characteristic, advection–diffusion | Rewrite |
| `cse` | 449 | 69,639 | Generated CSE specialisations (444 `*.cse.h` files, 72,942 lines in the tree) | Regenerate, never translate |
| `functors` | 463 | 60,492 | Analytical, indicator, lattice and super functors, error norms, interpolation | Rewrite on demand |
| `geometry` | 19 | 7,322 | Cuboid decomposition, block and super geometry, discrete normals | Rewrite |
| `communication` | 32 | 7,777 | MPI and OpenMP managers, super communicator, load balancers (heuristic, heterogeneous, random, block) | Rewrite over `rsmpi` |
| `io` | 75 | 22,409 | VTK writers, STL reader, XML (tinyxml2), CSV, gnuplot, images, checkpoints | Rewrite with fuzzed parsers |
| `particles` | 71 | 20,202 | Resolved and sub-grid particles, contact, particle manager | Rewrite (Tier 2) |
| `optimization` | 39 | 8,134 | Adjoint and AD-based optimisation, optimisers | Rewrite (Tier 2) |
| `refinement` | 31 | 7,265 | Cell-centred and vertex-centred refinement, octree, AMR writer | Rewrite (Tier 2) |
| `fsi` | 32 | 7,313 | Porous-element and immersed-boundary FSI | Rewrite (Tier 2) |
| `reaction`, `uq`, `solver`, `case`, `structuralmechanics`, `utilities` | 158 | 26,861 | Reactions, polynomial chaos and Monte Carlo UQ, solver wrapper, unified case, linear elasticity, AD types (`aDiff.h`, `aDiffTape.h`), `Fraction` | Mixed |
| **Total** | **1,820** | **≈351,000** | of which ≈281,000 hand-written | |

Examples: 138 cases in 22 categories under `examples/` (largest: optimisation 24, multi-component 21, laminar 13). Tests: `tests/{unit,integration,benchmarks,communication,examples}` with GoogleTest. External code: `tinyxml2`, `zlib`, `gtest`. Optional features: OpenBLAS, OpenVDB, PROJ, VTK, preCICE.

### 1.3 Mechanisms that determine performance `[S]`

1. **Population storage as deviations.** `equilibrium<D>::secondOrder` in `src/dynamics/lbm.h` returns `rho*t_i*(…) - t_i`: the lattice stores `f_i − t_i`, not `f_i`.
2. **Structure-of-arrays with cyclic columns.** Each population is one `CyclicColumn`. Propagation is `rotate(offset)`: an integer shift update followed by a base-pointer refresh. The neighbour offset is `dir * projection` (`BlockStructure::getNeighborDistance`).
3. **Double virtual mapping.** `cpu::simd::CyclicColumn` creates a `memfd` and maps it twice at adjacent addresses with `mmap(MAP_SHARED|MAP_FIXED)`; `gpu::cuda::CyclicColumn` does the same with `cuMemMap`. The SISD column uses plain storage.
4. **Platform enumeration.** `Platform ∈ {CPU_SISD, CPU_SIMD, GPU_CUDA, GPU_HIP, GPU_SYCL}`, selected per block.
5. **Compile-time model composition.** A model is the type `dynamics::Tuple<T, DESCRIPTOR, MOMENTA, EQUILIBRIUM, COLLISION, COMBINATION_RULE>`.
6. **Operator scopes and stages.** `OperatorScope ∈ {PerCell, PerBlock, PerCellWithParameters, PerBlockWithParameters}`; stages are tag types (`PreCollide`, `PostCollide`, `PostStream`, `PreCoupling`, `PostCoupling`, …).
7. **Exact constants.** Weights and `cs2` are `Fraction` values; velocity sets and `opposite` are integer tables (`src/descriptor/definition/common.h`).
8. **Sparse tiles.** `core/platform/sparseTiles.h` groups cells into power-of-two tiles (default 1×1×64) for sparse geometries.
9. **Benchmark precision.** `examples/laminar/cavity3dBenchmark` instantiates `Lattice<float, D3Q19<…>>`: published GPU numbers are single precision.

### 1.4 Published reference points `[L]`

Only figures traced to a primary source are listed. They are context; before a performance gate is evaluated the OpenLB number is **re-measured on the gate hardware** with the vendored source.

| Source | Figure |
|---|---|
| OpenLB 1.5 release announcement (Zenodo 10.5281/zenodo.6469606) | 1000³ single-precision cavity: 24.8 GLUPs on one HoreKa node (4× A100), 42.2 GLUPs on two nodes (85 % strong efficiency); 2.7 GLUPs on two CPU-only nodes |
| openlb.net performance page | about 1.33 TLUPs on 512 A100 GPUs (128 HoreKa nodes), OpenLB 1.5; 21.12 TLUPs on 1,000 Aurora nodes with 4·10¹² single-precision D3Q19 cells |
| Kummerländer et al., J. Parallel Distrib. Comput. 206 (2025) 105169 | single-node load balancing on heterogeneous CPU–GPU nodes |

Removed from draft v0.1 because no source could be found: "51.2 TLUP/s on 12,288 Intel GPUs", "18 billion cells" for the HoreKa run, and every figure attributed to the SC '26 paper (accepted, final text not available to us).

---

## 2. Design goals as requirements

| ID | Goal | Requirement | Verified by |
|---|---|---|---|
| G1 | High performance, hybrid C/C++ and Rust | ≥ 0.95× the OpenLB cell-update rate on the same device and precision at gate G3/G4; ≥ 80 % of the bandwidth roofline (Prop. 9) for D3Q19 BGK. The C/C++ components that are already optimal stay (Section 5.3). | `xtask bench`, P1–P3 |
| G2 | Hardware accelerators | One model source runs on scalar CPU, SIMD CPU, wgpu (Vulkan, Metal, DX12, WebGPU), CUDA, and through FFI on HIP and SYCL. Cross-backend agreement within tolerance class T1′ (Section 12.2). | C14 |
| G3 | Agentic AI and foundation models | Every capability is callable through one typed schema (MCP, HTTP, CLI). Language models are served locally by Smiley Core. Field models implement `FieldModel` and pass the admissibility guard (Prop. 16). | A1–A5, M1–M6 |
| G4 | Admin and control panel | One control-plane API drives its frontends: one program in Rust for desktop and browser (GPUI), Studio in the browser (React, Nivo), and a Ratatui TUI. No frontend holds simulation state. | UI acceptance, Section 8 |
| G5 | Visualisation | Interactive slices, isosurfaces, streamlines, volume rendering and surface fields (wall shear stress) at ≥ 30 frames/s on a 256³ field in the web view; zero-copy field access in the native view. | V1–V4 |
| G6 | Reuse | Every adopted crate is listed with version, licence and role (Section 10); no dependency without an entry. | `cargo deny` |
| G7 | Healthcare and cosmetics | Two domain packs with validated reference cases (Section 9) and a credibility evidence bundle per run. | H1–H6, B1–B6 |
| G8 | Safety and reproducibility | `#![forbid(unsafe_code)]` outside four audited crates; bitwise reproducibility on scalar CPU f64; rank-count-independent reductions in deterministic mode (Prop. 13). | Miri, T1, C15 |

---

## 3. Design decisions and their justification

Each decision is stated as a problem, answered by a proposition, and enforced by a test. "Check" refers to the identifier printed by `proofs/verify_propositions.py`, which parses the lattice tables from the vendored OpenLB source and currently reports 13/13 checks passing. (Until v1.1 the check of P13 printed its numbers without testing anything; it now counts the memory transfers of both schemes in a simulated write-back cache.) Propositions 6, 11, 15 and 16 are proved in the paper and have no machine check; their enforcing tests are listed in the last column.

| # | Decision | Proposition (proof in paper, Section IV) | Check | Enforced by |
|---|---|---|---|---|
| D1 | Lattice constants are exact rationals evaluated at compile time; Navier–Stokes models are admitted only on D2Q9, D3Q15, D3Q19, D3Q27; advection–diffusion on D2Q5, D3Q7 | **Prop. 1.** The discrete moments of these lattices equal the Maxwellian moments exactly through order 5 (D2Q9, D3Q15, D3Q19, D3Q27) and order 3 (D2Q5, D3Q7, D3Q13) | P1, P2 | `const` assertions in `olb-descriptor` |
| D2 | Collision operators are tested for exact conservation in rational arithmetic | **Prop. 2.** BGK with the second-order equilibrium conserves mass and momentum for every relaxation rate | P3 | `Real = Rational` instantiation in unit tests |
| D3 | Pre-flight and run-time Mach guard: `check` warns above a lattice velocity of 0.15 (`Ma ≈ 0.26`, compressibility error of a few per cent) and refuses above 0.3 (`Ma ≈ 0.52`); the hard limit for admissibility is `|u| ≤ c_s` (`Ma ≤ 1`) | **Prop. 3.** The second-order equilibrium is non-negative for all populations if `|u| ≤ c_s`; the bound is attained | P4 | `Case::check`, divergence test during the run |
| D4 | Populations are stored as `f_i − t_i`; single precision is the default on GPUs | **Prop. 4.** Deviation storage reduces the representation error of the perturbation by the factor `t_i/|f_i − t_i|` | P9 | Storage convention in `olb-field` |
| D5 | Propagation is a per-population index rotation (periodic shift) | **Thm. 5.** Rotation by `δ_i = c_i · p` equals explicit streaming on every cell whose upstream cone lies in the padded block | P5 | Lock-step test against explicit streaming |
| D6 | The cyclic column is one audited `unsafe` abstraction with a contiguous window | **Prop. 6.** With a double mapping of length `2N`, every window `[s, s+N)`, `0 ≤ s < N`, is contiguous and aliases each cell exactly once | — | Miri, property tests in `olb-vmem` |
| D7 | Cell-local operators run in any order and partition; non-local operators are scheduled by priority level, and inside a level they read a snapshot (F4, F6) | **Thm. 7.** Operators with pairwise disjoint write sets and no read–write overlap commute; any schedule gives the sequential result bitwise | P7 | Lock-step and decomposition tests in `olb-boundary` |
| D8 | Overlap width is derived from the operator stencil radius; one exchange after collision, and one before every operator level that reads neighbours (F3) | **Thm. 8.** With overlap `≥ r` synchronised after collision, the block-decomposed step equals the single-block step bitwise | P6 | Lock-step multi-block test |
| D9 | Performance is reported as a fraction of the bandwidth roofline; the parity target is against OpenLB, not above the roofline | **Prop. 9.** In-place propagation moves `2qs` bytes per cell update, two-lattice streaming `3qs` with write-allocate; throughput `≤ B/(2qs)` | P13 | `xtask bench` report |
| D10 | The kernel optimiser has two modes: *exact* (value numbering) and *fast* (rearranged formulas, F19) | **Prop. 10.** Value numbering preserves IEEE-754 results bitwise; reassociation does not | P8 | T1 uses exact mode; fast mode is gated by T1′ |
| D11 | Hot kernels are traced to straight-line SSA and emitted per backend | **Prop. 11.** A straight-line program over `{+,−,×,÷,√,select}` has an equivalent in every target that offers these operations elementwise | — | Emitted-kernel ≡ reference test per backend |
| D12 | Blocks are assigned to devices by longest-processing-time first on measured throughput | **Thm. 12 (Graham).** LPT is within `4/3 − 1/(3m)` of the optimal makespan on `m` identical devices; the problem is NP-hard | P10 | Load-balancer unit tests |
| D13 | Global reductions use a fixed-shape pairwise tree in deterministic mode | **Prop. 13.** The result is independent of the number of ranks | P11 | C15 |
| D14 | Differentiation uses one generic scalar: dual numbers forward, tape with binomial checkpointing in reverse | **Prop. 14.** Dual-number evaluation of a straight-line program returns its exact derivative | P12 | T6 gradient tests |
| D15 | Physical and lattice quantities are distinct types | **Prop. 15.** If dimensions form a group homomorphism into `Z^7`, every well-typed expression is dimensionally homogeneous | — | Compile-fail tests |
| D16 | Every field-model output passes a projection and a verification window before it enters the lattice | **Prop. 16.** The projection returns a state with non-negative populations and the predicted mass | — | M3, M5 |

**Scope of the proofs.** The propositions are statements about the algorithm and the data layout. They do not prove that an implementation is free of defects; that is the role of the differential tests in Section 12. Classical results (Chapman–Enskog consistency, Graham's bound, binomial checkpointing) are cited, not re-proved.

### 3.1 Findings from the implementation

Each finding was made by running upstream code. "Where" names the section or crate that changed.

| # | Finding | Consequence | Where |
|---|---|---|---|
| F1 | The upstream operation order is reproducible only with `-DDISABLE_CSE`, `-ffp-contract=off` and without `-march=native`; OpenLB does not compile with Apple clang | the bitwise oracle and the performance oracle are different builds; GCC is required and its version is recorded | 11.3 |
| F2 | `Real: PartialOrd` lets kernels branch, which contradicts D11; `sqrt` does not exist in exact arithmetic | `Real` has an associated `Mask`, `lt` and `select`, and no `PartialOrd`; `Sqrt` is a separate trait | 4.3 |
| F3 | One exchange per step is not enough: boundary operators read the density and velocity of neighbours *after* streaming, and edges read values that flat walls have just written | an exchange precedes every operator level that reads neighbours | D8, 4.4 |
| F4 | Priorities are observable. Replacing them by automatically computed levels changes results | upstream priorities are kept as `PostStreamOperator::level` | D7, 4.4 |
| F5 | Inside one priority the upstream CPU code runs operators in the order of compiler-generated type names, and later operators see earlier results. Upstream GPU code reads a snapshot instead, so upstream CPU and GPU differ from each other | two orders: `Order::Upstream` reproduces the CPU and is used for T1 only; `Order::Deterministic` reads a snapshot and is used by every case | 4.4, 6 |
| F6 | The flat pressure operator reads neighbours of its own kind, which breaks the premise of Theorem 7 | results are independent of the decomposition only with `Order::Deterministic` | 6 |
| F7 | `initialize()` applies the post-stream operators once to the initial state | `SuperLattice::initialize()` does the same; a restart must not repeat it | 4.4 |
| F8 | Cells without dynamics hold zero populations, and overlap cells outside the domain keep stale values from the previous step | out-of-domain cells are vacuum (zero) in openlb-rs; no operator reads them | 6 |
| F9 | `ConstRhoBGK` reads the average density of the previous step, so its result depends on the order of a global sum | covered by the two orders of F5; deterministic mode uses the pairwise tree of Prop. 13 | 6 |
| F10 | Smagorinsky with Guo forcing uses the *effective* relaxation frequency in the force term | `collide` receives a per-cell copy of the parameters | `olb-dynamics` |
| F11 | **Upstream forced TRT applies the wrong force.** It scales the whole force term with the frequency of the even moments; at `τ = 0.8`, `Λ = 3/16` the fluid receives 59/72 of the force. Proved in rational arithmetic and confirmed by the golden data; the channel flow is 18 % too slow | `ForcedTrt` scales each parity with its own frequency and is what cases use; `Guo<Trt>` reproduces upstream for the oracle test. Not yet reported upstream | `olb-dynamics` |
| F12 | Bitwise agreement is promised, and recorded, for f64 only | f32 is class T1′ | 12.2 |
| F13 | Phase 1 cannot reach its gate without geometry, output, error norms and several blocks, which v1.0 scheduled for Phase 2 | moved to Phase 1; `cylinder2d` moved to Phase 2 | 13 |
| F14 | Compiling the time loop once per collision model took more than eight minutes for one binary | the bulk collision sits behind one virtual call per row of cells; everything else compiles once per scalar and lattice | 4.3, R3 |
| F15 | CI cannot vendor OpenLB, but golden data can be committed | CI replays goldens on every push and rebuilds the oracle at the pinned commit in a separate job | 12.3 |
| F16 | An independent review found 12 defects, none in the kernels, all in case checking and claims: `const_rho_bgk` with openings converged to a wrong flow, bounce-back walls stood half a cell inside the domain, and a residual over an incomplete interval reported convergence | `check` refuses misleading combinations; walls stand where the file puts them; every defect has a test | `olb-case` |

The following were found in Phase 2.

| # | Finding | Consequence | Where |
|---|---|---|---|
| F17 | `IndicatorCircle2D::distance` and `IndicatorSphere3D::distance` return zero whenever the squared length of the *direction* equals the squared radius. The test was meant for the origin | not reproduced: the distance is the one along the ray. Agreement with OpenLB is tested where the two definitions coincide | `olb-geometry` |
| F18 | Upstream also places Bouzidi operators on cells inside the body. No fluid cell reads what they write | left out; populations are compared outside the body, the force on the body everywhere | `olb-boundary` |
| F19 | Value numbering alone brings D3Q19 BGK from 584 to 260 operations; upstream's generated kernel has 267. Pairing opposite populations by hand brings it to 175 | fast mode is a second, hand-arranged formula per model (`olb_dynamics::fast`), proved equal to the first in rational arithmetic. No rewriting engine (`egg`) is needed | 4.5 |
| F20 | A kernel for wide registers is only fast if everything it calls is inlined into the function that enables the instruction set. One closure too many made the lattice three times slower, with every test still passing | speed is a gate criterion of its own; `bench P1` belongs to every change of `olb-platform-simd` | 13.4 |
| F21 | Wall-clock rates on a busy machine scattered by a factor of two. Processor time, which both programs can read, repeats within a few per cent | `bench P1` reports processor time of single-threaded runs | `docs/benchmarks.md` |
| F22 | A sudden inflow fills the channel with sound that decays over hundreds of thousands of steps and shifts the drag by several per cent | `run.start_up` raises the inflow smoothly, with upstream's polynomial | `olb-case` |
| F23 | TRT with the interpolated inflow diverged for the backward-facing step (`τ` = 0.53) and for the cylinder at Re = 100 (`τ` = 0.52); with the local (regularised) inflow both are stable. Upstream's step example uses the local one | both cases use the local one | `cases/` |
| F24 | Phase 1 spread a parabolic inflow over the whole face, also where an obstacle covers a part of it | the profile spans the open part; the reattachment length went from 4.45 to 4.83 step heights (reference 5.0) | `olb-case` |
| F25 | The speed of a row depends on the order of its memory accesses. Handling the end of the row first cost nothing in one measurement and a quarter of the speed in the next, when other programs used the memory; OpenLB was hardly affected | registers are visited in ascending order; a benchmark is repeated at another time before it is believed | `olb-platform-simd` |
| F26 | Upstream's fixed-temperature wall completes the wrong populations at the edges along y whose two components differ: `constructConcreteDynamicsForNormalSpecial` exchanges them. The edges stay wrong for ever, by 0.4 % in a box at one temperature | corrected; `Order::Upstream` repeats it for the comparison | `olb-couplings`: `tests/golden.rs` |
| F27 | Upstream's TRT for advection–diffusion relaxes the flux with the rate that belongs to the magic parameter. The diffusivity is then not the one asked for: nine times too large at `τ` = 0.67 | `Transport::Trt` exchanges the rates; `Transport::UpstreamTrt` reproduces upstream | same |
| F28 | In the plug of a yield-stress fluid the viscosity has no bound. With relaxation times up to 20 the plug of a Casson fluid oscillated and never settled | cases bound the relaxation time by 5, which also gave the smaller error | `olb-case`: `tests/fluids.rs` |
| F29 | On the steps of a voxelised pipe the wall shear stress is right on average (4.5 % low on 10 cells per radius) and up to 28 % off at single points | stated where the function is documented; maps of the wall shear stress need curved walls | `olb-bio`: `tests/pulse.rs` |
| F30 | An independent review of Phase 4 found 16 defects, none in the ported formulas. The worst: a heat case in a fluid at rest "converged" before any heat had moved, because the residual saw only the kinetic energy; the bounds of F28 replaced a fluid by another one without a word; bricks of the skin model were a cell too thin | the residual is the larger change of energy and temperature; the check refuses or names a viscosity law that leaves the bounds at the shear rates of the case, and the report gives the share of cells held there; h cells make a brick |
| F31 | Functions that read one cell answered for cells of other processes as if these were at rest, so a checkpoint or a force of a distributed lattice would have been wrong without a sign | `rho_u`, `stress` and the force panic there, `save` returns an error; the gathering functions work on any distribution |
| F32 | A run that started from its own steady state still needed nine tenths of the steps of one from rest: the cells of moving and resting walls had no non-equilibrium part, and these errors decay as slowly as the flow develops | the start state gets the stress on wall cells too, from one-sided differences, and the pressure of the fluid next to them; the same run then needs a seventh | `olb-ml`: `tests/guard.rs` |
| F33 | The chat server of Smiley refuses requests that carry `tools`, and messages with the role `tool`; an earlier version of this document said the opposite | the tools are part of the text and the model answers with one JSON object, which works with any server of this interface | `olb-agent`: `tests/agent.rs` |
| F34 | A network inside the collision costs far more than the collision: on one core a step with 97 weights took 40 times as long as with the Smagorinsky model | stated in Section 7.2; evaluating rows instead of cells is the way to a usable speed | `olb-ml`: `tests/guard.rs` |
| F35 | An independent review of Phase 5 found 18 defects. The worst: a data set recorded values that the case had rounded away, because `1` in a file was taken for a whole number; a start from a prediction changed runs that do not end at a steady state; the start of a driven flow was too fast by half a force, and cells of bounce-back walls held a fluid at rest instead of what the flow sends into them | values are rounded only where the case takes whole numbers, and then recorded so; a start needs `run.residual`; the start has the half force, and bounce-back cells hold the reflected populations | `olb-data`, `olb-ml`: tests |

The following were found in Phase 6.

| # | Finding | Consequence | Where |
|---|---|---|---|
| F36 | Upstream's drag on small particles is implicit, but gravity is added outside of it. By the formula, a particle then sinks too fast by `g Δt`, which matters when its response time is of the order of a time step | gravity is part of the implicit step; without gravity the paths equal OpenLB bitwise | `olb-particles` |
| F37 | A droplet reaches its contact angle slowly: after 40,000 steps one that started at 90° stood at 49° to 52° on its way to 45°. A test that stops early measures the start | the test starts 10° off and allows 4°; the largest error was 3.3°, at 120° | `olb-couplings`: `tests/droplets.rs` |
| F38 | A body in a periodic channel drives a flow around the period, and its velocity comes out 1.6 times that of an endless channel | such tests close the ends | `olb-couplings`: `tests/bodies.rs` |
| F39 | In upstream's refinement the layer of cells that both grids share collides on neither. Populations that run along it never leave it, so the layer passes on neither the body force nor the full shear stress: a channel with three grids is wrong by 15.6 % of its largest velocity | the shared layer collides on the coarse grid (`Refined::new`): 0.11 %. `Refined::like_upstream` equals OpenLB bitwise and is for comparisons only | `olb-lattice`: `refined.rs`; `olb-couplings`: `tests/refined.rs` |
| F40 | Upstream's surface tension at free surfaces (`plicCube` and the curvature in `freeSurfaceHelpers.hh`) is taken from FluidX3D, as its own comments say. The licence of FluidX3D does not allow commercial use | this part is not ported and nothing of it is recorded; the curvature here comes from height functions (Cummins et al. 2005). Whoever ships OpenLB itself should settle the point with its authors | `olb-couplings`: `surface.rs` |
| F41 | By its formula, upstream's surface tension is right in 3-D, where the curvature is the mean one, and twice too large in 2-D, where the same factor 6 meets the full curvature. This was read, not measured | the pressure step is `σ` times the sum of the principal curvatures | `olb-couplings`: `tests/surface.rs` |
| F42 | A gas cell that joins the surface starts with an equilibrium that ignores half of the body force; cells at the start of a run take it into account | kept, so that replays are bitwise equal | `olb-couplings`: `surface.rs` |
| F43 | The potential of Shan and Chen (1994) uses the exponential function, whose last bit no standard fixes: with the maths libraries of macOS 15 and Linux, OpenLB itself records different bits | this potential is compared to rounding (1e-12), cell by cell; Carnahan and Starling's takes the same coupling through the bitwise test (T1) | `olb-couplings`, `xtask` |
| F44 | Openings of the free-energy model. (a) A pure fluid settles a little away from an order parameter of ±1 where its surface is curved; an inlet that prescribes exactly ±1 then carries a step, the model answers it with a force, and only about 70 % of the set flow came in. (b) With a mobility of 1 about 15 % of the second fluid that enters a T-junction leaves dissolved in the main stream; with a mobility of 0.1 nothing dissolves, but the main inlet stalls. (c) The model keeps an order parameter at rest in the population that does not move, so cells that do not collide cannot be openings, and a start from the equilibrium of a fluid disturbs the first steps | (a) the order parameter of an inlet follows the cell inside within 0.1; the flow that enters is then within 2 % of the set one. (b) kept and stated; the test of B6 uses a mobility of 1. (c) openings need the bulk dynamics and a layer of cells without dynamics behind them, and the test starts from the state at rest | `olb-couplings`: `ports.rs`, `tests/junction.rs` |
| F45 | Upstream's example `aorta3d` with `RESOLUTION = 20` and walls after Bouzidi sends 45.4 % of the blood through the first of its two branches; with walls that bounce back 50.3 %, and with `RESOLUTION = 40` and Bouzidi 50.5 %. Just above the two outlets, which are both set to the same pressure, the pressure is then 401 and 204 Pa on the coarse grid, and 67 and 64 Pa on the fine one | openlb-rs is compared with upstream on the coarse grid with both kinds of walls; its curved walls give 49.6 % there and 50.2 % on the fine grid | `olb-case`: `tests/vessels.rs` |
| F46 | Upstream carries a transported quantity with the velocity `u` of the flow lattice (`NavierStokesAdvectionDiffusionCoupling`), and its transport equation has the form `∂T + ∇·(uT) = α∇²T`. Where the density of the flow changes, `∇·u` is not zero, and the equation gains a source `−T ∇·u` with `T` in lattice units, which is near 1 whatever the temperature. In a channel whose density falls by 4.8 % from inlet to outlet this sink took 0.48 K off a difference of 10 K: the decay rate of the Graetz problem came out as 0.38 rising to 0.47 per plate distance instead of 0.299 | `Boussinesq::apply` reproduces upstream and is bitwise equal. `Boussinesq::apply_with_mass_flux` carries the quantity with `ρu`, which has no divergence in a steady flow; case files use it. The rate is then constant along the channel and equals the exact one for the mass flux that really flows | `olb-case`: `tests/fluids.rs`, `heat_leaves_through_an_opening` |
| F47 | Upstream's outflow for a transported quantity (`setZeroGradientBoundary`, 3-D only) acts between collision and streaming and writes the mean of what two fluid cells send. Into the populations of its boundary cells that nothing reads it writes zeros whose sign depends on the order of its sweep | `set_outflow` is the same operator after streaming, where both values have moved one cell on, and skips the initial state (`PostStreamOperator::at_start`). The fluid is bitwise equal; the dead populations are compared as numbers. The operator is the same in 2-D, where upstream offers none | `olb-couplings`: `tests/golden.rs`, `outflow_of_heat` |

The paper still describes the design of v1.0. Where the two differ, this section is right; F3 to F6 qualify the statements of Theorems 7 and 8 there.

---

## 4. Architecture

### 4.1 Layers

```
 L6  Frontends        studio (React + Nivo) · olb-tui (Ratatui) · olb-view, olb-render, olb-gui (GPUI + wgpu)
 L5  Control plane    olb-serve (axum: REST, WebSocket) · olb-agent (MCP) · olb-cli
 L4  Intelligence     olb-ml (FieldModel, learned closure, guard) · olb-data · olb-ad · olb-opt · olb-uq
 L3  Domain packs     olb-bio (healthcare) · olb-cosmo (beauty and cosmetics)
 L2  Simulation       olb-case · olb-geometry · olb-boundary · olb-couplings · olb-particles · olb-functors · olb-io
 L1  Lattice engine   olb-lattice · olb-comm · olb-codegen · olb-kernels · olb-platform-{cpu,simd,wgpu,cuda,ffi}
 L0  Foundations      olb-core · olb-descriptor · olb-vmem · olb-field · olb-cell · olb-dynamics
```

A crate may depend only on crates in its own layer or below. `cargo xtask check-layers` enforces this in CI.

### 4.2 Workspace

Implemented in Phases 0 to 6: `olb-core`, `olb-descriptor`, `olb-cell`, `olb-vmem`, `olb-codegen`, `olb-kernels`, `olb-platform-simd`, `olb-field`, `olb-dynamics`, `olb-geometry`, `olb-lattice`, `olb-boundary`, `olb-functors`, `olb-io`, `olb-case`, `olb-cli`, `olb-serve`, `olb-agent`, `olb-tui`, `olb-comm`, `olb-couplings`, `olb-bio`, `olb-cosmo`, `olb-ad`, `olb-opt`, `olb-data`, `olb-ml`, `olb-uq`, `olb-particles`, plus `olb-testkit` (golden files and random numbers for tests; a dev-dependency only). The rest is planned.

```
openlb-rs/
├─ crates/
│  ├─ olb-core           Real trait, Rational, Vector, units, error types
│  ├─ olb-descriptor     velocity sets, weights, field lists (const tables + const assertions)
│  ├─ olb-vmem           UNSAFE: double-mapped ring buffer
│  ├─ olb-field          cyclic columns; later host and device mirrors, sparse tiles
│  ├─ olb-cell           Cell, Parameters, CellStatistic traits and views
│  ├─ olb-dynamics       momenta, equilibria, collisions, forcing, rheology; dynamics!{} macro
│  ├─ olb-codegen        Expr tracer → SSA → optimiser (exact | fast) → emitters
│  ├─ olb-kernels        the emitted kernels, generated at build time
│  ├─ olb-platform-cpu   reserved; scalar code is a level of olb-platform-simd
│  ├─ olb-platform-simd  UNSAFE: AVX2, AVX-512, NEON and scalar, chosen at run time
│  ├─ olb-platform-wgpu  GPU backend without unsafe code         (wgpu)
│  ├─ olb-platform-cuda  UNSAFE: CUDA C emitter, NVRTC           (cudarc)
│  ├─ olb-platform-ffi   UNSAFE: OpenLB C++ kernels (HIP, SYCL) and oracle shims
│  ├─ olb-lattice        BlockLattice, SuperLattice, step DAG, executor
│  ├─ olb-comm           Communicator trait: one process, threads, MPI (feature `mpi`, rsmpi)
│  ├─ olb-geometry       indicators, STL, voxel masks, cuboid decomposition, load balancer
│  ├─ olb-boundary       boundary operators
│  ├─ olb-couplings      buoyancy, two-phase models, rigid bodies; planned: reaction, electrochemistry
│  ├─ olb-particles      small particles carried by a flow
│  ├─ olb-functors       field expressions, error norms, statistics
│  ├─ olb-io             VTI, Zarr v3, NIfTI, checkpoints; planned: HDF5
│  ├─ olb-case           typed case model and builder, pre-flight validation
│  ├─ olb-ad, olb-opt    differentiation and optimisation
│  ├─ olb-uq             uncertainty by polynomial chaos
│  ├─ olb-ml             FieldModel trait, POD, network, learned closure, verification
│  ├─ olb-data           dataset writers, provenance, manifests
│  ├─ olb-bio, olb-cosmo domain packs
│  ├─ olb-agent          MCP server: tools, budget, log; conversation with a local language model
│  ├─ olb-serve          control-plane server (axum, tokio)
│  ├─ olb-tui            terminal frontend (ratatui, crossterm)
│  └─ olb-cli            `olb` binary
├─ apps/gui/             graphical frontend for desktop and browser (GPUI); a workspace of its own
├─ apps/studio/          React 19 frontend (Nivo)
├─ cases/                ported OpenLB examples and domain cases
├─ proofs/               machine checks for Section 3
├─ paper/                technical report (LaTeX, PDF)
├─ tests/                golden, lock-step, convergence, bench, fuzz, ad
├─ xtask/                oracle build, A/B runs, reports, layer check
└─ vendors/              read-only reference clones (never a build dependency)
```

`unsafe` is permitted only in `olb-vmem`, `olb-platform-simd`, `olb-platform-cuda` and `olb-platform-ffi`.

### 4.3 Core abstractions

As implemented; doc comments are shortened.

```rust
/// f32, f64, Rational (exact tests), Traced (kernel tracing, later code generation).
pub trait Real: Copy + Add + Sub + Mul + Div + Neg + /* … */ {
    type Mask: Copy;                                       // not bool: kernels cannot branch
    fn from_ratio(num: i64, den: i64) -> Self;
    fn lt(self, other: Self) -> Self::Mask;
    fn select(mask: Self::Mask, a: Self, b: Self) -> Self;
}
pub trait Sqrt: Real { fn sqrt(self) -> Self; }            // Rational does not implement it

pub trait Descriptor: Copy + Send + Sync + 'static {
    const D: usize;  const Q: usize;
    const C: &'static [[i8; 3]];                           // third component zero in 2-D
    const W: &'static [(i64, i64)];                        // exact weights
    const OPPOSITE: &'static [u8];
    const CS2: Rational;
    const ISOTROPY: u32;                                   // checked at compile time (P1)
    type Pops<R: Real>: Copy + AsRef<[R]> + AsMut<[R]>;    // [R; Q]
}
pub trait NavierStokes: Descriptor {}                      // D2Q9, D3Q15, D3Q19, D3Q27 only (D1)

pub trait Collision<R: Real>: Copy + Default + Send + Sync + 'static {
    const FORCED: bool = false;
    const AVERAGE_RHO: bool = false;
    /// `p` is a per-cell copy: a turbulence model replaces `omega` (F10).
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(m: M, cell: &mut C, p: &mut Params<R>)
        -> CellStatistic<R>;
}

pub trait PostStreamOperator<R: Float, D: Descriptor>: Send + Sync {
    fn level(&self) -> u8;                                 // upstream priority (F4)
    fn rank(&self) -> u8 { 0 }                             // position inside a level, Order::Upstream only (F5)
    fn reads(&self) -> Vec<[i32; 3]>;                      // drives the halo exchange (F3)
    fn apply(&self, at: &dyn Neighbourhood<R, D>, p: &Params<R>) -> D::Pops<R>;
}
```

`SuperLattice<R, D>` is generic over the scalar and the lattice only. The bulk collision operator is passed to `SuperLattice::new` and stored behind a private trait with one virtual call per row of cells (F14). Boundary cells use a table of dynamics chosen per cell. `Backend { level, fast }` selects the instruction set and the kernel version of that row; `olb-platform-simd` runs it. The `Platform` trait of v1.0, which also has to cover column storage and halo exchange on a device, is designed together with the first device backend (Section 5.1).

Stable Rust only. `generic_const_exprs`, `portable_simd`, `autodiff` and `gpu_offload` are unstable as of Rust 1.100 and are not used; descriptor-sized arrays come from the associated type `Pops<R>`.

### 4.4 Time step

```
collide (bulk rows, then cells with other dynamics)
   → exchange populations
   → rotate (O(Q) per block)
   → for each operator level, ascending:
        exchange what the level reads → apply its operators
   → reduce statistics (only when asked, or when the collision needs the average density)
```

`initialize()` runs the operator levels once on the initial state (F7). `Order::Upstream` applies the operators of a level one after another; `Order::Deterministic` reads a snapshot taken before the level (F5). Blocks run in parallel with rayon; thread count and block count do not change a result in deterministic order.

### 4.5 Kernel pipeline (`olb-codegen`)

1. **Trace.** `Dynamics::collide` is instantiated with `R = Expr` on a symbolic cell. A model that branches on data does not compile because `Expr` does not implement `PartialOrd` into `bool`; it must use `select`.
2. **Optimise.** Value numbering plus the identities that hold bit by bit for finite numbers, signed zeros included (Prop. 10). *Exact* mode applies this to the collision as written, *fast* mode to the arrangement in `olb_dynamics::fast`, and there it also fuses products and sums (F19).
3. **Emit.** Rust source, generic over a scalar or a SIMD register, written by the build script of `olb-kernels`; and WGSL, `olb_codegen::wgsl::shader`, for a GPU backend. Planned: CUDA C (NVRTC at run time).
4. **Cache.** Cargo caches build-time kernels. Kernels compiled at run time will need a key: hash(SSA, backend, precision, access template version).
5. **Verify.** Each emitted kernel is compared with the traced reference on random cells: bitwise in exact mode on CPU, within T1′ otherwise. WGSL needs no GPU for this: naga validates every shader, and a test interprets its statements in `f32` and compares them with the kernel.

OpenLB's generated `*.cse.h` files are not translated. They serve as an expression-count reference for the optimiser.

---

## 5. Accelerators and the C/C++ boundary

### 5.1 Backend matrix

| Target | Mechanism | Precision | Tier | Status of the Rust path |
|---|---|---|---|---|
| CPU scalar | generated Rust, rayon over blocks | f32, f64 | 0 | **implemented** |
| CPU SIMD (AVX2, AVX-512, NEON) | generated Rust over `core::arch` with run-time dispatch | f32, f64 | 1 | **implemented**; AVX2 measured, NEON tested in CI, AVX-512 compiled but not yet run |
| GPU portable: NVIDIA, AMD, Intel, Apple, browser | WGSL through `wgpu` (Vulkan, Metal, DX12, WebGPU) | f32 only (WGSL has no f64) | 1 | mature; performance to be measured `[E]` |
| GPU NVIDIA native | emitted CUDA C, NVRTC, `cudarc`; `cuMemMap` ring buffer | f32, f64 | 2 | mature host bindings |
| GPU AMD native (HIP) | OpenLB `GPU_HIP` platform through `olb-platform-ffi` | f32, f64 | 3 | no maintained high-level Rust binding |
| Intel XPU (oneAPI, SYCL) | OpenLB `GPU_SYCL` platform through `olb-platform-ffi` | f32, f64 | 3 | `oneapi-rs` is experimental |
| TPU | StableHLO emitter from the same SSA (research item R-TPU) | f32, f64 | 4 | no Rust path; see below |
| NVIDIA `cuda-oxide` | optional replacement of the CUDA C emitter | — | watch | research-stage upstream |

**TPU statement.** A TPU executes tensor programs compiled through XLA. No Rust runtime targets it. By Proposition 11 and Theorem 5 an LBM step is a tensor program (elementwise collision plus one `roll` per population), which is how JAX-based solvers such as XLB reach XLA devices. openlb-rs therefore treats the TPU as (a) an inference device for field models served outside the process, available from Tier 1, and (b) a solver target through StableHLO. `olb_codegen::stablehlo::step` prints one time step of a periodic box with bounce-back walls as a tensor program; a test interprets its text in lock-step with the solver (T1), and CI runs it with XLA on a CPU. It has not run on a TPU, it has no openings, and nothing in openlb-rs starts it. The specification does not claim TPU solver support.

### 5.2 Periodic shift per backend

| Backend | Ring buffer | Fallback |
|---|---|---|
| CPU (Linux) | `memfd_create` + two `mmap(MAP_FIXED|MAP_SHARED)` via `rustix` | explicit modular index |
| CPU (macOS) | `shm_open` + two `mmap` via `rustix` | explicit modular index |
| CUDA | `cuMemAddressReserve` + two `cuMemMap` | two-range copy kernel |
| wgpu | not available: one buffer of length `N`, offset passed as uniform, index `(n + s) mod N` computed in the shader | — |

The fallback is always compiled and tested, so correctness never depends on virtual-memory support.

### 5.3 What stays in C/C++

| Component | Reason | Boundary |
|---|---|---|
| MPI implementations | site-tuned for the interconnect | `rsmpi` behind `Communicator` |
| CUDA driver, NVRTC, ROCm, Level Zero | vendor runtimes | `cudarc`, dynamic loading |
| OpenLB HIP and SYCL platforms | proven at scale; no production Rust path | generated `extern "C"` shims, one per registered instantiation, each with an expiry issue |
| OpenLB (unmodified) | numerical oracle for every differential test | built by `xtask oracle`; never shipped |
| ONNX Runtime | field-model inference fallback | `ort` |
| HDF5 | file format library | `hdf5-metno`, optional feature |

Rule: a C/C++ component stays while it is faster or more complete than the Rust alternative *and* it sits behind a trait that a Rust implementation can replace without touching callers.

---

## 6. Numerical contracts

1. Collide, then propagate; overlap synchronised after collision (Thm. 8) and before every operator level that reads neighbours (F3).
2. Velocity sets, weights, `opposite` and `cs2` identical to `src/descriptor/definition/common.h` (checked by P1, P2 and a table diff against the oracle).
3. Stored population is `f_i − t_i`; density is `1 + Σ stored`.
4. Per-model equivalence with OpenLB for every registered `(Dynamics, Descriptor, Real)`.
5. Boundary equivalence per orientation, including discrete-normal classification.
6. Reductions accumulate in f64 on every backend; deterministic mode uses the fixed tree (Prop. 13).
7. Scalar CPU f64 without FMA contraction is bitwise reproducible. With `Order::Upstream` and the block layout of the oracle it is bitwise equal to the oracle (F1, F5). With `Order::Deterministic` it is bitwise independent of block layout and thread count.
8. Unit conversion formulas identical to `core/unitConverter.h`.
9. Cells outside the domain are vacuum: all stored populations are zero (F8).
10. A run that is interrupted and resumed from a checkpoint equals the uninterrupted run bitwise.
11. A case is refused if a prescribed value leaves the valid range of the method, if an obstacle covers no cell, or if a boundary condition cannot be placed; `check` finds everything that would stop `run` before the first step.

---

## 7. Intelligence layer

### 7.1 Smiley Core integration (verified against `vendors/smiley`)

Smiley Core is a CPU inference engine for language models: about 29,600 lines of Rust with one dependency (`memmap2`), GGUF and safetensors readers, AVX2 kernels, a multi-user scheduler, and an OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, `/v1/models`) on `127.0.0.1:8787`. Licence Apache-2.0. **It does not execute fluid-dynamics field models today.** The integration is therefore specified in three planes:

| Plane | What | Availability | Interface |
|---|---|---|---|
| S1 Language | Local language models plan and operate simulations through tools | Now | `olb ask`: `/v1/chat/completions`, with the tools of `olb-agent` in the text (F33) |
| S2 Field | Operator-transformer field models (tensor in, tensor out) served by Smiley Core | Requires a Smiley Core extension (`FieldSession`, endpoint `/v1/fields/predict`) | `olb-ml::backend::smiley`; shared-memory tensors, safetensors weights |
| S3 Embedded | `smiley-core` linked as a library in the desktop shell for an offline assistant | Now (crate has one dependency) | Rust API `Session`, `SessionCfg` |

The S2 extension is specified in Appendix B of the paper and tracked as risk R4.

```rust
pub trait FieldModel: Send {
    fn spec(&self) -> &ModelSpec;       // kind, parameters with their range, grid, case of the training
    fn predict(&mut self, parameters: &[f64]) -> Result<Prediction, ModelError>;   // flow in SI units, names outside the range
    fn predict_case(&mut self, case: &str) -> Result<Prediction, ModelError>;      // refuses a case with other physics
}
```

The trait takes the parameters of a case and returns its steady flow. `Pod` implements it without other software: proper orthogonal decomposition of the training flows, with strengths interpolated by cubic radial functions. Model files are safetensors, which cannot carry code. Models that take a field as input, in ONNX or on Smiley Core, need a second method and are not built.

### 7.2 Roles of field models

| Role | Description | Guard |
|---|---|---|
| R1 Data engine | openlb-rs generates training and evaluation trajectories (Zarr, manifest with seeds and hashes) | deterministic mode |
| R2 Verifier | LBM rollout from the same initial and boundary data scores a model prediction | — |
| R3 Warm start | model prediction initialises the lattice to shorten spin-up | projection + verification window (Prop. 16) |
| R4 Closure | learned sub-grid or wall model as a `Dynamics` combination rule | the viscosity ratio is bounded on every cell and step, with the classical model as fallback; the run itself stops at an unsound density or velocity |
| R5 Surrogate | model answers a query without simulation | must carry an R2 error estimate for the regime |

**How a prediction enters the lattice** (`Options::start`, D16). Density, velocity and stress of every cell pass the projection of Prop. 16 (`olb_dynamics::admit`): the density is kept, a velocity beyond the limit of the case check is shortened, and the stress is reduced until no population is negative. The stress follows from the velocity by differences. The lattice then makes 200 steps on trial; if density or velocity leave the limits, the run starts from rest instead. The report says whether the prediction was used and in how many cells it had to be changed. A prediction therefore changes how long a steady run takes and not where it ends, within the residual of the case. It cannot be combined with heat, a checkpoint or `start_up`.

**How a closure is guarded** (`olb_ml::LearnedViscosity`). The network maps the stress of a cell to an eddy viscosity. An answer that is not a number, negative or too large is replaced by that of the Smagorinsky model on this cell and step, and counted. At present this costs too much for production (F34).

**Data sets** (`olb dataset`). A recipe names a case, ranges and a seed. The samples form a Latin hypercube. The manifest holds the case, all values, the version and the SHA-256 of every file; `--verify` compares the files, refuses missing, additional and special ones, and reads nothing outside the set; `--reproduce` runs a sample again and compares the bits. A recipe can name only a case below its own directory. Whole numbers are rounded before they are recorded. A `Pod` learns from steady samples only. `olb train` fits a `Pod` and lets the solver judge it on the samples that were set apart.

**Gradients** (`olb-ad`, `olb-opt`). `Dual` differentiates a whole simulation forward through the plain kernels. `Adjoint` runs the traced collision backwards, with the states recomputed from a bounded number of checkpoints, and gives the gradient with respect to relaxation frequency, magic parameter, Smagorinsky constant and force at the cost of a few runs. It covers periodic domains with full-way bounce-back walls in one block. `Lbfgs` minimises within bounds.

**Uncertainty** (`olb-uq`). `Chaos` turns uniform and normal inputs into a list of runs at the points of a Gauss rule; `Expansion` gives mean, deviation and the share of every input for single numbers or whole fields, and the result for other inputs without a run. The number of runs grows as a power of the number of inputs, so it is meant for up to about four.

### 7.3 Agent tools (`olb-agent`, `olb mcp`)

The Model Context Protocol over standard input and output, one JSON message per line. The server is written by hand: it needs three requests (`initialize`, `tools/list`, `tools/call`), and `rmcp` would bring an asynchronous runtime and macros for them.

| Tool | Purpose |
|---|---|
| `list_cases`, `read_case` | ready-made cases to start from |
| `check_case`, `suggest_resolution` | errors, warnings, dimensionless numbers and cost, without a run; five grids compared |
| `submit_run`, `list_runs`, `run_status`, `wait_for_run`, `stop_run` | runs; `parent` continues a run or branches off it |
| `repeat_run` | runs a finished run again from its record and compares the checksums of all files |
| `sample_flow` | at most 24 × 24 values on a plane, short enough for a language model |

Policy. The agent is a client of the control plane and can do no more than Studio can. It names cases and runs, never paths or commands; unknown arguments are refused. The limits of the server hold for each run, and a budget of runs and cell updates holds for the session. The cost of a run is charged when it starts, and stopping does not refund it. Every call becomes one line in `agent.jsonl`; when the log cannot be written the session ends. Texts in case files are declared to the model as data; the protection is that no tool can do harm, not that the model obeys.

**A language model of one's own** (`olb ask "…"`). `Planner` gives a task to a model behind a chat interface on this machine, by default Smiley Core on port 8787, and carries out what it asks for until it has an answer. The address is always 127.0.0.1. The model answers with one JSON object per message. It gets refusals and unreadable answers back as text; the same call four times in a row, or 40 answers, end the conversation.

Not built: `register_model`, `export_dataset`, `gradient` as tools. The command line has the first two.

---

## 8. Control plane, frontends and visualisation

### 8.1 Control plane (`olb-serve`)

One process owns the runs; `olb serve` starts it. Frontends are stateless clients, and closing one never stops a run. When the server ends (Ctrl+C or SIGTERM), its runs stop with a checkpoint and can be continued. `olb mcp` without `--port` has a server of its own, which ends with the session of the agent. One run computes at a time and uses all cores; others wait in a queue.

| Request | Answer |
|---|---|
| `GET /api/cases`, `GET /api/cases/{name}` | ready-made cases |
| `POST /api/check` | what `olb check` prints |
| `POST /api/preview` | the geometry of a case, one byte per cell (`Preview::to_bytes`); large grids are thinned out |
| `POST /api/surfaces` | keeps an STL file of at most 256 MiB; the answer has its name for cases, made of its SHA-256, and its bounds |
| `POST /api/runs` | starts a run from the text of a case, optionally with another resolution or the end of a `parent` run |
| `GET /api/runs`, `GET /api/runs/{id}` | state, progress, report |
| `GET /api/runs/{id}/history` | at most 2000 samples of the residual and the forces |
| `GET /api/runs/{id}/slice` | one plane as `f32`: six words (width, height, planes, step, lowest, highest value), then the values; NaN is solid |
| `GET /api/runs/{id}/frame` | the whole picture: size, step, time, place, then pressure and velocity as `f32` (`Frame::to_bytes`) |
| `GET /api/runs/{id}/files/{name}` | fields, checkpoint, case |
| `POST /api/runs/{id}/repeat` | starts a finished run again; `provenance.identical` of the new run says whether all files have the same bits |
| `POST /api/runs/{id}/stop` | ends a run at the next step and writes its checkpoint |
| `GET /api/events` (WebSocket) | a message whenever a run makes progress |

- **Same numbers.** A run started here has the bits of `olb run`: the time loop only shows its state to an `Observer`. The copy for the pictures is thinned out to a fixed number of cells.
- **Limits.** Memory (including the history of a force), cell updates, size of the written files, time and queue length are set by whoever starts the server. At most two checks compute at a time. A case file can lower them and not raise them.
- **Reach.** The server listens on 127.0.0.1 and has no accounts, so remote use goes through an SSH tunnel. It refuses requests whose `Host` is not local, whose `Origin` is another server, local or not, or that a browser marks as caused by another site (`Sec-Fetch-Site`); otherwise any web page open on the same machine could start runs.
- **Provenance.** Each run records the version of the program and the SHA-256 of its files.
- **Persistence.** Each run has a directory with its case, state and results. After a restart, finished runs are listed again and can be continued. Several servers may share a directory; each lists the runs that were there when it started. The pictures of the last four runs stay in memory.

### 8.2 Frontends

| Frontend | Stack | Purpose |
|---|---|---|
| Studio (`apps/studio`) | React 19, Nivo 0.99 (charts), TypeScript | case authoring, run control, charts, planes of the flow; accessible to screen readers |
| Desktop and browser (`apps/gui`) | GPUI 0.3 with GPUI Kit 1.1, wgpu 31 | set-up by form and text, geometry before the run, 3-D views, processor network, comparison, reports; specified in `docs/gui/SPECS-GUI.md` |
| TUI (`olb-tui`) | Ratatui 0.30 | SSH sessions: run list, facts, residual, stop |

`olb serve --studio apps/studio/dist` serves Studio to a browser, on the same machine or through a tunnel. `--studio apps/gui/dist` serves the browser version of `apps/gui` instead.

**Nivo.** Nivo is adopted for dashboards (line, bar, heat map, scatter, parallel coordinates). It has had no release since May 2025; the server thins series to 2000 points, and Apache ECharts is the named fallback if Nivo becomes unmaintained.

### 8.3 Visualisation

| Need | Studio | `apps/gui`, desktop and browser |
|---|---|---|
| Planes | canvas | canvas, with probe |
| Volume, isosurfaces, streamlines | – | WGSL ray caster; geometry computed in `olb-view` |
| Geometry set-up | – | cells of the solver before the run, STL upload |
| Time series | Nivo | own plots, several runs |
| Hand-off | VTI/PVD and Zarr for ParaView | same; opens VTI |

One renderer in Rust serves both targets, so vtk.js and an egui viewer are no longer planned. Buffers of a solver on the GPU are not shared yet; that belongs to the GPU track.

Field transport to the browser: the server keeps one thinned copy of the flow per run and sends single planes of it as `f32`. Studio paints them on a canvas. `apps/gui` takes the whole thinned copy (`/frame`) and cuts planes itself. Full-resolution data stays in the VTI files.

---

## 9. Domain packs

### 9.1 Healthcare (`olb-bio`)

| Capability | Basis in OpenLB `[S]` | New in openlb-rs |
|---|---|---|
| Vessel and airway geometry | STL voxelisation (`aorta3d.stl`, `aneurysm3d.stl`) | DICOM and NIfTI segmentation masks mapped directly to material numbers (`dicom-rs`, `nifti-rs`) |
| Blood rheology | `CarreauYasuda`, `Casson`, power-law dynamics | parameter sets with units and provenance |
| Hemodynamic indices | wall shear stress functors | TAWSS, OSI, relative residence time functors |
| Boundary conditions | velocity, pressure, convective | Womersley inflow, three-element Windkessel outlets |
| Device flows | `nozzle3d` (generic turbulent nozzle), `centrifugalPump3d` | FDA benchmark nozzle case (new geometry, not in upstream), hemolysis index post-processing |
| Respiratory transport | `bifurcation3d` particle deposition | regional deposition fractions by particle size |
| Credibility | — | ASME V&V 40 evidence bundle: provenance, mesh convergence, oracle comparison, uncertainty (from `uq`) |

Patient data never leaves the machine: language models run locally in Smiley Core, and the agent policy forbids network egress of case data.

### 9.2 Beauty and cosmetics (`olb-cosmo`)

| Capability | Basis in OpenLB `[S]` | New in openlb-rs |
|---|---|---|
| Creams and gels (shear-thinning, yield stress) | power-law dynamics with `YIELD_STRESS` field (Herschel–Bulkley), Carreau–Yasuda | rheometer-curve fitting to model parameters |
| Emulsification, droplet break-up | `binaryShearFlow2d`, `fourRollMill2d`, free-energy and Shan–Chen models | droplet size distribution functor |
| Mixing vessels | `rotor3d`, `centrifugalPump3d`, FSI porous elements | mixing-time and power-number reports |
| Microfluidic encapsulation | `microFluidics2d` (ternary free energy) | — |
| Skin permeation | advection–diffusion lattices, adsorption | brick-and-mortar stratum corneum generator, flux and lag-time functors |
| Sprays and deposition | `dropletSplashing2d/3d`, free surface, sub-grid particles | deposition maps on scanned surfaces |
| Wetting of hair and fibres | `contactAngle2d/3d`, `youngLaplace` | fibre-array geometry generator |
| Foams | `airBubbleCoalescence3d`, `risingBubble` | — |

Each pack ships cases, parameter libraries, functors and report templates; it adds no kernels outside `olb-dynamics`.

---

## 10. Adopted components

**In use** (everything else in the table below is planned):

| Crate | Version | Licence | Role |
|---|---|---|---|
| rayon | 1.12 | MIT/Apache-2.0 | block parallelism (`olb-lattice`), particles (`olb-particles`) |
| serde | 1.0 | MIT/Apache-2.0 | case files (`olb-case`) |
| toml | 1.2 | MIT/Apache-2.0 | case files (`olb-case`), and their copies with other inputs (`olb-uq`) |
| thiserror | 2.0 | MIT/Apache-2.0 | error types |
| clap | 4.6 | MIT/Apache-2.0 | command line (`olb-cli`) |
| axum | 0.8 | MIT | HTTP and WebSocket (`olb-serve`) |
| tokio | 1.55 | MIT | runtime of axum |
| tokio-util | 0.7 | MIT | files as a stream of pieces |
| serde_json | 1.0 | MIT/Apache-2.0 | control plane, agent messages, manifests, model files |
| sha2 | 0.10 | MIT/Apache-2.0 | checksums of data sets and runs (`olb-data`) |
| ratatui | 0.30 | MIT | terminal frontend (`olb-tui`) |
| naga | 31.0 | MIT/Apache-2.0 | validates shaders; tests of `olb-codegen` only |
| jax, jaxlib (Python) | 0.4.30 | Apache-2.0 | runs the tensor program with XLA in the CI job `tensor` only |
| mpi (rsmpi) | 0.8 | MIT/Apache-2.0 | MPI (`olb-comm`), only with the feature `mpi` |
| rustix | 1.1 | Apache-2.0 WITH LLVM-exception, Apache-2.0 or MIT | memory mapping (`olb-vmem`); processor time in the benchmark |

Studio (`apps/studio`, built with npm, no part of the Rust build): react 19.3 (MIT), @nivo/line 0.99 (MIT); to build it, vite 8.4 (MIT), @vitejs/plugin-react 6.4 (MIT) and typescript 7.1 (Apache-2.0).

The frontend `apps/gui` has its own lock file, licence check and list of dependencies (`docs/gui/SPECS-GUI.md` §10).

Versions observed on 2026-12-20. "Vendored" means a shallow clone exists in `vendors/` for reference.

| Area | Component | Version | Licence | Role | Vendored |
|---|---|---|---|---|---|
| Threads | rayon | 1.12 | MIT/Apache-2.0 | block parallelism | |
| SIMD | pulp | 0.22 | MIT | not adopted: 300 lines over `core::arch` suffice | ✓ |
| GPU portable | wgpu, naga | 31.0 | MIT/Apache-2.0 | portable backend | ✓ |
| GPU CUDA | cudarc | 0.19 | MIT/Apache-2.0 | driver and NVRTC bindings | ✓ |
| GPU DSL | CubeCL | 0.11 | MIT/Apache-2.0 | reference for branchy kernels | ✓ |
| GPU research | NVIDIA cuda-rust (cuda-oxide) | 0.5 | Apache-2.0 | watch item | ✓ |
| MPI | rsmpi (`mpi`) | 0.8 | MIT/Apache-2.0 | communicator | ✓ |
| Ring buffer | vmcircbuffer | 0.0.16 | Apache-2.0 | reference for `olb-vmem` | ✓ |
| Optimiser | egg | 0.11 | MIT | not adopted (F19) | ✓ |
| Arrays | hybrid-array, typenum | 0.4, 1.20 | MIT/Apache-2.0 | only if `Pops<R>` proves insufficient | |
| Geometry | parry3d, stl_io | 0.31, 0.11 | Apache-2.0, MIT | not adopted: reading STL and an exact inside test take 300 lines | |
| Medical imaging | dicom-rs, nifti-rs | 0.10, 0.18 | MIT/Apache-2.0 | DICOM import, planned. NIfTI-1 is read and written by `olb-io` | |
| I/O | vtkio, zarrs, hdf5-metno, arrow | 0.6, 0.23, 0.15, 60 | permissive | not adopted so far: `olb-io` writes VTI and uncompressed Zarr v3 itself | zarrs ✓ |
| Config | serde, quick-xml, clap, schemars | current | permissive | case files, CLI, schema | |
| Inference | ort; Smiley Core | 2.0-rc; 0.1 | MIT/Apache-2.0; Apache-2.0 | field and language models | smiley ✓ |
| ML framework | Burn | 0.22 | MIT/Apache-2.0 | native training, reference | ✓ |
| Agents | rmcp | 3.16 | Apache-2.0 | not adopted (Section 7.3) | ✓ |
| Server | axum, tokio | 0.8 | MIT | control plane | |
| Desktop | Tauri | 2.13 | MIT/Apache-2.0 | not adopted: GPUI serves desktop and browser | ✓ |
| Charts | Nivo | 0.99 | MIT | dashboards | ✓ |
| 3-D web | vtk.js | 38.2 | BSD-3-Clause | not adopted: `olb-render` | ✓ |
| TUI | Ratatui | 0.30 | MIT | terminal frontend | ✓ |
| Native UI | egui, eframe | 0.38 | MIT/Apache-2.0 | not adopted: `apps/gui` | ✓ |
| LBM references | waLBerla (GPL-3.0), XLB (Apache-2.0), Lettuce (MIT), STLBM (MIT), FieldCraft (Apache-2.0) | — | as stated | design references only | ✓ |

**Findings.** No Rust port, binding or extension of OpenLB exists. FluidX3D is not vendored: its licence forbids commercial use and is incompatible with the GPL, so its code must not be read into this project. FieldCraft is a recent Rust engineering application with an LBM solver and MCP support; it is a reference for application structure and has not been assessed for numerical quality.

**Licence.** openlb-rs is a derivative work of OpenLB (GPL-2.0-or-later). Several dependencies are Apache-2.0 only, which is compatible with GPL-3.0 but not GPL-2.0. **openlb-rs is therefore released under GPL-3.0-or-later**, which the upstream "or later" clause permits. Frontends and agents that communicate only through the control-plane protocols are separate programs. This is an engineering reading and needs legal sign-off before the first public release (open decision O1).

---

## 11. Porting strategy

### 11.1 Rules

| # | Rule |
|---|---|
| R1 | Port behaviour, not syntax: the unit of work is an instantiation reachable from an example |
| R2 | Walking skeleton first: every phase ends with a runnable, benchmarked system |
| R3 | Oracle before code: golden data exists before the model that must match it |
| R4 | Generate hot kernels; hand-write the rest |
| R5 | A foreign kernel may stand in for a missing Rust one, behind a trait, with an expiry issue |
| R6 | No requirement is closed on an `[E]` estimate |

### 11.2 Scope tiers

| Tier | Content |
|---|---|
| 0 Skeleton | D2Q9, D3Q19; f32, f64; BGK, TRT, Smagorinsky BGK, Guo forcing; bounce-back, periodic, local and interpolated velocity and pressure; indicators; single and multi-block shared memory; VTI; checkpoint; `poiseuille2d/3d`, `cavity2d/3d`, `cylinder2d`, `tgv3d` |
| 1 Production core | STL and mask voxelisation, load balancer, MPI, SIMD; MRT, HRR, Carreau–Yasuda, Casson, power-law, porous; D3Q27, D2Q5, D3Q7; advection–diffusion; `aorta3d`, `aneurysm3d`, `nozzle3d`, `venturi3d`, `bstep`; control plane, Studio, TUI; `olb-agent`; Zarr |
| 2 Breadth | CUDA native; Shan–Chen, free energy, free surface, particles, FSI, refinement, AD and optimisation, UQ; domain packs complete; `olb-ml` with guard |
| 3 Scale and long tail | HIP and SYCL through FFI, multi-node GPU scaling, remaining examples |
| 4 Research | StableHLO emitter, `cuda-oxide`, Smiley Core field plane |
| Non-goals | legacy post-processors and legacy particle framework; bit-identical checkpoints with OpenLB; re-implementing MPI or vendor runtimes |

### 11.3 Oracle infrastructure

| ID | Component | Purpose |
|---|---|---|
| O1 | Oracle builds (`xtask oracle`). Bitwise: SISD f64, GCC, `-DDISABLE_CSE -ffp-contract=off` (F1). Performance: upstream CSE kernels and `-march=native`. Later SIMD and CUDA | reference binaries |
| O2 | Record–replay: OpenLB operators instantiated on a logging cell; inputs, parameters and outputs dumped per instantiation | per-operator golden data |
| O3 | Lock-step dual run: both engines dump populations every *k* steps in canonical order; comparer reports the first divergent step, cell and population | localisation |
| O4 | Shim generator: `extern "C"` wrappers for listed instantiations | differential tests, FFI fallback |
| O5 | Reference vault: literature data with citations and checksums | physics acceptance independent of OpenLB |
| O6 | Variability study: OpenLB against itself across platforms, precisions and rank counts | calibrates tolerances |
| O7 | Coverage map: instantiations exercised by each example | port order |

### 11.4 AI-assisted workflow

`docs/agents.md` describes how this is set up in the repository: role definitions in `.claude/agents/`, repeatable procedures in `.claude/skills/`, and `cargo xtask gate` as the single definition of done.

| Role | Responsibility |
|---|---|
| Architect session | trait design, wave plans, IR, gate decisions |
| Implementer sessions (one crate each) | packet → tests → implementation → benchmark |
| Reviewer session (no authoring context) | `unsafe` audit, operation-order review against the oracle, test adequacy |
| Human maintainers | physics sign-off, `unsafe` approval, tolerance ownership, gate sign-off |

Per unit: packet (upstream source, O2 traces, contract) → tests first → implement against traits → O2 replay → O3 lock-step → cross-backend → benchmark → independent review → merge. Guard-rails: exhaustive orientation tables for boundaries; bitwise T1 tests so that "improved" operation order is caught; hold-out cases never shown to implementer sessions; `cargo deny` against invented dependencies.

---

## 12. Validation

### 12.1 Pipelines

| Group | Cases | Reference |
|---|---|---|
| P performance | P1 `cavity3dBenchmark` D3Q19 BGK f32/f64, 128³–512³ per device; P2 multi-block and multi-rank scaling; P3 collision sweep on `tgv3dBenchmark`; P4 sparse geometry (`aorta3d`) | OpenLB on the same machine; roofline (Prop. 9) |
| C correctness | C1 Poiseuille; C2 Womersley; C3 Taylor–Green; C4 cavity (Ghia); C5 cylinder (Schäfer–Turek); C6 backward step; C7 natural convection; C9 Young–Laplace, contact angle; C10 advection–diffusion; C11 Darcy; C13 boundary matrix; C14 cross-backend; C15 conservation and long-run drift | analytic, literature, OpenLB |
| H healthcare | H1 `aorta3d` flow split and wall shear stress; H2 `aneurysm3d`; H3 FDA benchmark nozzle profiles (new case); H4 Carreau–Yasuda and Casson Poiseuille against analytic profiles (`nonNewtonianPoiseuille3d`); H5 airway deposition (`bifurcation3d`); H6 mask-to-geometry round trip | OpenLB, published inter-laboratory data |
| B cosmetics | B1 Herschel–Bulkley pipe flow against analytic plug profile; B2 droplet deformation in shear against Taylor theory (`binaryShearFlow2d`); B3 contact angle; B4 stirred-vessel power number; B5 membrane diffusion lag time against analytic solution; B6 T-junction droplet size | analytic, literature, OpenLB |
| M models | M1 dataset regeneration bitwise; M2 rollout audit; M3 closure with guard; M4 gradient against finite differences; M5 warm start; M6 backend latency | — |
| A agents | A1 zero-shot case set-up; A2 failure recovery; A3 policy and injection; A4 reproduction from provenance; A5 closed-loop design | — |
| V visualisation | V1 256³ slice and isosurface at ≥ 30 fps (web); V2 streamlines on `aorta3d`; V3 wall-shear-stress surface; V4 native zero-copy view of a running case | — |

### 12.2 Tolerance classes

| Class | Quantity | Tolerance |
|---|---|---|
| T0 | Combinatorial data: decomposition, material numbers, halo index maps | exact |
| T1 | Populations and statistics after 1–100 steps, scalar CPU f64, exact optimiser mode, no FMA contraction, `Order::Upstream` | bitwise against OpenLB SISD |
| T1′ | Same, other backends or fast mode | ≤ 1e-5 (f32), ≤ 1e-12 (f64), relative to the largest population of the cell: stored deviations from equilibrium may cancel to almost nothing |
| T2 | Macroscopic fields in laminar cases | relative L2 ≤ 1e-6 (f64), ≤ 1e-3 (f32) |
| T3 | Experimental order of convergence | within ±0.1 of OpenLB |
| T4 | Statistical quantities | within the oracle's own spread (O6) |
| T5 | Conservation | drift ≤ OpenLB + 10 % |
| T6 | Gradients | relative ≤ 1e-6 against central differences (f64) |

Tolerances T1′–T5 are proposals `[E]` until O6 has measured the oracle's own variability; a tolerance is never set tighter than that spread.

### 12.3 Continuous integration

| Job | Runs | Needs OpenLB |
|---|---|---|
| gate | on Linux (x86-64) and macOS (ARM): format, layers, lints, unit, golden, lock-step and property tests; physics tests in release mode | no: golden data is committed under `tests/golden/` |
| miri | `olb-vmem` and `olb-field` under Miri, on ordinary memory: Miri cannot map files twice | no |
| oracle | fetches the pinned commit, runs the proofs, rebuilds the oracle with GCC, records again and compares with the committed files | yes |

---

## 13. Roadmap and gates

Phases are ordered by dependency and closed by gates, not by dates. The week estimates of v1.0 had no measured basis and were removed. Every gate criterion is a command or a test that passes or fails.

### 13.1 Overview

| Phase | Scope | Exit gate | State |
|---|---|---|---|
| 0 Foundations | workspace, CI, oracle, `olb-core`, `olb-descriptor`, `olb-cell`, `olb-dynamics` | **G0**, below | **implemented** |
| 1 Skeleton | `olb-field`, `olb-geometry`, `olb-lattice`, `olb-boundary`, `olb-functors`, `olb-io`, `olb-case`, `olb-cli`; shared-memory blocks | **G1**, below | **implemented** |
| 2 Kernels | `olb-codegen` (exact, then fast), SIMD, `olb-vmem`, load balancer; Bouzidi walls and force evaluation | **G2**, below | **implemented** |
| 3 Control plane | `olb-serve`, `olb-agent`, `olb-tui`, Studio; WGSL emitter validated without a GPU | **G3**, below | **implemented** |
| 4 Production core | generalised Newtonian fluids, advection–diffusion and heat, STL and mask geometry, MPI, first `olb-bio` and `olb-cosmo` cases, Zarr | **G4**, below | **implemented** |
| 5 Intelligence | `olb-ad`, `olb-data`, `olb-ml` with guard, `olb-opt`, Smiley Core language plane | **G5**, below | **implemented** |
| 6 Breadth | multiphase, free surface, particles, FSI, refinement, uncertainty; packs complete | **G6**, below | in progress |
| 7 Scale | cases on several processes, multi-node scaling | **G7**, Section 13.10; scaling within 5 % of OpenLB needs a cluster | software implemented, scaling **not verified** |
| 8 Research | StableHLO emitter, Smiley Core field plane | per item, Section 13.11 | emitter implemented, not run on a TPU; field plane open (O2) |
| GPU track | wgpu backend, CUDA native, HIP and SYCL through FFI, native viewer | T1′ across backends; ≥ 0.8× OpenLB CUDA f32 through wgpu, ≥ 0.95× native; needs hardware (O4) | deferred |

The project has no GPU for development at present (O4), so the CPU comes first. The GPU work is a track of its own that can start after any phase, and nothing in Phases 4 to 6 may depend on it. **Everything in the GPU track is unverified until it has run on a device**; a shader that validates is not a backend that works.

A gate that fails triggers its pre-agreed alternative (Section 14), not a schedule slip.

### 13.2 Gate G0

| Criterion | Evidence |
|---|---|
| Descriptor tables equal the oracle on all 7 lattices; moments exact to the claimed order at compile time | `olb-descriptor`: `tests/golden.rs`, `const` assertions |
| 7 collision models and full-way bounce-back bitwise equal to OpenLB on D2Q9, D3Q15, D3Q19, D3Q27 (T1) | `olb-dynamics`: `tests/golden.rs` |
| Exact conservation and exact force in rational arithmetic; every kernel traceable without branches | `olb-dynamics`: `tests/properties.rs` |
| Unit converter equal to the oracle; mixed units do not compile | `olb-core`: `tests/golden.rs`, compile-fail doctests |
| 13/13 design checks | `cargo xtask proofs` |
| Golden data can be regenerated from the pinned commit | `cargo xtask oracle verify` |

### 13.3 Gate G1

| Criterion | Evidence |
|---|---|
| Whole time steps bitwise equal to OpenLB, populations and statistics, for 38 set-ups. D2Q9 and D3Q19, 18 each: walls, corners, edges, inflow, outflow, periodic, forced. D3Q27, 2: periodic and a closed box with local walls (T1) | `olb-boundary`: `tests/lockstep.rs` |
| Material operations and discrete normals equal to the oracle in 2-D and 3-D (T0) | `olb-geometry`: `tests/golden.rs` |
| Result independent of block layout; restart equals the uninterrupted run (bitwise) | `olb-boundary`, `olb-io`, `olb-case` tests |
| C1 Poiseuille: TRT exact on any grid, BGK and open channel of second order | `olb-case`: `tests/physics.rs` |
| C3 Taylor–Green: second order for BGK, TRT, RLB in 2-D and BGK in 3-D | same |
| C4 cavity at Re = 100 against Ghia et al.: relative L2 error below 2 % at 64 cells | same |
| P1 measured next to OpenLB (no target in this phase) | `cargo xtask bench P1`, `docs/benchmarks.md` |

### 13.4 Gate G2

| Criterion | Evidence |
|---|---|
| P1 ≥ 0.95× OpenLB SIMD on the same machine, f32 and f64 | `cargo xtask bench P1 0 64 128`, `docs/benchmarks.md` |
| T1 still bitwise, now with the generated SIMD kernels | `olb-boundary`: `tests/lockstep.rs`; `olb-kernels`, `olb-platform-simd` tests |
| Fast kernels are the same formulas: equal in rational arithmetic, T1′ in floating point; at most as many operations as upstream's generated kernels | `olb-dynamics`: `tests/properties.rs`; `olb-kernels`: `tests/kernels.rs`; `docs/benchmarks.md` |
| Curved walls, resting and moving, and the force on the body bitwise equal to OpenLB on D2Q9 and D3Q19 | `olb-boundary`: `tests/bouzidi.rs` |
| C5 steady cylinder at Re = 20 on 10 cells per diameter: drag within 2.5 %, lift within 0.001 of the reference | `olb-case`: `tests/physics.rs` |
| C5 vortex shedding at Re = 100: Strouhal number within 2 %, largest drag within 3 %, largest lift within 6 % | same |
| C6 backward-facing step at Re = 200: reattachment within 5 % | same |
| P10 load balancer within Graham's bound; drag independent of the blocks | `olb-geometry`: `balance.rs`; `olb-case` |

Two of the four instruction sets have run: AVX2 on the reference machine and NEON in CI. The machine that measured P1 was not idle (see `docs/benchmarks.md`).

### 13.5 Gate G3

| Criterion | Evidence |
|---|---|
| A run started over the network has the bits of `olb run`; stop, continue and restart work | `olb-serve`: `tests/server.rs` |
| A1 with a scripted agent: it finds a case, changes it, checks it, compares grids, runs two of them and sees second-order convergence, using nothing but the tools | `olb-agent`: `tests/agent.rs` |
| A3 paths, unknown tools and arguments, and runs over budget are refused and logged | same |
| The end of the server saves every run; two servers can share a directory | `olb-serve`: `tests/server.rs` |
| Requests from foreign web pages are refused | `olb-serve`: `src/http.rs` |
| Every model on every lattice has a valid shader; interpreted on the CPU, its statements read the right populations, give the numbers of the kernel and write them back | `olb-codegen`: `tests/wgsl.rs` |
| V1 plane of a 256³ flow at ≥ 30 per second | `docs/benchmarks.md` |
| P1 as in G2 | `cargo xtask bench P1` |

**Open.** A1 with a real language model has not been tried. V1 covers planes; isosurfaces are in `apps/gui`.

### 13.6 Gate G4

| Criterion | Evidence |
|---|---|
| Four viscosity laws on D2Q9, D3Q19 and D3Q27, with and without a force, and three transport models equal OpenLB: T1, and within rounding where the power function of the system differs | `olb-dynamics`: `tests/rheology.rs`; `olb-couplings`: `tests/golden.rs` |
| Walls of fixed temperature and a coupled heated cavity: T1 in lock-step with OpenLB, 2-D and 3-D | `olb-couplings`: `tests/golden.rs` |
| Outflow of heat (zero gradient): the fluid T1 in lock-step with OpenLB over 20 steps in 3-D, the same on 2 and 8 blocks (F47) | same, `outflow_of_heat` |
| Heat with openings in case files: an opening with a velocity carries a `temperature`, any other lets the heat leave. `cases/heated_channel2d.toml`: warm fluid between cooler plates loses its excess as exp(−b x) with b H = 0.2968 between 4 H and 7 H and the same within 1 % in the last plate distance before the outflow (exact 0.29891 at Pe = 50; the density falls by 0.5 % along the channel) | `olb-case`: `tests/fluids.rs`, `heat_leaves_through_an_opening` |
| H4 Casson and Carreau–Yasuda blood between plates against the integrated profile: L2 error below 2 % on 40 cells, falling with the grid | `olb-case`: `tests/fluids.rs` |
| H6 a NIfTI mask written, read and used as a vessel: every fluid cell is a voxel and the other way round | same |
| B1 Herschel–Bulkley cream in a pipe with curved walls against the plug profile: below 2 % | same |
| C7 heated cavity at Ra = 10⁴, Pr = 0.71: both velocity peaks and the Nusselt number within 1 % of de Vahl Davis | same |
| B5 lag time of a membrane against `L²/(6D)`, second order | `olb-cosmo` |
| C2 pulsating flow against Womersley's solution, second order | `olb-bio`: `tests/pulse.rs` |
| C10 a drifting and decaying wave, second order, three models, 2-D and 3-D | `olb-couplings`: `tests/golden.rs` |
| Processes do not change the bits | threads: `olb-couplings`: `tests/distributed.rs`; MPI: the job `mpi` in CI, `cargo xtask bench P2` |
| P2 on one machine next to OpenLB | `docs/benchmarks.md` |

**Open.** Heat cannot be combined with curved obstacles or vessels yet; other obstacles are insulated (`heat_around_an_insulated_block`). H1 to H3, DICOM and Windkessel outlets are part of Phase 6 (Section 13.8).

### 13.7 Gate G5

| Criterion | Evidence |
|---|---|
| M1 a data set has the same bits when it is made again; a changed file is found | `olb-data`: `tests/dataset.rs` |
| M2 the solver judges a prediction: a cavity that the model has not seen, velocity off by less than 5 % (measured: 0.02 %) | `olb-ml`: `tests/guard.rs` |
| M3 a learned eddy viscosity gives the flow of its teacher within 1 % (measured: 0.06 %); with broken weights the classical model answers in every cell | same |
| M4 gradients: forward, backward and by finite differences agree, for BGK, TRT and Smagorinsky; force and viscosity recovered from a flow | `olb-ad`: `tests/gradients.rs`; `olb-opt`: `tests/inverse.rs` |
| M5 a run that starts from a prediction ends where the one from rest ends, in less than two thirds of the steps (measured, with the steps of the trial: 1680 instead of 2700; a driven channel from its own end: 720 and 432 instead of 7776 between bounce-back and interpolated walls); a nonsensical prediction leaves the result bitwise unchanged | `olb-ml`: `tests/guard.rs` |
| M6 latency measured: 0.29 s for 96³ cells from 8 shapes on the busy reference machine; closure F34 | same, `-- --ignored` |
| Prop. 16: density, momentum and sign of the populations after the projection | `olb-dynamics`: `src/admissible.rs` |
| A2 a scripted model reads why its run failed, changes the case and comes to a result | `olb-agent`: `tests/agent.rs` |
| A4 a run repeated from its record has the same bits | same |

**Open.** No real language model has used `olb ask`: none was running on the reference machine. All flows of the tests are two-dimensional and steady. The closure has learned from the Smagorinsky model and not from resolved turbulence, so it shows the mechanism and no gain. The adjoint knows no openings or curved walls. `Flow` and `Frame` carry whole fields as plain numbers in SI units; the unit types of D15 cover single quantities only.

### 13.8 Gate G6

| Criterion | State | Evidence |
|---|---|---|
| Shan–Chen with two potentials and the free-energy model of two fluids equal OpenLB bitwise over 20 steps, 2-D and 3-D, on any blocks (T1; the potential of 1994 to rounding, F43) | done | `olb-couplings`: `tests/phases.rs` |
| C9 pressure in a droplet within 3 % of Young and Laplace; densities of liquid and vapour within 2 % of Maxwell's rule near the critical point | done | `olb-couplings`: `tests/droplets.rs` |
| C9, B3 contact angles from 45° to 120° within 4° | done | same |
| B2 a droplet in slow shear against Taylor's theory | done | same |
| Porous and moving solids (homogenised method) equal OpenLB bitwise, 2-D and 3-D (T1) | done | `olb-couplings`: `tests/porous.rs` |
| C11 Darcy's law to nine digits for three viscosities | done | `olb-couplings`: `tests/bodies.rs` |
| Rigid bodies: torque of a turning disc within 4 %, velocity of a sinking disc within 5 % of the exact solutions (measured: 2.2 % and 2.0 %) | done | same |
| Paths of small particles equal OpenLB bitwise (T1); settling velocities; H5 in its simplest form, deposition in a channel within 0.01 of the exact share | done | `olb-particles`: `tests/particles.rs` |
| Polynomial chaos equals OpenLB to rounding (T2); mean and deviation of a decaying vortex with uncertain viscosity within 1 % | done | `olb-uq`: `tests/chaos.rs` |
| Refinement: finer grids in parts of the domain | done, one process | T1: `boxes_in_lock_step` (D2Q9, D3Q19, 20 steps, one and two blocks); a channel with three grids is within 0.11 % (F39) |
| Refinement in case files: `[refine]` names a box that gets a grid twice as fine, built from the same description; forces are measured on the finer grid, pictures show both grids as one, and the finer grid is written to a file of its own. A channel flow passes the box within 1 % of the peak velocity. The cylinder of Schäfer and Turek with 10 cells per diameter has a drag coefficient of 5.669, with a finer grid around it 5.624, with 20 cells everywhere 5.616 (reference 5.580); the lift coefficient, 0.0102, 0.0076 and 0.0105 (reference 0.0106), does not gain | done with limits: one box and one level, two cells away from walls, obstacles and the ends of the domain; one process; no heat, liquid, rheology, vessel, series or restart | `olb-case`: `tests/refine.rs` |
| Free surface equals OpenLB bitwise without surface tension, 400 steps in 2-D and 200 in 3-D (T1); with openlb-rs's own surface tension the pressure in a drop is within 0.6 % (2-D) and 4 % (3-D) of Laplace, and a standing wave within 2 % of the exact frequency | done, one process | `olb-couplings`: `tests/surface.rs` (F40 to F42) |
| Free surface in case files: the section `[liquid]` gives a level, a wave on it and boxes of liquid; pictures and the written file carry the share of liquid per cell. A collapsing column keeps its liquid within 0.1 % and has the same bits on one and three blocks; the standing wave of `cases/sloshing2d.toml` is within 3 % of the frequency of small waves (measured: 21.09 against 21.50 rad/s) | done, one process; walls and obstacles that bounce back only; no openings, no heat, no restart from a checkpoint | `olb-case`: `tests/liquid.rs` |
| Particles in case files: `[particles]` gives a number, a radius, a density, a start box and a release time; `physics.gravity` pulls them. The report counts those on walls and those that left through each opening, and a table holds every particle. In `cases/deposition2d.toml` one half of 2000 particles must reach the floor of a channel: 988 do | done, one process; not with rheology, a liquid or a finer grid; obstacles and vessels count from half a cell before their cells | `olb-case`: `tests/particles.rs` |
| Rigid bodies in case files: `[[body]]` is a sphere or a box that is free (with a density) or driven (with a velocity or a spin); the report holds place, velocity, spin, force and torque, a table the path. The disc of `cases/sinking_disc2d.toml` reaches the velocity of Faxén's drag within 5 %, and the force of the fluid equals its weight within 1 % | done; with BGK only, without acceleration, heat, rheology or openings for the bodies to leave through; no restart | `olb-case`: `tests/bodies.rs` |
| Two fluids in case files: `[fluids]` gives the surface tension in N/m, the contact angle, and drops and boxes of the second fluid (free-energy model). Pictures and files show the share of the second fluid and the pressure of the model. In `cases/drop2d.toml` the pressure in a drop is 2.8 % above Young and Laplace, and the amount of the second fluid stays to 12 digits | done, one process; closed or periodic domains, walls that bounce back, equal densities and viscosities; the pseudopotential model of Shan and Chen stays in the library | `olb-case`: `tests/phases.rs` |
| Uncertain inputs in case files: `[uncertainty]` names numbers of the file with a uniform or a normal distribution; `olb uq` runs the case at the points of the Gauss rule and prints mean, deviation and the share of every input for forces, the reattachment length, the fate of particles, the share of a second fluid and the bodies. With a gravity known within a fifth, the share of particles on the floor has a mean of 0.494 and a deviation of 0.0378 (exact: 0.500 and 0.0386) | done; cases without geometry files; the runs follow each other | `olb-uq`: `tests/study.rs` |
| Wall shear stress of a vessel in the report of a case (mean and largest value, Pa) | done, one process. On the aorta of H1 with walls that bounce back the flow agrees with OpenLB within 3 %, but the mean is 1.06 Pa against OpenLB's 0.68 Pa and the largest value 5.98 against 4.23 Pa. The measures differ: upstream takes the stress of the fluid cell beside a wall cell (first order), `WallShear` extrapolates to the wall and is within a few percent of the exact value in a voxelised pipe. Measured upstream's way (`WallShear::beside`, `wall_shear_beside` in the report: per wall cell, in the fluid cell along its discrete normal) openlb-rs gives 0.774 and 4.54 Pa, so three quarters of the difference in the mean is the measure. The remaining 13 % is **not separated**: upstream takes the normals from the surface file, openlb-rs from the cells, and the flows differ by up to 3 % | `olb-case`: `tests/vessels.rs` |
| H3 the FDA's nozzle at a throat Reynolds number of 500: peak velocity at the sudden expansion within 4 % of a published simulation (measured: 0.757 against 0.76 m/s), flow rate within 3.5 % in nine sections (measured: 2.8 %) | done against the simulation; the FDA's measurements are not compared yet | `olb-case`: `tests/vessels.rs`, `cases/nozzle3d.toml` |
| B4 power number of a two-blade paddle in a tank without baffles within 15 % of Nagata's correlation (measured: 10 % and 12 % below it) | done | `olb-couplings`: `tests/bodies.rs` |
| H1 aorta of OpenLB's example on the same grid spacing after 0.5 s: flow through three sections within 3 %, share of each branch within 5 % of the inflow with curved walls and within 1.5 % with walls that bounce back | done. With curved walls 50 % of the blood takes the first branch and 46 % in OpenLB. The reason is OpenLB's wall after Bouzidi on this grid, where a branch is nine cells wide: with walls that bounce back OpenLB has 50.3 % and openlb-rs 50.1 %, with pressures at the fork of 936 and 949 Pa, and on a grid twice as fine OpenLB with Bouzidi has 50.5 % and openlb-rs 50.2 % (F45; these two runs were made once and are not a test). The wall shear stress is not compared | `olb-case`: `tests/vessels.rs`, `cases/aorta/aorta3d.toml`; needs `vendors/openlb` for the surface |
| B6 drops at a T-junction in two dimensions, capillary number 0.01: area of a drop within 12 % of Garstecki's 1 + Qd/Qc widths squared at flow ratios of 0.25 and 0.5 (measured: 1.17 against 1.25, and 1.66 and 1.63 against 1.5), one drop like the next within 3 % | done with a limit: a drop holds 85 % of what came in during its period, the rest dissolves in the main stream (F44); no comparison in three dimensions | `olb-couplings`: `tests/junction.rs` |
| H2 aneurysm, H5 in an airway | open | their vessels end in planes that are not normal to an axis, which an opening of a case cannot follow |

**Open.** Bodies do not touch each other or walls. Two fluids in a case have no openings yet (the library has them, F44). Refinement, the free surface and the openings for two fluids need a lattice in one process. Particles do not act on the flow.

### 13.9 GPU track

| Packet | Content | Done when |
|---|---|---|
| G.1 Device seam | `Platform` trait: column storage, collision, halo exchange, operators; the CPU path moves behind it | gate G2 still passes, P1 unchanged within 2 % |
| G.2 `olb-platform-wgpu` | buffers and offsets as `olb_codegen::wgsl` expects them, streaming, bounce-back, local and Bouzidi walls | cross-backend lock-step T1′ on the set-ups of G1; C1, C4, C5 pass on the GPU |
| G.3 GPU benchmark | P1 against OpenLB CUDA f32 on one NVIDIA device; Apple and AMD for information | throughput, or the measured gap and a decision on native CUDA |
| G.4 Native CUDA | CUDA C as a further `Dialect` of the emitter, `olb-platform-cuda` | ≥ 0.95× OpenLB CUDA |

What the CPU code already provides for this track:

- A collision model is written once. `olb-codegen` turns it into any language that `Dialect` knows; a new one is a printer of about ten expressions.
- Kernels have no data-dependent branches, and populations are cyclic columns with one offset each. Streaming on a device is therefore a change of `Q` integers in the uniform block.
- `SuperLattice` is not generic over the collision model and calls it once per row (F14). The seam is one public trait, `BulkKernel`: a device backend implements it, or a user a model of their own.
- Boundary operators declare what they read, which is what a device needs for its halo exchange.
- Frontends see the solver only through the control plane.

### 13.10 Gate G7

| Criterion | State | Evidence |
|---|---|---|
| A checkpoint, the force on a wall and moving bodies have the same bits on 1 to 4 processes and any blocks | done | `olb-couplings`: `tests/distributed.rs`, with threads in the place of processes |
| A case gives the same report and the same files (image, series, checkpoint) on 1, 2 and 3 processes, also after a restart | done with threads in the place of processes; with MPI, CI compares the image and the checkpoint of one case without a restart | `olb-case`: `tests/processes.rs`; the job `mpi` |
| The exchange moves rows of numbers instead of single ones | done | `olb-lattice`: `runs_keep_every_value`; its rates are not in `docs/benchmarks.md` yet |
| P2 from one to many nodes, weak and strong, within 5 % of OpenLB | **not verified**: no cluster (O4) | |

How several processes share a case: all of them read it and build the same geometry; every process holds the blocks whose middle falls into its share of the cells. Process 0 gathers the fields to measure, to write and to show them, so it needs memory for one copy of the density and the velocity of the whole grid, and for one of the populations when it writes a checkpoint. On a restart every process reads the whole checkpoint into memory. That is a limit for grids that do not fit into one node. The observer is asked to stop once per interval instead of before every step. A process that fails or panics ends all others (CI checks a failing output, a missing file and a different case). The number of blocks is that of process 0. Blocks are halved until there are enough, so a number of processes that is not a power of two gets unequal shares.

**Open.** Communication and computation do not overlap. Files are written by one process. `olb-serve` starts runs in its own process only.

### 13.11 Phase 8

| Item | State | Evidence |
|---|---|---|
| StableHLO emitter for every collision model | done: BGK, TRT, RLB, Smagorinsky, BGK with constant mean density, and BGK, TRT and Smagorinsky with a force are compared with the solver over 20 steps (T1). The mean density of the last step is an argument, which the caller has to compute. `Guo<Trt>`, which exists only for replays of upstream (F11), has no test; **not verified** on a TPU | `olb-lattice`: `tests/stablehlo.rs`; the CI job `tensor` with XLA on a CPU |
| Smiley Core field plane | open: no model needs it yet (O2) | |
| `cuda-oxide` | open: belongs to the GPU track | |

### 13.12 Graphical frontend

`apps/gui` is developed in phases of its own, U0 to U6. `docs/gui/SPECS-GUI.md` §9 has their gates and §13 the evidence for each requirement; `cargo xtask gate-gui` checks it.

---

## 14. Risks

| ID | Risk | Likelihood | Impact | Mitigation and alternative |
|---|---|---|---|---|
| R1 | wgpu compute throughput below target (bounds checks, no virtual-memory ring) | Medium | High | measured first in the GPU track (packet G.3); CUDA native pulled forward; FFI to OpenLB CUDA as fallback |
| R2 | Numerical drift introduced during AI-assisted translation | Medium | Very high | T1 bitwise tests, lock-step, hold-out cases, independent review |
| R3 | Monomorphisation compile time | High | Medium | occurred in Phase 1 (F14); solved by one virtual call per row of cells. With all kernels a release build of `olb` takes about three minutes on four busy cores |
| R4 | Smiley Core field plane not available | Medium | Medium | field models run in `olb-ml` without another engine; ONNX or Smiley Core only on measured need |
| R5 | No Rust path to HIP, SYCL, TPU | Certain | Medium | FFI for HIP and SYCL; TPU limited to served inference |
| R6 | Licence: GPL-3.0-or-later decision, medical and cosmetic data confidentiality | Low | High | legal review (O1); local-only inference; policy engine |
| R7 | Upstream changes during the port | Certain | Medium | pin `11b5b76e`; quarterly re-base of the oracle |
| R8 | Nivo maintenance | Medium | Low | chart components wrapped; ECharts fallback |
| R9 | Regulatory misuse of results (clinical decisions) | Low | Very high | research-use statement; V&V 40 evidence bundle; no clinical claims |
| R11 | Upstream defects are copied with the bitwise tests (F11) | Medium | High | physics tests that do not use OpenLB; exact conservation tests; both variants kept and named |
| R10 | Scope (138 examples) | High | Medium | tiers; parity tracker; examples as backlog |

## 15. Open decisions

| ID | Decision | Recommendation | Owner |
|---|---|---|---|
| O1 | Licence of openlb-rs | GPL-3.0-or-later; the repository carries this licence, the legal sign-off is still open | Legal |
| O2 | Field plane: Smiley Core, `ort`, or neither | neither for now: the first model needs no engine; decide when a model with a field as input is wanted | Maintainers |
| O3 | CUDA native before or after the control plane | after, unless G3 fails | Architect |
| O4 | Hardware for the GPU track and gate G7 | reserve one NVIDIA node early; G7 is conditional on access | Management |
| O6 | Report F11 (forced TRT) to the OpenLB developers | yes, with the rational-arithmetic proof | Maintainers |
| O7 | Report F17 (distance to circle and sphere) to the OpenLB developers | yes | Maintainers |
| O5 | Regulatory positioning of `olb-bio` | research use only until a quality system exists | Management |
