# CLAUDE.md — openlb-rs

openlb-rs is a Rust port of the OpenLB lattice Boltzmann framework, maintained by the Gaussian R&D Team. `SPECS.md` is the contract. `paper/openlb-rs.pdf` explains why each decision was taken and proves the propositions behind it. Read the relevant section of `SPECS.md` before changing a crate.

## Repository map

| Path | Content | Rule |
|---|---|---|
| `SPECS.md` | technical specification v1.2 | change it in the same commit as any behaviour it describes |
| `crates/olb-*` | the workspace (layers L0–L5, `SPECS.md` §4) | a crate depends only on its own layer or below |
| `xtask/`, `oracle/` | automation; C++ programs that record golden data from OpenLB | recorders use unmodified OpenLB |
| `docs/` | agent strategy, benchmarks | every number names its command |
| `apps/gui` | graphical frontend in Rust for desktop and browser: `olb-view`, `olb-render`, `olb-gui` | a workspace of its own; contract is `docs/gui/SPECS-GUI.md`; run `cargo xtask gate-gui` before a commit |
| `apps/studio` | web frontend: React + Nivo; `npm ci && npm run build` | talks to `olb-serve` only; holds no simulation state |
| `cases/` | ported examples and domain cases | one case per upstream example, same name |
| `proofs/` | machine checks of the design propositions | must pass in CI |
| `paper/` | LaTeX report | build with `tectonic` |
| `vendors/` | read-only reference clones | never edit, never add as a build dependency, never commit |

`vendors/openlb` is pinned at commit `11b5b76e` (version `1.9r0`). It is the numerical oracle.

## Commands

```bash
cargo xtask gate --quick         # format, layers, clippy, all tests: run before every commit
cargo xtask gate                 # plus physics tests, proofs and oracle comparison (needs vendors/openlb and GCC)
cargo xtask oracle record <f>    # record golden data for units that contain <f>
cargo xtask oracle verify        # record again and compare with tests/golden
cargo xtask bench P1             # A/B benchmark against OpenLB
cargo xtask bench P2             # the same on 1, 2 and 4 MPI processes (needs MPI)
cargo run --release --bin olb -- run cases/cavity2d.toml
cargo run --release --bin olb -- serve --studio apps/studio/dist
cargo xtask gate-gui             # format, clippy, tests of apps/gui, its page in headless Chrome
cargo xtask web                  # build that page into apps/gui/dist
cargo xtask app                  # macOS app with its Dock icon, apps/gui/target/openlb-rs.app
cargo run --release --bin olb -- uq <case.toml>   # a case with a section [uncertainty]
cd paper && tectonic openlb-rs.tex
```

## Non-negotiable rules

1. **Oracle before code.** Do not implement a model, boundary or operator until its golden data from OpenLB exists under `tests/golden/`. Write the replay test first.
2. **Bitwise where promised.** Scalar CPU, f64, exact optimiser mode must match OpenLB SISD bitwise (tolerance class T1). If an operation order was changed and the test fails, restore the upstream order; do not loosen the tolerance.
3. **Populations are stored as `f_i − t_i`.** Density is `1 + Σ stored`. Every formula taken from the literature must be converted to this convention.
4. **No data-dependent branches in traceable kernels.** Use `Real::lt` and `Real::select`. A kernel that cannot be traced does not belong in `olb-dynamics`.
5. **`unsafe` only in** `olb-vmem`, `olb-platform-simd`, `olb-platform-cuda`, `olb-platform-ffi`. Every block carries a `// SAFETY:` comment that names the invariant. All other crates start with `#![forbid(unsafe_code)]`.
6. **Stable Rust only.** No `generic_const_exprs`, `portable_simd`, `autodiff`, `gpu_offload`.
7. **Lattice constants are exact.** Weights are rational pairs; never type a decimal weight.
8. **Units are types.** A bare `f64` must not cross a public API as a physical quantity.
9. **Port behaviour, not syntax.** Do not translate C++ files line by line and do not translate anything under `src/cse/`; those files are generated upstream and are regenerated here by `olb-codegen`.
10. **Do not read FluidX3D source into this project.** Its licence is incompatible. waLBerla and TCLB are GPL-3.0 and may be read; Palabos is AGPL and may not be copied.
11. **Dependencies.** Adding a crate requires a row in `SPECS.md` §10 with version, licence and role. Check that it exists on crates.io before using it.
12. **No performance claim without a measurement** made by `xtask bench` on named hardware, next to the OpenLB number from the same machine.

## How to port one unit

The skill `/port-unit` and the roles in `.claude/agents/` follow these steps; `docs/agents.md` explains the strategy.

1. Identify the instantiation, for example `BGKdynamics × D3Q19 × f64`, and the upstream files it reaches.
2. Add it to a recorder in `oracle/` and record (`cargo xtask oracle record <filter>`).
3. Write the replay test and one property test (conservation, symmetry or orientation table).
4. Implement against the traits in `olb-cell` and `olb-dynamics`.
5. Run the replay test, then the lock-step comparison on a small lattice, then the cross-backend comparison.
6. Benchmark against the oracle if the unit is on a hot path.
7. Add `// Upstream: src/…/file.h @ 11b5b76e` to the item's doc comment and keep the upstream copyright notice in the file header.

## Conventions

- Licence header: GPL-3.0-or-later, with the upstream OpenLB copyright lines preserved for ported code.
- Errors: `thiserror` types; libraries never call `process::exit` or panic on user input.
- Naming follows OpenLB where a concept is identical (`SuperLattice`, `BlockLattice`, `CuboidDecomposition`, material numbers) so that upstream documentation remains usable.
- Golden data is committed, so ordinary tests do not need OpenLB. Slow physics tests are marked `#[ignore = "physics"]` and run in the full gate.
- Commit messages state what was verified and how (test name, tolerance class).

## Current state

Phases 0 to 5 are implemented. Phases 6 and 7 are implemented except for what `SPECS.md` §13.8 and §13.10 list as open; nothing has run on a cluster. Phase 8 is begun (StableHLO output, §13.11; not run on a TPU). The graphical frontend (§13.12) has passed its phases U0 to U6; what is not verified is in `docs/gui/SPECS-GUI.md` §13. The CPU comes first: GPU work is a separate track (§13.9) that needs hardware, and nothing in it counts as done before it has run on a device. Before touching the time step or a boundary, read the findings in `SPECS.md` §3.1, above all F3 to F8 (exchange, operator order, initial state), F20 (inlining in SIMD code) and F11 (upstream's forced TRT is wrong; `Guo<Trt>` reproduces it, `ForcedTrt` is correct).

- `Order::Upstream` exists for bitwise comparison with OpenLB. Everything else uses `Order::Deterministic`.
- A new collision model needs its plain form in `collision.rs`, a fast form in `fast.rs` with the equality test in `tests/properties.rs`, and an entry in `for_each_model!` of `olb-codegen`. The kernels follow from that.
- Changes to `olb-platform-simd`, `olb-kernels` or the time loop: run `cargo xtask bench P1` before and after.
- The seam for a new backend or model is `BulkKernel` in `olb-platform-simd`. Upstream's mistakes in heat transport are F26 and F27; use `Transport::Trt`, and `Transport::UpstreamTrt` only for replays.
- A case that arrives as text (`Case::from_toml`) cannot open files; only `Case::from_file` can, and only below its own directory. Keep it so: the server and agents use the first.
- A prediction enters a run only through `Options::start` (projection, then trial); never write one into a lattice directly. Model files are safetensors and carry no code.
- `olb-serve` owns the runs. Studio, `olb-tui` and `olb-agent` are clients of it; a new function goes into the server first. An agent tool must never accept a path or a command.
- Models that need neighbours (two-phase flow) measure `ScalarField`s after the step and set forces; `ShanChen` and `FreeEnergy` in `olb-couplings` show the pattern. Bodies go in through `Bodies::apply` before the step, with the kernel `Homogenised`, whose "density" field is the porosity.
- Heat in case files is carried by the mass flux (`Boussinesq::apply_with_mass_flux`, F46); `apply` is upstream's form and only for replays. An operator that stands for something upstream does before streaming returns `at_start() == false` (F47).
- Do not make `SuperLattice` generic over the collision model again: compile time grows with every model (F14).

## Related systems

- **Smiley Core** (`vendors/smiley`): the local language-model inference engine with an OpenAI-compatible server on `127.0.0.1:8787`. openlb-rs uses it for agents. It does not run fluid field models yet; see `SPECS.md` §7.1.
- **OpenLB documentation**: `vendors/openlb/doc/content/*.qmd` (user guide) and one `.qmd` per example.
