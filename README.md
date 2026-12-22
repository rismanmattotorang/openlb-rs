<div align="center">

# openlb-rs

### Fluid simulation that proves what it computed.

A Rust lattice Boltzmann engine, checked bit by bit against [OpenLB](https://www.openlb.net),
the established open-source C++ framework.

[![ci](https://github.com/rismanmattotorang/openlb-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/rismanmattotorang/openlb-rs/actions/workflows/ci.yml)
![licence](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue)
![rust](https://img.shields.io/badge/rust-stable%201.100-orange)
![phase](https://img.shields.io/badge/phase-1%20of%208%20built-2ea44f)

[Quick start](#quick-start) · [Evidence](#evidence) · [How it works](#how-it-works) · [Roadmap](#roadmap) · [Specification](SPECS.md) · [Paper](paper/openlb-rs.pdf)

**A [Gaussian](https://gaussian.id) deep-tech project**

</div>

![Lid-driven cavity at Re = 100, computed with openlb-rs and compared with published data](docs/cavity.png)

<p align="center"><sub>Lid-driven cavity at Re = 100, computed by <code>olb run cases/cavity2d.toml</code>. Points: Ghia, Ghia and Shin (1982).</sub></p>

## The problem

Simulation decides how a stent is shaped, how a cream is mixed and how a building is ventilated. The software behind those decisions is powerful, but hard to verify, hard to automate and hard to change without breaking something nobody notices.

AI makes this urgent. Agents can now write numerical code and run simulations by themselves. Without a way to check them, they produce wrong answers faster.

## Our answer

**Make correctness a test, not an opinion.** openlb-rs records what OpenLB computes, down to the last bit, and accepts new code only when it reproduces the record. Then it checks the physics against theory and published experiments, independently of OpenLB.

| | |
|---|---|
| **Verifiable** | 38 complete flow set-ups (18 in D2Q9, 18 in D3Q19, 2 in D3Q27) match OpenLB bitwise, step by step. |
| **Reproducible** | Change the number of threads or blocks, or stop and resume: the result has the same bits. |
| **Safe** | No `unsafe` code in any crate today. Kernels cannot branch on data. Physical units are types. |
| **Ready for agents** | One command, `cargo xtask gate`, decides whether a change is correct, whoever wrote it. |

This method has already paid off. A test in exact arithmetic showed that OpenLB's own TRT collision with body force applies the wrong force: a standard channel flow comes out 18 % too slow. openlb-rs ships a corrected operator and keeps the original for comparison ([finding F11](SPECS.md#31-findings-from-the-implementation)).

## Quick start

You need [Rust](https://rustup.rs). The right version installs itself.

```bash
git clone https://github.com/rismanmattotorang/openlb-rs && cd openlb-rs
cargo build --release
./target/release/olb check cases/cavity2d.toml
./target/release/olb run cases/cavity2d.toml --resolution 64 --output runs
```

`check` reports the lattice, relaxation time, Mach number, memory and number of steps before anything runs. `run` writes `runs/cavity2d.vti`, which opens in [ParaView](https://www.paraview.org), and a checkpoint for `--resume`.

A simulation is a text file:

```toml
name = "cavity2d"
lattice = "D2Q9"
reference = "ghia_re100"          # compare the result with published data

[physics]                         # SI units
length = 1.0
velocity = 1.0
viscosity = 0.01

[numerics]
resolution = 128
lattice_velocity = 0.1
collision = "const_rho_bgk"

[domain]
size = [1.0, 1.0]
walls = "interpolated"

[[opening]]
face = "y+"
velocity = [1.0, 0.0, 0.0]

[run]
max_time = 60.0
interval = 0.5
residual = 1e-6
```

More in [`cases/`](cases): channels with exact solutions, a 3-D cavity, and flow around a sphere with a turbulence model.

## Evidence

Every line below comes from a command you can run.

| Claim | Result | Command |
|---|---|---|
| Collision models equal OpenLB | bitwise, 7 models on 4 lattices, f64 | `cargo test -p olb-dynamics` |
| Whole time steps equal OpenLB | bitwise, 38 set-ups in 2-D and 3-D, f64 | `cargo test -p olb-boundary` |
| Mass, momentum and force are conserved exactly | checked in rational arithmetic, without rounding | `cargo test -p olb-dynamics` |
| Channel flow | exact with TRT; second order with BGK | `cargo test -p olb-case` |
| Decaying vortex | second order, 2-D and 3-D | `cargo xtask gate` |
| Cavity at Re = 100 | 0.54 % from published data at 128 cells | `olb run cases/cavity2d.toml` |
| Threads, blocks and restart do not matter | bitwise | `cargo test -p olb-case` |
| Design propositions | 13 of 13 checks pass | `cargo xtask proofs` |

**What the bitwise match covers.** It is measured with OpenLB's own order of boundary operations, which depends on the C++ compiler. Cases run with an order that does not depend on the number of blocks. It equals OpenLB bitwise in simple geometries and can differ slightly where 3-D edges or pressure openings interact.

**What we do not claim.** openlb-rs is not fast yet. On one CPU core it reached 0.70 of OpenLB's scalar speed in double precision and about half in single precision, in a provisional measurement on a busy machine ([details](docs/benchmarks.md)). Phase 2 is about closing that gap. There is no GPU, MPI or graphical interface yet. Results are for research use, not for clinical decisions.

## How it works

```
  case.toml ─► olb-case ─► olb-geometry ─► olb-lattice ─► olb-io ─► ParaView
               check units  materials,     collide,        images,
               and limits   wall normals   stream,         checkpoints
                                           exchange
                                  ▲
                     olb-dynamics │ olb-boundary
                     one source for f64, f32, exact
                     rationals and kernel tracing
```

- **One kernel source, four meanings.** The same collision code runs in f64 and f32, proves conservation in exact fractions, and is traced into a program that Phase 2 turns into optimised CPU and GPU kernels.
- **Streaming without moving data.** Propagation rotates an index per population, as in OpenLB.
- **Layers that hold.** A crate may use only its own layer or below. The gate enforces it.

## Built with agents, checked by an oracle

The repository contains its own development system: [roles](.claude/agents), [procedures](.claude/skills) and the [strategy](docs/agents.md) behind them. An agent receives a small packet, records the reference data, writes the failing test and implements until the bits match. A second agent reviews without seeing the first one's reasoning. People decide on physics, tolerances and gates.

```bash
cargo xtask gate --quick     # format, layers, lints, tests
cargo xtask gate             # plus physics, proofs and the OpenLB oracle
cargo xtask bench P1         # side by side with OpenLB on your machine
```

The full gate and the benchmark need OpenLB and GCC; [here is how to fetch it](tests/golden/README.md).

## Roadmap

| Phase | Delivers | State |
|---|---|---|
| 0 Foundations | oracle, exact lattices, units, collision models | built |
| 1 Skeleton | solver, boundaries, cases, command line, restart | built |
| **2 Kernels** | code generation, SIMD, curved walls, lift and drag | **next** |
| 3 Portable GPU | WebGPU backend, control plane, agent interface, Studio | planned |
| 4 Production core | MPI, medical and industrial geometry, blood and cream rheology | planned |
| 5 Intelligence | native CUDA, differentiable simulation, guarded AI field models | planned |
| 6 to 8 | multiphase, particles, structures, large clusters, research | planned |

Each phase ends at a gate with measurable criteria: [SPECS.md, section 13](SPECS.md#13-roadmap-and-gates).

### Where it is going

- **Healthcare:** flow in vessels, airways and devices, with a credibility record for every run.
- **Cosmetics and materials:** creams, emulsions, sprays and mixing vessels.
- **Digital twins:** simulation that an agent can plan, run and explain within set limits, on your own hardware.

## Contributing

Start with [CLAUDE.md](CLAUDE.md), which holds the rules for people and agents alike, and pick a packet from [SPECS.md, section 13.4](SPECS.md#134-phase-2-work-packets). A pull request is ready when `cargo xtask gate --quick` passes.

## Licence and credits

GPL-3.0-or-later. openlb-rs is a derivative work of [OpenLB](https://www.openlb.net) 1.9 (GPL-2.0-or-later), developed by the OpenLB team; ported files keep the upstream copyright notices. openlb-rs is an independent project and is not endorsed by the OpenLB team. Please cite OpenLB when you publish results obtained with this port.

<div align="center"><sub>Built by the <a href="https://gaussian.id">Gaussian</a> R&D Team.</sub></div>
