<div align="center">

<img src="docs/assets/banner.svg" alt="openlb-rs: fluid simulation that proves what it computed. A Rust lattice Boltzmann engine, checked bit by bit against OpenLB." width="100%">

[![ci](https://github.com/rismanmattotorang/openlb-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/rismanmattotorang/openlb-rs/actions/workflows/ci.yml)
![licence](https://img.shields.io/badge/licence-GPL--3.0--or--later-0b6b6b)
![rust](https://img.shields.io/badge/rust-stable%201.100-0b6b6b)
![status](https://img.shields.io/badge/status-pre--release%200.1-0b6b6b)

**[Quick start](#quick-start)** · [Platform](#the-platform) · [Evidence](#evidence) · [How it works](#how-it-works) · [Roadmap](#roadmap) · [Specification](SPECS.md) · [Paper](paper/openlb-rs.pdf)

</div>

<br>

Simulation decides how a stent is shaped, how a cream is mixed and how a building is ventilated. AI agents can now write numerical code and run simulations by themselves. **Without a way to check them, they produce wrong answers faster.**

openlb-rs makes correctness a test, not an opinion. It records what [OpenLB](https://www.openlb.net), the established open-source C++ framework, computes, down to the last bit, and accepts new code only when it reproduces the record.

<table>
<tr>
<td width="25%" align="center" valign="top"><h2>44</h2><sub>flow set-ups equal to OpenLB, bit for bit</sub></td>
<td width="25%" align="center" valign="top"><h2>1.03–1.29×</h2><sub>OpenLB’s SIMD speed, one core, fast kernels</sub></td>
<td width="25%" align="center" valign="top"><h2>13 / 13</h2><sub>design propositions pass their machine checks</sub></td>
<td width="25%" align="center" valign="top"><h2>3</h2><sub>errors found in the reference, and corrected</sub></td>
</tr>
</table>

<p align="center"><sub>Each number is backed by a command under <a href="#evidence">Evidence</a>. Speed: 64³ and 128³ cells on one processor, <a href="docs/benchmarks.md">method and tables</a>.</sub></p>

## Why openlb-rs

<table>
<tr>
<td width="33%" valign="top">

### Verifiable

Every model is replayed against OpenLB, then checked against theory and published data. Conservation is also tested in exact fractions.

</td>
<td width="33%" valign="top">

### Reproducible

Change threads, blocks or processes, or stop and resume: the result has the same bits.

</td>
<td width="33%" valign="top">

### Safe by construction

`unsafe` code lives in two small crates of 30. Kernels cannot branch on data. Physical units are types.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### Fast

Kernels are written by the build from one formula, and AVX2, AVX-512 or NEON is chosen at start. AVX-512 has not been run yet.

</td>
<td width="33%" valign="top">

### Agent-ready

An agent plans, checks, runs and judges simulations through a fixed set of tools, within a budget, with every call logged.

</td>
<td width="33%" valign="top">

### Honest about limits

What is not built or not verified is written down, next to what is. Read [what we do not claim](#what-we-do-not-claim).

</td>
</tr>
</table>

## How trust is built

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/proof-dark.svg">
  <img src="docs/assets/proof-light.svg" alt="Five steps: unmodified OpenLB records golden data; a replay test is written; then the Rust code; the gate compares every bit and checks the physics against theory. A difference sends the code back." width="100%">
</picture>

This method has already paid off. It found three mistakes in OpenLB: its TRT collision with body force makes a standard channel flow 18 % too slow, its TRT collision for heat diffuses at the wrong rate, and its walls of fixed temperature are wrong at some 3-D edges. openlb-rs ships corrected operators and keeps the originals for comparison ([findings F11, F26 and F27](SPECS.md#31-findings-from-the-implementation)).

## The platform

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/platform-dark.svg">
  <img src="docs/assets/platform-light.svg" alt="The command line, desktop and browser app, Studio, terminal view and AI agents sit above the control plane olb serve. A case file becomes geometry, is solved by the time step and yields results. One source per collision model serves floating point, exact rationals, CPU kernels and GPU shaders." width="100%">
</picture>

![Vortices behind a cylinder at Re = 100, computed with openlb-rs](docs/cylinder.png)

<p align="center"><sub>Vortex shedding behind a cylinder at Re = 100, computed by <code>olb run cases/cylinder2d_unsteady.toml</code>. Colour: vorticity.</sub></p>

## Where it applies

<table>
<tr>
<td width="33%" valign="top">

### Healthcare

Blood rheology, vessels from STL or medical scans, wall shear stress, particle deposition.

[Blood between plates →](cases/blood_channel2d.toml)

</td>
<td width="33%" valign="top">

### Cosmetics and materials

Creams and gels, rheometer fits, stirred tanks, drops, permeation through a model of the skin.

[Cream in a filling pipe →](cases/cream_pipe3d.toml)

</td>
<td width="33%" valign="top">

### Engineering and AI

Drag and lift, heat, free surfaces, uncertainty, gradients, and data sets to train flow models.

[All example cases →](cases)

</td>
</tr>
</table>

<sub>Results are for research use, not for clinical decisions.</sub>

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

Optional extras: `curved = true` places the wall of a round obstacle where the surface is, `[force]` reports drag, lift and Strouhal number, `start_up` raises the inflow smoothly, and `optimiser = "fast"` trades the last digits for speed.

More in [`cases/`](cases): channels with exact solutions, a cylinder with drag, lift and vortex shedding, a backward-facing step, a 3-D cavity, and flow around a sphere with a turbulence model.

<details>
<summary><b>Physics you can switch on: blood, creams, heat, scans, particles and more</b></summary>
<br>

- `[rheology]` gives the fluid a viscosity law: Carreau–Yasuda, Casson, power law or Herschel–Bulkley. `olb fit curve.csv` turns a rheometer curve into that section.
- `[heat]` adds temperature, walls that are kept warm or cold, inlets with a temperature, and buoyancy.
- `[vessel]` makes a pipe, an STL body or a labelled NIfTI scan the space in which the fluid flows.
- `[liquid]` fills a part of the domain with a liquid that has a free surface; gravity is `physics.acceleration`.
- `[refine]` gives a box a grid twice as fine, for example around a body.
- `[particles]` releases small particles and counts where they end: on walls or through which opening.
- `[[body]]` puts a rigid sphere or box into the fluid, free or driven.
- `[fluids]` adds a second fluid that does not mix with the first, with surface tension and contact angle.
- `[uncertainty]` names inputs that are not known exactly; `olb uq case.toml` shows how much the results vary with them.
- `series = true` writes a time series in the Zarr format, which Python reads directly.

Examples: [blood between plates](cases/blood_channel2d.toml), [cream in a filling pipe](cases/cream_pipe3d.toml), [a heated cavity](cases/natural_convection2d.toml), [a channel that cools the fluid](cases/heated_channel2d.toml), [a sloshing liquid](cases/sloshing2d.toml), [particles that settle](cases/deposition2d.toml), [a sinking disc](cases/sinking_disc2d.toml), [a drop of a second fluid](cases/drop2d.toml). As a library, openlb-rs also offers indices of the wall shear stress, pulsating flow, and permeation through a brick-and-mortar model of the skin.

</details>

<details>
<summary><b>Desktop and browser app</b></summary>
<br>

```bash
(cd apps/gui && cargo run --release -p olb-gui -- --cases ../../cases)
```

One program in Rust for both: set up a case by form or text, see its cells before the start, load an STL surface, watch the flow as a plane, a volume, an isosurface or streamlines, compare runs, and write a report. The [guide](docs/gui/guide.md) shows how, also for the browser.

</details>

<details>
<summary><b>Studio, terminal view and AI agents</b></summary>
<br>

```bash
(cd apps/studio && npm ci && npm run build)     # needs Node.js 22 or later
./target/release/olb serve --studio apps/studio/dist
```

Open <http://127.0.0.1:8800>: write or choose a case, check it, run it, watch the flow and the residual, stop and continue. `olb-tui` shows the same runs in a terminal. The server listens on your own machine only; use an SSH tunnel for a remote one.

`olb mcp` offers the same control plane to a language-model agent through the [Model Context Protocol](https://modelcontextprotocol.io). Most agent programs take an entry like this:

```json
{ "mcpServers": { "openlb-rs": {
    "command": "/path/to/openlb-rs/target/release/olb",
    "args": ["mcp", "--cases", "/path/to/openlb-rs/cases", "--data", "/path/to/runs"] } } }
```

</details>

<details>
<summary><b>Learning from simulations, safely</b></summary>
<br>

```bash
./target/release/olb dataset cases/datasets/cavity.toml -o cavities   # ten small cavities, with checksums
./target/release/olb train cavities -o cavity.safetensors             # learn, then let the solver judge
./target/release/olb run cases/datasets/cavity_small.toml --start cavity.safetensors
```

A prediction never replaces the solver. It is made admissible, tried for 200 steps, and dropped if it does harm; then the run goes on to the same steady flow as from rest. In this example the solver needs 2880 instead of 5120 steps.

`olb ask "…"` gives a task to a language model on your own machine, for example on Smiley Core. It works with the same tools, budget and log as any other agent.

As libraries, `olb-ad` gives gradients of a simulation and `olb-opt` uses them to find a force or a viscosity from a measured flow.

</details>

## Evidence

Every claim comes with a command you can run.

| Claim | Result |
|---|---|
| Collision models and whole time steps equal OpenLB | bitwise, f64, with OpenLB's own order of boundary operations |
| Cavity at Re = 100 | 0.54 % from published data at 128 cells |
| Vortex shedding at Re = 100 | Strouhal number 0.301 (reference 0.302) |
| Threads, blocks, restart and processes | same bits |

<details>
<summary><b>The full table, with the command behind every line</b></summary>
<br>

| Claim | Result | Command |
|---|---|---|
| Collision models equal OpenLB | bitwise, 7 models on 4 lattices, f64 | `cargo test -p olb-dynamics` |
| Whole time steps equal OpenLB | bitwise, 44 set-ups in 2-D and 3-D, f64 | `cargo test -p olb-boundary` |
| Mass, momentum and force are conserved exactly | checked in rational arithmetic, without rounding | `cargo test -p olb-dynamics` |
| Channel flow | exact with TRT; second order with BGK | `cargo test -p olb-case` |
| Decaying vortex | second order, 2-D and 3-D | `cargo xtask gate` |
| Cavity at Re = 100 | 0.54 % from published data at 128 cells | `olb run cases/cavity2d.toml` |
| Cylinder at Re = 20 | drag 1.6 % and lift 4 % from the reference on 10 cells per diameter; drag 0.7 % on 20 | `olb run cases/cylinder2d.toml` |
| Vortex shedding at Re = 100 | Strouhal number 0.301 (reference 0.302), largest drag 2 % high, largest lift 5 % low | `olb run cases/cylinder2d_unsteady.toml` |
| Flow behind a step at Re = 200 | reattaches 4.83 step heights behind it (reference 5.0) | `olb run cases/bstep2d.toml` |
| Two-phase flow, moving solids, free surfaces, refined grids and particle paths equal OpenLB | 19 recorded files; bitwise, except for two that use the system's exponential function | `cargo test -p olb-couplings -p olb-particles -p olb-lattice` |
| Rheology and heat transport equal OpenLB | 30 recorded files; bitwise, except where the system's power function differs | `cargo test -p olb-dynamics -p olb-couplings` |
| Blood between plates | 0.2 % from the exact Casson profile on 40 cells | `olb run cases/blood_channel2d.toml` |
| Cream in a pipe, with its rigid plug | 1.0 % from the exact Herschel–Bulkley profile on 40 cells | `olb run cases/cream_pipe3d.toml` |
| Heated cavity at Ra = 10⁴ | velocities and Nusselt number within 0.8 % of published values | `olb run cases/natural_convection2d.toml` |
| Warm fluid between cooler plates (Graetz problem) | decay rate 0.2968 per plate distance; exact 0.29891 | `olb run cases/heated_channel2d.toml` |
| Nozzle of the FDA's benchmark at Re = 500 | peak velocity 0.757 m/s (published simulation 0.76); flow rate within 3 % in every section | `cargo xtask gate`, `cases/nozzle3d.toml` |
| Stirred tank | power number 10 to 12 % below Nagata's correlation | `cargo xtask gate` |
| Drops at a T-junction | area within 11 % of Garstecki's law at two flow ratios; 15 % of a drop dissolves on the way | `cargo xtask gate` |
| Sloshing wave and drops with a free surface | frequency within 2 %; pressure in a drop within 0.6 % in 2-D and 4 % in 3-D | `cargo xtask gate` |
| The same wave from a case file | frequency 1.9 % below that of small waves | `olb run cases/sloshing2d.toml` |
| Particles that settle in a channel | 988 of 2000 on the floor; exact: one half | `olb run cases/deposition2d.toml` |
| A disc that sinks between walls | final velocity within 5 % of Faxén's drag law | `olb run cases/sinking_disc2d.toml` |
| A drop of a second fluid | pressure 2.8 % above Young and Laplace | `olb run cases/drop2d.toml` |
| Lag time of a membrane | second order; 0.15 % from the exact value on 32 cells | `cargo test -p olb-cosmo` |
| Processes do not matter | bitwise, on 1 to 4 processes; whole cases with all their files on 1 to 3 | threads: `cargo test -p olb-couplings -p olb-case`; MPI: CI job `mpi` |
| Speed on one core | 1.03 to 1.29 times OpenLB SIMD | `cargo xtask bench P1 0 64 128` |
| Speed on several processes | 1.19 to 1.39 times OpenLB SIMD on two, 0.89 times on four that share two cores | `cargo xtask bench P2 64`, [table](docs/benchmarks.md) |
| Threads, blocks and restart do not matter | bitwise | `cargo test -p olb-case` |
| A run through the server equals a direct one | bitwise | `cargo test -p olb-serve` |
| An agent sets up, runs and judges a channel flow; what it may not do is refused | scripted agent; not yet tried with a language model | `cargo test -p olb-agent` |
| Gradients of a simulation | forward, backward and finite differences agree, 3 collision models | `cargo test -p olb-ad` |
| Data sets and runs can be made again | bitwise, compared by SHA-256 | `cargo test -p olb-data -p olb-agent` |
| A flow model predicts a cavity that it has not seen | 0.02 % off; the solver then needs 1680 instead of 2700 steps | `cargo test --release -p olb-ml` |
| A nonsensical prediction or a broken network does no harm | the run from rest, bitwise; the classical model in every cell | same |
| Design propositions | 13 of 13 checks pass | `cargo xtask proofs` |

**What the bitwise match covers.** It is measured with OpenLB's own order of boundary operations, which depends on the C++ compiler. Cases run with an order that does not depend on the number of blocks. It equals OpenLB bitwise in simple geometries and can differ slightly where 3-D edges or pressure openings interact.

</details>

![Cavity flow compared with published data](docs/cavity.png)

<p align="center"><sub>Lid-driven cavity at Re = 100, <code>olb run cases/cavity2d.toml</code>. Points: Ghia, Ghia and Shin (1982).</sub></p>

### What we do not claim

The learned models are small and were tested on two-dimensional cavities. The learned turbulence closure copies a classical one, to show the guard, and is 40 times slower. No real language model has driven openlb-rs yet; the tests use scripts. The speed was compared on one processor, one core and one collision model, with the fast kernels, which round differently from OpenLB. The exact kernels, which are the default and carry the bitwise guarantee, reached 0.98 to 1.17 times OpenLB SIMD. There is no GPU support yet. `olb run --mpi` uses several processes, but nobody has run it on a cluster yet. Refined grids and free surfaces run on one process; a case file can ask for one finer box of one level, and for a free surface without openings, heat or restart. On voxelised curved walls the wall shear stress is right on average and up to a third off at single points. Results are for research use, not for clinical decisions.

## How it works

- **One kernel source, four meanings.** The same collision code runs in f64 and f32, proves conservation in exact fractions, and is traced into a program that openlb-rs turns into optimised CPU kernels when it is built, and into GPU shaders. The shaders are validated and their arithmetic is tested, but they have not run on a GPU yet.
- **Kernels written by the build.** For the standard 3-D collision the generator needs 175 operations per cell where the formula as written has 584 and OpenLB's own generated kernel has 267. AVX2, AVX-512 or NEON is chosen when the program starts.
- **Streaming without moving data.** Propagation rotates an index per population. Memory is mapped twice in a row, so that every row of cells stays in one piece.
- **Layers that hold.** A crate may use only its own layer or below. The gate enforces it.

The repository also contains its own development system: [roles](.claude/agents), [procedures](.claude/skills) and the [strategy](docs/agents.md) behind them. A second agent reviews a change without seeing the first one's reasoning. People decide on physics, tolerances and gates.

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
| 2 Kernels | code generation, SIMD, curved walls, lift and drag | built |
| 3 Control plane | server, agent interface, Studio, terminal view, GPU shader generation | built |
| 4 Production core | blood and cream rheology, heat and diffusion, medical geometry, MPI | built |
| 5 Intelligence | differentiable simulation, guarded AI field models, optimisation | built |
| **6 Breadth** | two-phase flow, free surfaces, moving bodies, particles, refinement, uncertainty; open: aneurysms, airways, DICOM | **in progress** |
| 7 Scale | cases on several processes, with the same bits | built; not yet run on a cluster |
| 8 Research | time steps as tensor programs for XLA; open: TPUs, learned fields in another engine | started |
| GPU track | WebGPU and CUDA backends, on their own schedule | waits for hardware |

Each phase ends at a gate with measurable criteria: [SPECS.md, section 13](SPECS.md#13-roadmap-and-gates).

### Where it is going

- **Healthcare:** flow in vessels, airways and devices, with a credibility record for every run.
- **Cosmetics and materials:** creams, emulsions, sprays and mixing vessels.
- **Digital twins:** simulation that an agent can plan, run and explain within set limits, on your own hardware.

## Contributing

Start with [CLAUDE.md](CLAUDE.md), which holds the rules for people and agents alike, and pick a packet from [SPECS.md, section 13](SPECS.md#13-roadmap-and-gates). A pull request is ready when `cargo xtask gate --quick` passes.

## Licence and credits

GPL-3.0-or-later. openlb-rs is a derivative work of [OpenLB](https://www.openlb.net) 1.9 (GPL-2.0-or-later), developed by the OpenLB team; ported files keep the upstream copyright notices. openlb-rs is an independent project and is not endorsed by the OpenLB team. Please cite OpenLB when you publish results obtained with this port.

---

<div align="center">

<img src="apps/gui/brand/icon-128.png" alt="openlb-rs logo" width="56">

**openlb-rs** is a [Gaussian](https://gaussian.id) deep-tech project, built by the Gaussian R&D Team.

</div>
