# openlb-rs — Specification of the graphical frontend

**Version 1.0, 2026-12-23.** This file is the contract for everything under `apps/gui`. `SPECS.md` stays the contract for the solver and the control plane. The research behind the decisions is in `research.md`.

Requirements are numbered `R-…`. A requirement is met only when the test named in Section 8 passes. What has not been tested on the device or browser concerned is marked **not verified**.

---

## 1. Scope

One user interface in Rust sets up, runs, watches and analyses simulations. It runs as a desktop program and in a browser. It replaces the plan for `olb-viz` (egui) and for a Tauri shell in `SPECS.md` §8.2.

Not in scope: rendering on the GPU of the solver without a copy (GPU track of `SPECS.md`), user accounts, and access from other machines without an SSH tunnel.

## 2. Requirements

| ID | Requirement |
|---|---|
| R-A1 | The frontend knows the solver only through the control plane of `olb serve`. It holds no state that a run depends on; closing it never stops a run of a server that it did not start. |
| R-A2 | Desktop and browser use the same views, the same renderer and the same protocol code. Code for one of them only is limited to start-up, network, files and fonts. |
| R-A3 | The solver's workspace, gate and lock file do not depend on the GUI toolkit. |
| R-A4 | No `unsafe` code; the rules of `cargo xtask` for headers and layers apply. |
| R-S1 | Start a case from an offered file, change it as text, check it and see cost and warnings before the start. |
| R-S2 | Change the usual values (resolution, viscosity, velocity, times, collision model) in a form; text and form stay consistent, and comments in the file survive. |
| R-S3 | See the geometry as the solver sees it (material of every cell) before the start. |
| R-S4 | Load an STL surface from the user's machine and use it as an obstacle or a vessel. |
| R-C1 | List, start, stop, continue and repeat runs; download files. |
| R-C2 | Progress, residual, forces and the current picture update while the run computes, without an action of the user. |
| R-V1 | Slices normal to each axis with colour map, range, legend with units, and the value under the pointer. |
| R-V2 | Volume rendering with an editable transfer function. |
| R-V3 | Isosurfaces and streamlines, coloured by a quantity. |
| R-V4 | Derived quantities: vorticity, Q criterion, helicity density, pressure coefficient. |
| R-V5 | Turn, move and zoom the scene; clip it by a box; show the bounding box and axes. |
| R-N1 | Analyses are networks of processors with typed ports; changing one property recomputes only what depends on it. |
| R-N2 | The network can be edited visually, saved and loaded as a text file. |
| R-P1 | Plots of the history and of values along a line; export as CSV. |
| R-P2 | Compare runs: history in one plot, and the difference, mean and deviation of fields on equal grids. |
| R-P3 | A report of a run: case, cost, results, checksums and pictures in one file. |
| R-F1 | Open `.vti` files of `olb-io` without a server (desktop: from disk; browser: chosen file). |
| R-F2 | Save the picture as PNG. |
| R-Q1 | A case of 128³ points turns with at least 30 frames/s at 1280 × 720 on the development machine (Radeon Pro 555X). |
| R-Q2 | Where WebGPU is missing, WebGL2 is used; where that is missing too, the HTML Studio (`apps/studio`) remains available. |
| R-Q3 | Every control has a name for screen readers and can be reached by keyboard on the desktop. In the browser this is **not verified** (GPUI paints a canvas); Studio is the accessible alternative. |
| R-Q4 | An error of the server, a broken connection or a wrong file is shown in words and never ends the program. |

## 3. Decisions

| # | Decision | Reason | Rejected |
|---|---|---|---|
| U1 | GPUI 0.3 with GPUI Kit 1.1 for desktop **and** browser | R-A2: since 0.3 GPUI runs in browsers, so one interface serves both; the kit has dock, tables, charts, forms and an editor | Leptos or Dioxus for the browser: a second interface, only the core shared. egui: its components are fewer, and GPUI was asked for |
| U2 | The browser build uses one thread and stable Rust | Rule 6 of `CLAUDE.md`; no special response headers needed | threads: nightly Rust |
| U3 | `apps/gui` is a Cargo workspace of its own with its own lock file, gate and CI job | R-A3: 790 packages against about 200 of the solver | members of the main workspace |
| U4 | The renderer draws with wgpu into its own texture, reads it back and gives the pixels to GPUI as an image | the only way that GPUI offers on all platforms without unsafe code; 1280 × 720 pixels are 3.7 MB per picture | `CVPixelBuffer` (macOS only, unsafe); patches to GPUI |
| U5 | All mathematics of pictures is in `olb-view`, without GPU; it has a CPU ray caster with the formulas of the shader | reference for the tests of the shader, works in CI without a GPU, last resort where no GPU device can be had | tests against stored pictures only: drivers differ |
| U6 | Voreen is a reference for functions, not a source of code | its licence is GPL-2.0-only (`research.md`, 1.1); decided on 2026-12-23 | port; asking for another licence |
| U7 | The server sends the whole thinned picture once per change; the client cuts slices and derives quantities from it | one transfer serves all views, and moving a slice costs no request | one request per slice as in Studio |
| U8 | The network of processors is a library in `olb-view` that knows nothing of widgets; the 3-D view is itself such a network and shares it with the editor; the plane and the history are direct views | R-N1; testable without a window | logic in the views |
| U9 | The server receives surfaces by content: a file is stored under its checksum, and a case names that | a case that arrives as text can still not open files (`CLAUDE.md`) | paths in requests |
| U10 | The desktop program connects to a running server, or starts one inside itself | one program to start; a run of an inner server ends with a checkpoint when the window closes, as with `olb mcp` | always a separate server |

## 4. Architecture

```
  desktop program            browser page
  (olb-gui, main.rs)         (olb-gui, WebAssembly)
        └────────── olb-gui: views, state, commands ──────────┐
              │                          │                    │
         olb-render (wgpu)          olb-view            network client
              └────────── uses ─────────┘            (threads | fetch)
                                                              │
                                            HTTP on 127.0.0.1 │
                                                              ▼
                                  olb-serve (axum) ── olb-case ── solver
```

| Crate | Content | May depend on |
|---|---|---|
| `olb-view` | protocol types and decoding, grid, derived quantities, slices, isosurfaces, streamlines, colour maps, transfer functions, camera, CPU ray caster, VTI reader, changes of case files, report, processor network | the libraries of Section 10, no GPUI, no GPU |
| `olb-render` | wgpu device, WGSL shaders for volume, surface and lines, reading back | `olb-view`, wgpu |
| `olb-gui` | GPUI application for both targets | `olb-view`, `olb-render`, GPUI Kit; on the desktop also `olb-serve` |

All three belong to layer 6 of `SPECS.md` §4.1. `cargo xtask gate --quick` checks their headers and layers; `cargo xtask gate-gui` builds and tests them.

### 4.1 State

`Store` is the one GPUI entity with the data of the server: cases, runs, histories, pictures. It is filled by replies and events. Views observe it and hold only what belongs to the view (selection, camera, colours). Requests are identified by run and step, so that a late reply never replaces a newer one, and there is at most one request for a picture at a time.

### 4.2 Network client

A trait `Api` holds what differs between the targets: `send(method, path, body) -> bytes`, `open` and `save` for files of the user, and `place`, the server in words. On the desktop requests run through `olb_serve::Client` on a background thread, in the browser through `fetch`. Both targets ask for the list of runs every 500 ms while a run is open and every 3 s otherwise, and for a picture only when its step has changed; this needs no WebSocket library and is one code path to test.

## 5. Additions to the control plane

Each is a function of `olb-serve` first (`CLAUDE.md`) and documented in `SPECS.md` §8.1.

| Request | Answer |
|---|---|
| `GET /api/runs/{id}/frame` | the whole picture, binary, below |
| `POST /api/preview` `{case, resolution?}` | the materials of the cells, thinned like a picture (`frame_cells`, by default 2²⁴ points), binary, below |
| `POST /api/surfaces` (body: STL) | `{name, triangles, low, high}`; `name` is `<sha256>.stl` and can be used as `file` in a case |

Picture, little-endian: the bytes `OLBF`, version 1, nx, ny, nz (`u32`), step (`u64`), time, spacing, origin x, y, z (`f64`); then the gauge pressure, nx·ny·nz `f32`, x fastest, NaN in solids; then the velocity, 3 `f32` per point.
Preview: the bytes `OLBG`, version 1, nx, ny, nz (`u32`), spacing, origin (`f64`), then one byte per point: 0 outside, 1 fluid, 2 wall, 3 obstacle, 4 opening.

Surfaces: at most 256 MiB each and `surfaces_gib` (4 GiB) together; only closed surfaces are accepted, by the test of `olb-geometry`. The store is the directory `surfaces` beside the runs. Because the name is the checksum, a file never changes, and a run that names it can be repeated as long as the store is kept.

## 6. Methods

| Function | Method | Literature |
|---|---|---|
| Interpolation | mean of the fluid points with trilinear weights; solid where solid points have more than half of the weight. A GPU computes it with two filtered channels | |
| Volume rendering | rays from the entry into the box to its exit, front to back, opacity corrected for the step, `a = 1 − (1 − a₀)^(d/d₀)`, end at an opacity of 0.99 | Levoy, IEEE CG&A 8 (1988); Engel et al., *Real-Time Volume Graphics* (2006) |
| Transfer function | piecewise linear opacity over a colour map, sampled into 256 entries | |
| Isosurface | six tetrahedra per cell; cells that touch a solid are left out | Doi and Koide, IEICE Trans. E74 (1991) |
| Streamlines | Runge–Kutta of fourth order, step of half a cell, in both directions from the seeds; end in solids, outside and at standstill | |
| Vorticity, velocity gradient | central differences, one-sided beside solids | |
| Vortices | Q = ½(‖Ω‖² − ‖S‖²) | Hunt, Wray, Moin, CTR-S88 (1988) |
| Helicity density | u · ω | Moffatt, J. Fluid Mech. 35 (1969) |
| Colours | viridis for magnitudes; blue–grey–red for signed quantities, centred on zero | van der Walt and Smith (2015); Moreland (2009) |

### 6.1 Processor network

A *processor* has a kind, properties, and typed input and output ports. The types are `Grid`, `Scalar`, `Layer` (something that can be drawn), `Table` and `Result`. An output may feed several inputs; an input takes one output. Connections of different types and cycles are refused. Each output carries a version, and a processor runs only if the version of an input or a property changed. *Links* keep two properties equal. A failing processor keeps its message and stops only what depends on it.

Kinds: source (run, file), quantity, slice, isosurface, streamlines, volume, geometry, line profile, statistics, histogram, difference, mean and deviation, view, plot.

The file format is TOML with a version number; unknown kinds are errors.

## 7. What replaces which part of Voreen

No code is taken over (U6). The table says where a user of Voreen finds the function.

| Voreen | Here |
|---|---|
| `NetworkEvaluator`, ports, links | `olb_view::net` |
| properties and their widgets | `olb_view::net::Property`, form generated by `olb-gui` |
| workspace (`.vws`, XML) | network file (TOML), fixed views |
| network editor (Qt) | canvas in `olb-gui` |
| single-volume ray caster, entry and exit points (GLSL) | one WGSL shader that intersects the ray with the box itself |
| slice viewer, multi-planar slices | slice layer in the scene, 2-D view |
| transfer function editor | editor in `olb-gui` over `olb_view::color::Transfer` |
| `streamlinecreator`, `streamlinerenderer3d` | `olb_view::stream`, tubes as lines with depth shading |
| `vortexcriterion`, `jacobian`, `helicitydensity` | `olb_view::derive` |
| `flowsimulationgeometry`, `flowindicatordetection` | case form, preview of the materials |
| `flowparametrizationensemble`, `ensemblemeancreator`, `ensemblevarianceanalysis` | sweep, mean and deviation (Phase U5) |
| `wallshearstress` | open: the picture of the server holds no stress |
| `lineplot` | `olb_gui::plot`: several curves with true abscissae, linear or logarithmic |

**Reused instead of written:** GPUI Kit (widgets, editor, icons), wgpu, glam-free vector code of about 60 lines, `olb-geometry` for STL in the server, `toml_edit` for changes that keep comments.

## 8. Tests

| Level | What | Where |
|---|---|---|
| Unit | exact answers: isosurface and gradient of analytic fields, streamlines on circles, opacity of a homogeneous volume against `1 − e^(−τ)`, wrong and cut-off input | `olb-view` |
| Protocol | a real `olb-serve` on a free port; every request of the client, every refusal | `olb-serve`, `olb-gui` |
| Picture | the shader against the CPU ray caster: mean difference per channel below 2/255 at 128 × 128; skipped with a message if there is no GPU device | `olb-render` |
| Interface | GPUI's test context without a window: choose, check, start, stop, errors | `olb-gui` |
| End to end, desktop | server inside, case `cavity2d` from set-up to picture; the picture must contain the vortex (sign of the velocity above and below the centre) | `olb-gui`, `tests/end_to_end.rs` |
| End to end, browser | the built page in headless Chromium against `olb serve`: page starts, case runs, canvas is not empty, no error in the console; once with WebGPU and once with WebGL2 only | `apps/gui/web/test.mjs` |

## 9. Development plan

A phase is finished when its gate passes here and in CI. The gate of a phase includes the gates before it.

| Phase | Content | Gate |
|---|---|---|
| **U0 Plan** | research, this specification, workspace, a window that opens on macOS, a page that builds | `cargo build` in `apps/gui` and `cargo xtask web` |
| **U1 Foundations** | `olb-view`: protocol, grid, colours, slices; `/frame`; client; store; both shells; cases, check, runs, history plot, slice with legend and probe | `cargo xtask gate-gui`; end to end on both targets |
| **U2 Three dimensions** | camera, CPU ray caster, `olb-render`, volume, isosurfaces, streamlines, derived quantities, transfer-function editor, PNG | shader equals CPU ray caster; R-Q1 measured |
| **U3 Set-up** | form over the text, `/preview`, `/surfaces`, STL as obstacle or vessel, templates by task | round trip of all files in `cases/`; a run with an uploaded sphere gives the bits of a run from a file |
| **U4 Network** | `olb_view::net`, processors, editor, save and load, VTI files | recomputation counted in tests; a saved network gives the same picture |
| **U5 Analysis** | profiles, statistics, comparison, sweeps, report | values of `poiseuille2d` against the parabola; report holds the checksums of the server |
| **U6 Finish** | equal functions in the browser, keyboard, dark and light, packaging, user guide, decision about Studio | all requirements of Section 2 traced to a test or marked not verified |

## 10. Dependencies

Versions checked on crates.io on 2026-12-23. Used by `apps/gui` only.

| Crate | Version | Licence | Role |
|---|---|---|---|
| gpui-kit (with gpui 0.3) | 1.1 | Apache-2.0 | user interface |
| wgpu | 31.0 | MIT/Apache-2.0 | rendering |
| serde, serde_json | 1.0 | MIT/Apache-2.0 | protocol |
| toml, toml_edit | 1.2, 0.25 | MIT/Apache-2.0 | network files; changes of a case that keep its comments |
| png, base64 | 0.18, 0.22 | MIT/Apache-2.0 | saved pictures, report in one file |
| image | 0.25, on the desktop with PNG | MIT/Apache-2.0 | the type in which GPUI takes pixels; the logo |
| thiserror, bytemuck, half, futures-channel | see `Cargo.toml` | MIT/Apache-2.0 | errors, bytes for the GPU, half floats, waiting for the GPU |
| wasm-bindgen, wasm-bindgen-futures, web-sys, js-sys | 0.2, 0.4, 0.3, 0.3 | MIT/Apache-2.0 | browser |
| objc2-foundation | 0.3 | MIT | keeps runs at full speed while the window is hidden (macOS) |
| console_error_panic_hook | 0.1 | MIT/Apache-2.0 | errors in the browser |

Apache-2.0 is compatible with GPL-3.0-or-later, so the program as a whole is under GPL-3.0-or-later. `cargo deny` checks the licences of all packages of this workspace with its own list. The fonts of the browser version are under the SIL Open Font License and are listed in `apps/gui/web/fonts/README.md`.

## 11. Risks

| ID | Risk | Answer |
|---|---|---|
| Q1 | GPUI is before 1.0 and changes with every release | exact versions; views are thin; everything else is in crates without GPUI |
| Q2 | Its browser support is young ("showcase" in the words of GPUI Kit) | U0 tests it first; Studio stays until U6 |
| Q3 | Reading back limits the frame rate | measured in U2; lower resolution while the scene moves; `CVPixelBuffer` as a later option |
| Q4 | The page is large: the kit names 9 MB compressed for its gallery | measured in every phase; the kit's parts are features |
| Q5 | The development machine is busy and has 4 cores | separate workspace; no heavy builds in parallel |

## 12. Open decisions

| ID | Decision | Recommendation |
|---|---|---|
| OU2 | Keep or retire the HTML Studio | keep until screen readers work with the browser version |
| O1 | Legal sign-off of the licence (`SPECS.md` §15) | unchanged, open |

## 13. State

All phases are implemented. This table says what shows that a requirement is met. "By eye" means that a person or agent looked at the pictures that `tests/pictures.rs` writes with `OLB_PICTURES=<directory>`. An independent review of the whole code found 18 faults on 2026-12-23; the tests marked with * came from it.

| ID | Shown by |
|---|---|
| R-A1 | `end_to_end.rs`: an own server stops its runs with a checkpoint at the end of the program*; `SPECS.md` §8 for the server |
| R-A2 | one crate, `olb-gui`; only `desktop.rs` and `web.rs` differ |
| R-A3, R-A4 | `cargo xtask layers`, `cargo xtask gate-gui`, `#![forbid(unsafe_code)]` |
| R-S1 | `interface.rs`: `a_case_is_checked_and_started`, `a_late_check_does_not_mislead`* |
| R-S2 | `the_form_changes_the_text`; `form.rs`: all files of `cases/` keep every byte when their own values are written |
| R-S3 | `olb-case`: `a_preview_shows_the_cells`, `a_preview_in_space_has_its_axes`*; by eye |
| R-S4 | `olb-serve`: `a_surface_becomes_an_obstacle`: same bits as a run from a file; `a_surface_is_added` |
| R-C1 | `olb-serve/tests/server.rs`; stop, continue and repeat from the window: by hand only |
| R-C2 | `end_to_end.rs`, `pictures_come_once`* |
| R-V1 | `slice.rs`, `color.rs`; by eye |
| R-V2, R-V3 | `olb-render`: shader against the CPU ray caster; `iso.rs`, `stream.rs` on analytic fields; `pictures.rs` |
| R-V4 | `derive.rs` on analytic fields. The pressure coefficient is the pressure through the processor Scale; the user gives the reference pressure and speed |
| R-V5 | `camera.rs`; by eye |
| R-N1, R-N2 | `net.rs` counts what runs again; `the_network_is_edited`: saved and opened, the network is the same |
| R-P1, R-P2, R-P3 | `results_are_saved`, `runs_are_compared`; `a_channel_has_the_exact_profile`: solver, bytes, profile and the parabola within 1 % |
| R-F1 | `the_files_of_the_solver_are_read`, `files_come_and_go`* |
| R-F2 | the PNG writer in `olb-view`; the button: by hand only |
| R-Q1 | `cargo run --release -p olb-render --example frames`: median 83 frames/s with reading back, 12.1 ms per frame, on an iMac with a Core i3-8100 and a Radeon Pro 555X (Metal), 2026-12-23. Other programs loaded the machine (load above 100 on 4 cores), so 10 % of the frames took longer than 110 ms; not repeated on an idle machine |
| R-Q2 | `NO_WEBGPU=1 node apps/gui/web/test.mjs` hides WebGPU from the page: a plane and the view in space are drawn with WebGL2 (Chrome, Radeon Pro 555X). The gate runs the test in both ways; on Linux, CI has no graphics card and Chrome uses what it offers there by itself. The Studio is unchanged |
| R-Q3 | `the_network_needs_no_mouse`*; every control has a name in the interface tests that use it. With a screen reader: **not verified** |
| R-Q4 | `a_lost_server_is_told`; wrong and cut-off files in `protocol.rs`, `vti.rs`, `net.rs` |

**Not verified:** Linux and Windows with a screen (CI builds on Linux and runs the tests without a window there; Windows is not built), GPUs other than the Radeon Pro 555X, browsers other than Chrome, WebGPU in a browser on Linux (with WebGPU forced on a machine without a graphics card the canvas stayed empty), screen readers, and signed installers: the desktop program is one file that `cargo build --release` makes.

**Size of the page:** 18.1 MiB of WebAssembly, 5.9 MiB after `gzip -9` (`cargo xtask web`).
