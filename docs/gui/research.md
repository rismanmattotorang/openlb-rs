# Research for the graphical frontend

State: 2026-12-23. This file records what was looked at before `SPECS-GUI.md` was written. "Read in the source" means a clone at the named commit; "vendor" means that the only evidence is the vendor's own page. A dash means that no public source was found, not that a product lacks the function.

## 1. Voreen

Commit `bf30d9ce` (2026-06-23) of <https://github.com/voreen-project/voreen>. Voreen is a C++ framework of the University of Münster for the visualisation and analysis of volume data. Version 5.3 has a module that runs OpenLB ([news](https://uni-muenster.de/Voreen), [paper](https://arxiv.org/abs/2509.09392)).

### 1.1 Licence: no code can be ported

| Part | Licence | Evidence |
|---|---|---|
| Voreen | GPL, **version 2 only** | `LICENSE.txt`; the header of 2954 of 2959 own source files says "version 2 as published by the Free Software Foundation", without "or later" |
| tgt, its graphics base library | LGPL 2.1 only | header of `ext/tgt/vector.h` |
| Exception for academic use | allows binaries without source, nothing else | `LICENSE-academic.txt` |

- openlb-rs is GPL-3.0-or-later. GPL-2.0-only and GPL-3.0 cannot be combined in one program.
- GPUI is Apache-2.0, which is compatible with GPL-3.0 and not with GPL-2.0. A port of Voreen could therefore not be distributed together with GPUI either, also not from a repository of its own.
- A translation into another language is a derivative work and keeps the licence.

**Consequence.** No code or shader of Voreen is copied or translated. The architecture and the list of functions below were read from file names, class names, build files, headers and the paper. The algorithms are implemented from the literature named in `SPECS-GUI.md`, section 6. Only a permission of the copyright holders for GPL-3.0 would change this. This is an engineering reading; the legal sign-off (O1 of `SPECS.md`) is open.

### 1.2 Architecture

An application is a *network*: *processors* with typed input and output *ports* and with *properties*. The evaluator orders the processors, runs those whose inputs or properties changed, and leaves the others alone. Properties of several processors can be *linked*, so that one camera or transfer function drives several views. A *workspace* file stores network, properties and window layout. The desktop program has a visual editor for the network, a property panel and an application mode that hides the network.

### 1.3 Inventory

Lines of C++ (`.cpp`, `.h`; `.cpp` only for the core), without bundled libraries.

| Part | Lines | Content | Worth having here? |
|---|---:|---|---|
| `src/core/network`, `ports`, `processors`, `properties` | 20 400 | evaluator, links, serialisation | **yes**: the central idea |
| `src/core/datastructures` | 21 500 | volumes, octree, geometry, transfer functions | partly: uniform grids and transfer functions |
| `src/core/animation` | 16 300 | key frames | later |
| `src/qt` | 50 500 | main window, network editor (14 700), widgets | functions yes, code obsolete with GPUI |
| `modules/base` | 50 700 | ray casters, slice viewers, geometry and volume processors | **yes**: slices, volume rendering, clipping |
| `modules/plotting` | 47 700 | line, bar, scatter, surface plots | line plots; GPUI Kit has charts |
| `modules/flowanalysis` | 9 600 | streamlines, pathlines, streamline bundles, Jacobian, vortex criterion, helicity, parallel vectors, core lines | **yes** |
| `modules/flowsimulation` | 17 200 | OpenLB: geometry, flow indicators, parameter ensembles, wall shear stress, profile plots; local and cluster runs | functions **yes**; openlb-rs replaces the solver part |
| `modules/ensembleanalysis` | 11 400 | similarity matrix, similarity plot, parallel coordinates, mean and variance of runs | mean, variance and similarity |
| `modules/vesselnetworkanalysis`, `bigdataimageprocessing`, `randomwalker`, `volumelabeling` | 47 000 | segmentation of large images | no: not a task of a flow solver |
| `modules/opencl`, `python`, `itk*`, `gdcm`, `touchtable`, `stereoscopy`, `experimental`, `staging`, `deprecated` | 127 000 | bindings and experiments | no |

Obsolete in any case: OpenGL and GLSL (replaced by WGSL through wgpu), Qt, GLEW, freeglut, Boost, TinyXML, and OpenCL.

### 1.4 The OpenLB module

The module offers: a processor for the geometry, detection and editing of inflow and outflow discs, a parameter set for fluid, resolution and time, an ensemble of parameter sets, a local run and a run on a cluster, and import of the results as time series. OpenLB is built as a separate executable and gets its input as an XML file. Parameters of the case, boundary discs with velocity curves and ensembles are the functions a user of OpenLB-RS will expect as well.

## 2. Other open-source tools

| Tool | Relevant idea | Source |
|---|---|---|
| ParaView | pipeline of filters; Catalyst Live shows a running simulation and can pause and steer it | [Catalyst](https://docs.paraview.org/en/latest/Catalyst/introduction.html) |
| trame | web front end with remote rendering, so that the browser needs no strong GPU | [Kitware](https://www.kitware.com/monitor-your-simulation-in-your-web-browser-with-trame-and-catalyst/) |
| waLBerla | a graphical interface for debugging: shows cell values step by step | [paper](https://arxiv.org/pdf/1909.13772) |
| vtk.js | rendering in the browser through WebGL | `vendors/vtk-js` |
| Interactive LBM with Palabos and Unity | steering a running lattice Boltzmann simulation | [paper](https://arxiv.org/pdf/1912.04356) |

No graphical frontend for OpenLB other than Voreen was found. The first Studio of openlb-rs (`apps/studio`, React) has a case editor, run list, history plot and slices.

## 3. Commercial benchmarks

| Product | Method | Workflow and strengths | Source (vendor) |
|---|---|---|---|
| SIMULIA PowerFLOW | lattice Boltzmann | case set-up (PowerCASE), interactive results (PowerVIZ), automatic reports (PowerINSIGHT); templates for standard tasks; no volume mesh by hand | [product](https://www.3ds.com/products/simulia/powerflow), [PowerVIZ](https://www.3ds.com/products/simulia/powerflow/powerviz) |
| Altair ultraFluidX with Virtual Wind Tunnel | lattice Boltzmann (D3Q27 cumulant), needs an NVIDIA GPU | one guided task: a tunnel is made around the body with a blockage of 0.5 %; section cuts; monitoring surfaces; templates; batch mode | [overview](https://help.altair.com/vwt/topics/getting_started/overview_ultrafluidx_r.htm), [what's new](https://help.altair.com/vwt/topics/chapter_heads/whats_new_r.htm) |
| Simcenter M-Star | lattice Boltzmann on GPUs | separate Pre, Solve and Post; results are analysed while the solver writes them; parameter sweeps; engineering numbers such as power number and blend time; Python interface | [software](https://mstarcfd.com/software/), [documentation](https://docs.mstarcfd.com) |
| SimScale | among others Pacefish, a lattice Boltzmann solver | everything in the browser, nothing to install; wind comfort with ready-made criteria | [wind comfort](https://www.simscale.com/docs/analysis-types/pedestrian-wind-comfort-analysis/) |
| Ansys Discovery | GPU solvers | geometry, input and result are live together | [capabilities](https://www.ansys.com/products/3d-design/ansys-discovery/capabilities) |
| Ansys Fluent | finite volumes | guided workflows step by step | [release notes 2026 R1](https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/flu_mig/fluent_releasenotes.html) |
| Simcenter STAR-CCM+ | finite volumes | simulation tree; scenes and plots that update during the run; reports and monitors; free viewer, also in the browser | [scenes in the browser](https://blogs.sw.siemens.com/simcenter/view-cfd-simulation-results-in-web-browser/) |

### 3.1 Feature matrix

● named in the sources above, – not found in them. "Now" is Studio before this work.

| Feature | PowerFLOW | VWT | M-Star | SimScale | Discovery | STAR-CCM+ | Voreen | Now | Priority |
|---|---|---|---|---|---|---|---|---|---|
| Set-up of a case with checks | ● | ● | ● | ● | ● | ● | ● | text only | **P1** |
| Results during the run | – | – | ● | – | ● | ● | – | ● slices | **P1** |
| Slices | ● | ● | ● | ● | ● | ● | ● | ● | **P1** |
| Import of surfaces | ● | ● | ● | ● | ● | ● | ● | – | **P1** |
| Isosurfaces, streamlines | ● | ● | ● | ● | ● | ● | ● | – | **P1** |
| Volume rendering, transfer functions | – | – | – | – | – | – | ● | – | **P1** |
| Monitors and plots | ● | ● | ● | ● | ● | ● | ● | ● | **P1** |
| Use in the browser | – | – | – | ● | – | viewer | – | ● | **P1** |
| Templates | ● | ● | – | ● | – | ● | workspaces | case files | P2 |
| Reports | ● | ● | ● | ● | – | ● | – | – | P2 |
| Sweeps and comparison of runs | – | ● | ● | – | – | – | ● | – | P2 |
| Analysis as an editable network | – | – | – | – | – | – | ● | – | P2 |
| Engineering numbers in the interface | ● | ● | ● | ● | – | ● | – | drag, lift | P2 |
| Scripts | – | ● | ● | – | – | – | ● | CLI, MCP | exists |
| Animation, movies | – | – | – | – | – | – | ● | – | P3 |

For slices, surfaces, isosurfaces and monitors the vendors name the function only in general terms ("results analysis"); those marks rest on the nature of the product.

**What to match.** (1) M-Star and STAR-CCM+: look at the result while it is computed. (2) Discovery: change, check and see without leaving the window. (3) Virtual Wind Tunnel: start from a task, not from an empty form. (4) SimScale: the same in a browser. (5) Voreen: volume rendering and an analysis that the user can rebuild; none of the commercial products was found to offer both.

## 4. Rust stack

Versions from crates.io on 2026-12-23.

| Component | Version | Licence | Finding |
|---|---|---|---|
| GPUI, `gpui_platform` | 0.3.0 (2026-12-09) | Apache-2.0 | own repository since this release; macOS (Metal), Windows (Direct3D 11), Linux (wgpu), **and browsers (WebGPU, else WebGL2)**. Before 1.0: every release may break the interface |
| GPUI Kit (`gpui-component`) | 1.1.0 (2026-12-21) | Apache-2.0 | more than 75 components: dock, tables, charts, code editor, forms; test helpers; a driver that operates the real window. Its web support is called a showcase by its authors |
| wgpu, naga | 31.0.1 | MIT/Apache-2.0 | the version that GPUI uses as well |
| Leptos, Dioxus | 0.8.23, 0.7.10 | MIT, MIT/Apache-2.0 | mature HTML frameworks; a second user interface would have to be written |
| egui | 0.38.1 | MIT/Apache-2.0 | desktop and web; planned earlier for `olb-viz` |
| Trunk, wasm-bindgen | 0.22.3, 0.2.130 | MIT/Apache-2.0 | build of the browser version |

**GPUI, read in the source** (commit `f1443927`):

- *Own pictures.* There is no element for a foreign GPU texture. An `img` accepts BGRA pixels (`RenderImage`), on every platform. On macOS only, `surface` accepts a `CVPixelBuffer`, which avoids a copy but needs unsafe code. Custom shaders inside GPUI's own pass are not offered.
- *Browser.* One window per page. The default build uses threads and needs nightly Rust and special response headers; without the default features it builds with stable Rust and one thread. The page is a canvas, and fonts must be bundled. The text of the page is not in the HTML document, so whether screen readers can use it has to be tested.
- *Tests.* `gpui::test` runs views without a window and simulates input.

**Consequence.** Since version 0.3, GPUI itself runs in the browser. One user interface in Rust can serve desktop and web; what differs is the start of the program and the network client. The alternative, a second interface in Leptos or Dioxus, would double the work on views and would share only the core.
