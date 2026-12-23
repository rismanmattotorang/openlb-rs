# The graphical frontend: user guide

`olb-gui` sets up, runs, watches and analyses simulations. The same program runs in its own window and in a browser. It is a client of `olb serve`; a run never depends on the window of another server.

## Start

In a window (needs only Rust; on Linux also the libraries that the CI job `gui` installs):

```bash
cd apps/gui && cargo run --release -p olb-gui -- --cases ../../cases
```

On macOS `cargo xtask app` makes `apps/gui/target/openlb-rs.app` with the logo in the Dock and the cases inside; move it to Applications if you like. The program without the app shows the general icon of macOS in the Dock.

The program starts a server of its own and keeps the runs in `~/openlb-rs/runs`; `--data` names another folder. When the window closes, runs of this server stop with a checkpoint and can be continued. `--connect 8800` uses a server that runs already; its runs go on when the window closes.

In a browser:

```bash
cargo build --release -p olb-cli
cargo xtask web
./target/release/olb serve --studio apps/gui/dist
```

Then open <http://127.0.0.1:8800>. `cargo xtask web` needs the program `wasm-bindgen` in the version of `apps/gui/Cargo.lock` and says so if it is missing.

## Set up a case

Choose one under **Cases**, or open a file with **Open…**. The text is on the left; beside it, a form changes the usual values in the text and leaves everything else, also comments, as it is.

- **Check** shows size, memory, Reynolds and Mach number and warnings, and draws the cells as the solver sees them: fluid, walls, obstacles and openings.
- **Add surface** sends a closed STL surface to the server and writes it into the case, as an obstacle or as the vessel in which the fluid flows.
- **Start** begins the run. *Resolution* there overrides the case for this run only.
- **Series of runs**: choose one value and give several numbers, separated by semicolons. All cases are checked first; then one run per number starts.

## Look at a run

| View | What it shows |
|---|---|
| **Plane** | a slice normal to x, y or z; the value under the pointer; ranges by hand or automatic |
| **Space** | volume, isosurface, streamlines and planes. Drag to turn, drag with Shift (or the right button) to move, scroll to zoom; on the keyboard the arrows, the arrows with Shift, plus and minus. The curve under the picture sets the opacity |
| **History** | residual, velocity, drag and lift; several runs in one plot; **Save as CSV** |
| **Network** | the processors behind *Space* |

The pictures follow the run while it computes. **Report…** writes one HTML file with case, results, checksums and pictures. **Save fields…** writes the full result as `.vti` for ParaView. **Open .vti…** shows such a file without a run.

## The network

Each box computes something from its inputs: a source gives the flow of a run or a file, *quantity* derives pressure, vorticity, Q criterion and others from it, and *slice*, *isosurface*, *streamlines* and *volume* make something to draw from that. *View* draws, *plot* shows tables.

Click an output, then an input, to connect them; click a connected input to take the connection away. Select a box to change its values. Only what depends on a change is computed again. **Compare two runs** prepares the difference of two runs on equal grids. A network can be saved and opened as a text file, and be edited as text in the window.

## Limits

- The server thins large pictures (at most 2²⁴ points by default); the files hold everything.
- Q criterion, isosurface and streamlines need a flow in three dimensions.
- In the browser everything is painted on a canvas, which screen readers do not see. `apps/studio` is the accessible alternative.
- `docs/gui/SPECS-GUI.md`, section 13, says what has been tested and on which machine.
