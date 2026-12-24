// SPDX-License-Identifier: GPL-3.0-or-later
//! Vessels with curved walls and openings.
//! The `#[ignore]`d tests take minutes; `cargo xtask gate` runs them in release mode.

use olb_case::{Case, Frame, Observer, Options, Report};
use std::path::{Path, PathBuf};

const NOZZLE: &str = include_str!("../../../cases/nozzle3d.toml");

/// Keeps the pictures of a run, with every cell: all of them, or only the last one.
struct Pictures {
    all: bool,
    frames: Vec<Frame>,
}
impl Observer for Pictures {
    fn frame_cells(&self) -> usize {
        1 << 26
    }
    fn wants_frame(&mut self) -> bool {
        self.all
    }
    fn frame(&mut self, f: Frame) {
        self.frames.push(f);
    }
}

fn run(case: &Case) -> (Report, Frame) {
    let (report, mut frames) = watch(case, false);
    (report, frames.pop().unwrap())
}

fn watch(case: &Case, all: bool) -> (Report, Vec<Frame>) {
    let mut pictures = Pictures {
        all,
        frames: Vec::new(),
    };
    let options = Options {
        blocks: 4,
        ..Options::default()
    };
    let report = case.observe(&options, &mut pictures).unwrap();
    (report, pictures.frames)
}

/// The aorta of OpenLB's example, if its surface is there. The case and the surface have to be
/// in one directory.
fn aorta(curved: bool) -> Option<Case> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vendors = std::env::var_os("OPENLB_DIR").map(PathBuf::from);
    let vendors = vendors.unwrap_or_else(|| root.join("vendors/openlb"));
    let surface = vendors.join("examples/turbulence/aorta3d/aorta3d.stl");
    if !surface.exists() {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("olb-aorta-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(surface, dir.join("aorta3d.stl")).unwrap();
    let file = dir.join("aorta3d.toml");
    let text = std::fs::read_to_string(root.join("cases/aorta/aorta3d.toml")).unwrap();
    assert!(text.contains("curved = true"));
    let text = text.replace("curved = true", &format!("curved = {curved}"));
    std::fs::write(&file, text).unwrap();
    let case = Case::from_file(&file).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    Some(case)
}

/// Flow rates after 0.5 s in OpenLB's example `aorta3d` with RESOLUTION = 20, in ml/s on both
/// sides of x = 0.222 m: at 0.247, 0.235 and 0.110 m along y. They are sums over the fluid
/// cells of a layer, because the planes of the example cover only a part of each outlet. The
/// inflow was changed to the one of our case: the ramp `PolynomialStartScale`, constant after
/// 0.5 s, and 1.1334 times the peak velocity, which gives the same flow rate.
const OPENLB: [(f64, [f64; 2]); 3] = [
    (156.4, [58.59, 15.89]),
    (144.4, [57.30, 16.74]),
    (19.4, [33.84, 39.60]),
];

/// The same with walls that bounce back, in both programs (`BOUZIDI_ENABLED` is false).
const OPENLB_STEPS: [(f64, [f64; 2]); 3] = [
    (156.4, [59.20, 16.36]),
    (144.4, [58.78, 16.80]),
    (19.4, [38.22, 37.77]),
];

/// Flow in ml/s downwards through the sections of `theirs`, on both sides of the middle,
/// compared with them: the sum within 3 %, the share of the first side within `share`.
fn branches(curved: bool, theirs: [(f64, [f64; 2]); 3], share: f64) -> Option<Report> {
    let Some(case) = aorta(curved) else {
        println!("skipped: the surface belongs to OpenLB, which is not in vendors/");
        return None;
    };
    let (report, frames) = watch(&case, true);
    println!(
        "wall shear stress, mean and largest: {:?} Pa",
        report.wall_shear
    );
    println!("beside the wall: {:?} Pa", report.wall_shear_beside);
    let [nx, ny, nz] = frames[0].size;
    let flow = |f: &Frame, y: usize| {
        let mut q = [0.0; 2];
        for (z, x) in (0..nz).flat_map(|z| (0..nx).map(move |x| (z, x))) {
            let branch = usize::from(x as f64 * f.spacing > 0.024);
            let u = f64::from(f.velocity[(z * ny + y) * nx + x][1]);
            q[branch] -= u * f.spacing * f.spacing * 1e6;
        }
        q
    };
    for f in &frames {
        let [a, b] = flow(f, 2);
        println!("{:.2} s: out {a:.2} and {b:.2} ml/s", f.time);
    }
    let f = frames.iter().find(|f| f.time > 0.499).unwrap();
    for (mm, theirs) in theirs {
        let ours = flow(f, (mm * 1e-3 / f.spacing).round() as usize);
        println!("{mm} mm: {ours:.2?} ml/s, OpenLB {theirs:.2?}");
        let (total, their_total) = (ours[0] + ours[1], theirs[0] + theirs[1]);
        assert!((total / their_total - 1.0).abs() < 0.03, "{mm} mm");
        let (part, their_part) = (ours[0] / total, theirs[0] / their_total);
        assert!((part - their_part).abs() < share, "{mm} mm: {part}");
    }
    // what comes in goes out
    let sum = |y: usize| flow(f, y).iter().sum::<f64>();
    assert!((sum(2) / sum(ny - 3) - 1.0).abs() < 0.01);
    Some(report)
}

/// H1. The flow through the aorta of OpenLB's example, and the share of the blood that takes
/// each branch, on a grid of the same spacing. With curved walls the branches differ by 3.5 %
/// of the inflow: OpenLB's walls after Bouzidi send 46 % through the first branch, ours 50 %.
/// On a grid twice as fine OpenLB sends 50.5 % through it (F45).
#[test]
#[ignore = "physics"]
fn blood_divides_between_the_branches() {
    branches(true, OPENLB, 0.05);
}

/// With walls that bounce back the two programs agree: half of the blood takes each branch.
/// So the difference above lies in the treatment of curved walls, where a branch is nine
/// cells wide.
#[test]
#[ignore = "physics"]
fn blood_divides_alike_between_stair_step_walls() {
    let Some(report) = branches(false, OPENLB_STEPS, 0.015) else {
        return;
    };
    // OpenLB's functor gives a mean of 0.683 Pa and a largest value of 4.23 Pa on its wall
    // cells. It takes the stress of the fluid cell beside the wall; ours extrapolates to the
    // wall, so it is higher. Measured: 1.055 and 5.98 Pa. The bounds only keep it there.
    let [mean, top] = report.wall_shear.unwrap();
    assert!(
        (0.95..1.2).contains(&mean) && (5.0..7.0).contains(&top),
        "{mean} {top}"
    );
    // Measured as upstream does, per wall cell and without the step to the wall: 0.774 and
    // 4.54 Pa. The rest of the difference is not separated.
    let [mean, top] = report.wall_shear_beside.unwrap();
    assert!(
        (0.68..0.85).contains(&mean) && (4.0..5.0).contains(&top),
        "{mean} {top}"
    );
}

/// Flow rate through a section normal to x, m³/s, and the largest velocity there, m/s.
fn section(f: &Frame, x: usize) -> (f64, f64) {
    let [nx, ny, nz] = f.size;
    let u = (0..ny * nz).map(|k| f64::from(f.velocity[k * nx + x][0]));
    let peak = u.clone().fold(0.0, f64::max);
    (u.sum::<f64>() * f.spacing * f.spacing, peak)
}

/// H3. The published peak is 0.76 m/s at the sudden expansion: section 3.1 of a lattice
/// Boltzmann study of the same nozzle, arXiv:2204.10566. The measurements of the FDA are not
/// compared yet.
#[test]
#[ignore = "physics"]
fn flow_through_the_nozzle() {
    let (report, f) = run(&Case::from_toml(NOZZLE).unwrap());
    println!("{} steps, residual {:.1e}", report.steps, report.residual);
    let at = |mm: f64| section(&f, (mm * 1e-3 / f.spacing) as usize);
    for mm in [2.0, 10.0, 20.0, 33.0, 50.0, 70.0, 72.7, 80.0, 90.0] {
        let (q, peak) = at(mm);
        println!("{mm} mm: {q:.3e} m³/s, peak {peak:.4} m/s");
        // what comes in goes through every section
        assert!((q / 5.21e-6 - 1.0).abs() < 0.035, "{mm} mm: {q:e}");
    }
    let (_, peak) = at(72.7);
    assert!((peak / 0.76 - 1.0).abs() < 0.04, "{peak}");
    // the jet is still one at the end of the domain, where the pipe is three times as wide
    assert!(at(90.0).1 > 0.8 * peak);
}

/// The pipe has the volume of its formula, and the round inflow brings what it should.
#[test]
fn a_round_inflow_and_a_revolution() {
    let text = r#"
name = "pipe"
lattice = "D3Q19"
[physics]
length = 0.01
velocity = 0.02
viscosity = 1e-5
density = 1000.0
[numerics]
resolution = 12
lattice_velocity = 0.05
collision = "bgk"
[domain]
size = [0.02, 0.012, 0.012]
[vessel]
shape = "revolution"
from = [0.0, 0.006, 0.006]
profile = [[0.0, 0.005], [0.02, 0.005]]
curved = true
[[opening]]
face = "x-"
velocity = [0.02, 0.0, 0.0]
profile = "round"
[[opening]]
face = "x+"
pressure = 0.0
[run]
max_time = 0.002
interval = 0.002
"#;
    let case = Case::from_toml(text).unwrap();
    let dx: f64 = 0.01 / 12.0;
    let area = std::f64::consts::PI * 0.005 * 0.005;
    let volume = case.check().unwrap().fluid_cells as f64 * dx.powi(3);
    // the outermost cells along x are openings
    let exact = area * (0.02 - dx);
    assert!((volume / exact - 1.0).abs() < 0.03, "{volume} {exact}");
    let (_, f) = run(&case);
    let (q, peak) = section(&f, 0);
    assert!((q / (0.01 * area) - 1.0).abs() < 0.03, "{q}");
    assert!((peak / 0.02 - 1.0).abs() < 0.02, "{peak}");
    // a profile that goes back, or a lattice of two dimensions, is an error of the user
    let back = text.replace("[0.02, 0.005]", "[-0.02, 0.005]");
    assert!(Case::from_toml(&back).unwrap().check().is_err());
    let none = text.replace("[[0.0, 0.005], [0.02, 0.005]]", "[]");
    assert!(Case::from_toml(&none).unwrap().check().is_err());
}
