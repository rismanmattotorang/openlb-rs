// SPDX-License-Identifier: GPL-3.0-or-later
//! Fluids beyond water: blood, creams and heated air against analytic solutions and
//! published data (gates H4, H6, B1 and C7), and the files that a case may name.
//! The `#[ignore]`d tests take a minute; `cargo xtask gate` runs them in release mode.

use olb_case::{Case, Frame, Observer, Options, Part, Report};
use olb_geometry::{Mask, Point};
use std::path::{Path, PathBuf};

const BLOOD: &str = include_str!("../../../cases/blood_channel2d.toml");
const CREAM: &str = include_str!("../../../cases/cream_pipe3d.toml");
const HEATED: &str = include_str!("../../../cases/natural_convection2d.toml");
const CHANNEL: &str = include_str!("../../../cases/heated_channel2d.toml");

fn run(text: &str, resolution: usize) -> Report {
    let case = Case::from_toml(text).unwrap().with_resolution(resolution);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    pool.unwrap()
        .install(|| case.run(&Options::default(), &mut |_| {}))
        .unwrap()
}

fn l2(text: &str, resolution: usize) -> f64 {
    let report = run(text, resolution);
    assert!(report.converged, "residual {:e}", report.residual);
    let e = report.error.expect("the case has a reference").l2;
    println!("resolution {resolution}: relative L2 error {e:.3e}");
    e
}

fn carreau() -> String {
    let (start, rest) = BLOOD.split_once("[rheology]").unwrap();
    let (_, rest) = rest.split_once("[numerics]").unwrap();
    // Y. I. Cho and K. R. Kensey, Biorheology 28 (1991)
    let law = "[rheology]\nmodel = \"carreau_yasuda\"\nviscosity_rest = 0.056\n\
               viscosity_infinite = 0.00345\ntime = 3.313\nexponent = 0.3568\n\n[numerics]";
    format!("{start}{law}{rest}")
}

/// H4. The wall is half a cell from the fluid, so the error falls with the grid.
#[test]
#[ignore = "physics"]
fn blood_between_plates() {
    for (name, text) in [("casson", BLOOD.to_string()), ("carreau", carreau())] {
        println!("{name}");
        let (coarse, fine) = (l2(&text, 20), l2(&text, 40));
        // the plug, or the tail of the viscosity law, leaves an error that no grid removes
        assert!(fine < 5e-3 && fine < coarse, "{coarse:e} {fine:e}");
    }
}

/// B1. A curved wall on the cells of a pipe.
#[test]
#[ignore = "physics"]
fn cream_in_a_pipe() {
    let (coarse, fine) = (l2(CREAM, 20), l2(CREAM, 32));
    assert!(fine < 0.02 && coarse > 1.4 * fine, "{coarse:e} {fine:e}");
}

/// C7: both velocity peaks and the Nusselt number.
#[test]
#[ignore = "physics"]
fn a_heated_cavity() {
    let e = run(HEATED, 64);
    assert!(e.converged);
    let e = e.error.unwrap();
    println!("rms error {:.3e}, largest {:.3e}", e.l2, e.linf);
    assert!(e.linf < 0.01, "{:e}", e.linf);
}

/// Keeps the last picture of a run.
struct Last(Option<Frame>);
impl Observer for Last {
    fn frame_cells(&self) -> usize {
        1 << 20
    }
    fn frame(&mut self, f: Frame) {
        self.0 = Some(f);
    }
}

/// The numbers of the cavity do not tell a flow from its mirror image, so: hot air rises.
#[test]
fn hot_air_rises() {
    let text = HEATED.replace("max_time", "max_time = 0.5 #");
    let case = Case::from_toml(&text).unwrap().with_resolution(16);
    let mut last = Last(None);
    case.observe(&Options::default(), &mut last).unwrap();
    let f = last.0.unwrap();
    let [nx, ny, _] = f.size;
    let up = |x: usize| f.velocity[ny / 2 * nx + x][1];
    assert!(up(2) > 0.0 && up(nx - 3) < 0.0, "{} {}", up(2), up(nx - 3));
}

/// Without a flow only the temperature can tell when a case is finished.
#[test]
fn heat_in_a_fluid_at_rest() {
    let text = "name = \"slab\"\nlattice = \"D2Q9\"\n\
        [physics]\nlength = 1.0\nvelocity = 0.01\nviscosity = 0.01\n\
        [numerics]\nresolution = 16\nrelaxation_time = 0.8\ncollision = \"bgk\"\n\
        [domain]\nsize = [1.0, 0.25]\nperiodic = [\"y\"]\nwalls = \"local\"\n\
        [heat]\ndiffusivity = 0.01\ninitial = 280.0\n\
        [[heat.wall]]\nface = \"x-\"\ntemperature = 300.0\n\
        [[heat.wall]]\nface = \"x+\"\ntemperature = 280.0\n\
        [run]\nmax_time = 1000.0\ninterval = 1.0\nresidual = 1e-7\nseries = true\n";
    let dir = Dir::new("slab");
    let options = Options {
        output: Some(dir.join("out")),
        ..Default::default()
    };
    let report = Case::from_toml(text).unwrap().run(&options, &mut |_| {});
    let report = report.unwrap();
    // the slowest mode decays with L²/(π² α), about ten seconds
    assert!(report.converged, "{report:?}");
    let series = dir.join("out/slab.zarr");
    let last = |name: &str, tail: &str| {
        let n = std::fs::read_dir(series.join(name).join("c"))
            .unwrap()
            .count();
        std::fs::read(series.join(name).join(format!("c/{}{tail}", n - 1))).unwrap()
    };
    let time = f64::from_le_bytes(last("time", "").try_into().unwrap());
    assert!(time > 50.0 && time < 1000.0, "{time}");
    let t = last("temperature", "/0/0/0");
    let kelvin: Vec<f32> = (t.as_chunks::<4>().0.iter())
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let middle = kelvin[kelvin.len() / 17 * 8];
    assert!((middle - 290.0).abs() < 0.01, "{middle}");
}

/// An insulated block between a warm and a cold wall: the heat goes around it. By symmetry the
/// middle keeps the mean temperature; before the block the fluid is warmer than without it.
#[test]
fn heat_around_an_insulated_block() {
    let text = "name = \"block\"\nlattice = \"D2Q9\"\n\
        [physics]\nlength = 1.0\nvelocity = 0.01\nviscosity = 0.01\n\
        [numerics]\nresolution = 16\nrelaxation_time = 0.8\ncollision = \"bgk\"\n\
        [domain]\nsize = [1.0, 1.0]\nwalls = \"local\"\n\
        [[obstacle]]\nshape = \"cuboid\"\norigin = [0.375, 0.25, 0.0]\nsize = [0.25, 0.5, 0.0]\n\
        [heat]\ndiffusivity = 0.01\ninitial = 290.0\n\
        [[heat.wall]]\nface = \"x-\"\ntemperature = 300.0\n\
        [[heat.wall]]\nface = \"x+\"\ntemperature = 280.0\n\
        [run]\nmax_time = 2000.0\ninterval = 1.0\nresidual = 1e-8\nseries = true\n";
    let dir = Dir::new("block");
    let options = Options {
        output: Some(dir.join("out")),
        ..Default::default()
    };
    let report = Case::from_toml(text).unwrap().run(&options, &mut |_| {});
    assert!(report.unwrap().converged);
    let series = dir.join("out/block.zarr/temperature/c");
    let n = std::fs::read_dir(&series).unwrap().count();
    let t = std::fs::read(series.join(format!("{}/0/0/0", n - 1))).unwrap();
    let kelvin: Vec<f32> = (t.as_chunks::<4>().0.iter())
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(kelvin.len(), 17 * 17);
    // the first axis runs slowest in the series
    let at = |x: usize, y: usize| f64::from(kelvin[x * 17 + y]);
    // above the block, on the middle line
    assert!((at(8, 14) - 290.0).abs() < 0.01, "{}", at(8, 14));
    // mirror images about the middle
    assert!((at(3, 8) + at(13, 8) - 580.0).abs() < 0.01);
    // A slab without the block would have 300 − 20 · 4/16 = 295 K in its fifth column. The
    // block holds the heat back: it is warmer there, and warmest right before the block.
    assert!(
        at(4, 14) > 295.5 && at(4, 8) > at(4, 14) + 1.0,
        "{} {}",
        at(4, 8),
        at(4, 14)
    );
}

/// Heat with openings: warm fluid between two cooler plates. Behind the thermal entry the
/// difference to the plates falls as exp(−b x), with b H = 0.29891 at Pe = 50 (the lowest
/// eigenvalue of the Graetz problem with conduction along the channel). The outflow must not
/// disturb that up to a few cells before it.
#[test]
#[ignore = "physics"]
fn heat_leaves_through_an_opening() {
    let text = CHANNEL.replace("interval = 1.0", "interval = 1.0\nseries = true");
    let dir = Dir::new("heated_channel");
    let options = Options {
        output: Some(dir.join("out")),
        ..Default::default()
    };
    let report = Case::from_toml(&text).unwrap().run(&options, &mut |_| {});
    let report = report.unwrap();
    println!("{} steps, residual {:e}", report.steps, report.residual);
    assert!(report.converged);
    let series = dir.join("out/heated_channel2d.zarr/temperature/c");
    let n = std::fs::read_dir(&series).unwrap().count();
    // the file holds pieces of 64 cells along x; the last one is filled up
    let mut kelvin = Vec::new();
    for piece in 0..3 {
        let t = std::fs::read(series.join(format!("{}/{piece}/0/0", n - 1))).unwrap();
        kelvin.extend((t.as_chunks::<4>().0.iter()).map(|b| f32::from_le_bytes(*b)));
    }
    kelvin.truncate(161 * 21);
    assert_eq!(kelvin.len(), 161 * 21);
    // mean over the section, weighted with the parabola of the flow
    let bulk = |x: usize| {
        let part = |y: usize| (y * (20 - y)) as f64;
        let sum: f64 = (0..21)
            .map(|y| part(y) * (f64::from(kelvin[x * 21 + y]) - 300.0))
            .sum();
        sum / (0..21).map(part).sum::<f64>()
    };
    for x in (0..=160).step_by(20) {
        println!("x = {} H: {:.4} K above the plates", x / 20, bulk(x));
    }
    let rate = |from: usize, to: usize| (bulk(from) / bulk(to)).ln() / ((to - from) as f64 / 20.0);
    let (inner, last) = (rate(80, 140), rate(140, 158));
    println!("b H = {inner:.5} between 4 H and 7 H, {last:.5} before the outflow; exact 0.29891");
    assert!((inner / 0.29891 - 1.0).abs() < 0.02, "{inner}");
    assert!((last / 0.29891 - 1.0).abs() < 0.03, "{last}");
    // the cells of the outflow show the temperature of the fluid before them
    assert_eq!(kelvin[160 * 21 + 10], kelvin[159 * 21 + 10]);
}

/// What heat needs from openings.
#[test]
fn heat_and_openings() {
    let (start, rest) = CHANNEL.split_once("[heat]").unwrap();
    let no_heat = format!(
        "{start}[numerics]{}",
        rest.split_once("[numerics]").unwrap().1
    );
    let e = Case::from_toml(&no_heat).unwrap().check().unwrap_err();
    assert!(e.to_string().contains("needs the section [heat]"), "{e}");
    let without = CHANNEL.replace("temperature = 310.0\n", "");
    let e = Case::from_toml(&without).unwrap().check().unwrap_err();
    assert!(e.to_string().contains("needs a temperature"), "{e}");
}

/// A law that the lattice cannot follow must not turn into another fluid in silence.
#[test]
fn a_fluid_out_of_reach_is_refused() {
    let with = |consistency: f64| {
        let (start, rest) = BLOOD.split_once("[rheology]").unwrap();
        let (_, rest) = rest.split_once("[numerics]").unwrap();
        let law = format!("model = \"power_law\"\nconsistency = {consistency:e}\nexponent = 1.0");
        let text = format!("{start}[rheology]\n{law}\n\n[numerics]{rest}");
        Case::from_toml(&text).unwrap().check()
    };
    let named = |w: &[String]| w.iter().any(|w| w.starts_with("rheology"));
    assert!(!named(&with(3.5e-3).unwrap().warnings));
    for far in [1.0, 1e-7] {
        let e = with(far).unwrap_err().to_string();
        assert!(e.contains("relaxation time"), "{e}");
    }
    let report = run(BLOOD, 10);
    let held = report.viscosity_at_bound.unwrap();
    assert!(held < 0.3, "{held}");
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("olb-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl std::ops::Deref for Dir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A tube of 8 x 12 x 12 voxels of 1 mm, label 7 in a radius of 4 mm.
fn tube() -> Mask {
    let mut labels = Vec::new();
    for z in 0..12 {
        for y in 0..12 {
            let r = f64::hypot(f64::from(y) - 5.5, f64::from(z) - 5.5);
            labels.extend([if r < 4.0 { 7 } else { 3 }; 8]);
        }
    }
    Mask {
        size: [8, 12, 12],
        spacing: Point::new(1e-3, 1e-3, 1e-3),
        origin: Point::new(0.0, 0.0, 0.0),
        labels,
    }
}

const TUBE: &str = r#"
name = "tube"
lattice = "D3Q19"
[physics]
length = 8e-3
velocity = 0.01
viscosity = 1e-5
acceleration = [0.01, 0.0, 0.0]
[numerics]
resolution = 8
relaxation_time = 0.9
collision = "trt"
[domain]
size = [8e-3, 1.2e-2, 1.2e-2]
periodic = ["x"]
[vessel]
shape = "mask"
file = "scan/tube.nii"
label = 7
[run]
max_time = 0.5
interval = 0.05
series = true
"#;

/// H6: every fluid cell is a voxel of the vessel and the other way round. The flow runs, and
/// its time series has one entry per interval.
#[test]
fn a_mask_becomes_a_vessel() {
    let dir = Dir::new("mask");
    std::fs::create_dir(dir.join("scan")).unwrap();
    let file = std::fs::File::create(dir.join("scan/tube.nii")).unwrap();
    let mask = tube();
    olb_io::write_nifti(&mask, file).unwrap();
    let path = dir.join("tube.toml");
    std::fs::write(&path, TUBE).unwrap();
    let case = Case::from_file(&path).unwrap();
    let voxels = mask.labels.iter().filter(|&&l| l == 7).count();
    assert_eq!(case.check().unwrap().fluid_cells, voxels);

    // twice as many cells per axis, and the same body
    let fine = case.clone().with_resolution(16).check().unwrap();
    assert_eq!(fine.fluid_cells, 8 * voxels);

    let options = Options {
        output: Some(dir.join("out")),
        ..Default::default()
    };
    let report = case.run(&options, &mut |_| {}).unwrap();
    let series = dir.join("out/tube.zarr");
    assert!(report.files.contains(&series), "{:?}", report.files);
    let meta = std::fs::read_to_string(series.join("velocity/zarr.json")).unwrap();
    assert!(meta.contains("\"shape\": [10, "), "{meta}");
    // a second run must not mix its entries with the first
    assert!(case.run(&options, &mut |_| {}).is_err());
}

/// A case that arrives as text, for example over the network, cannot open files.
#[test]
fn only_a_file_can_name_files() {
    let e = Case::from_toml(TUBE).unwrap().check().unwrap_err();
    assert!(e.to_string().contains("scan/tube.nii"), "{e}");
    let dir = Dir::new("names");
    for bad in [
        "/etc/hosts",
        "../tube.nii",
        "scan/../../x",
        "",
        "missing.nii",
    ] {
        let path = dir.join("tube.toml");
        std::fs::write(&path, TUBE.replace("scan/tube.nii", bad)).unwrap();
        assert!(Case::from_file(&path).is_err(), "{bad}");
    }
    #[cfg(unix)]
    {
        let outside = Dir::new("outside");
        std::fs::write(outside.join("tube.nii"), [0; 400]).unwrap();
        std::os::unix::fs::symlink(&*outside, dir.join("link")).unwrap();
        let path = dir.join("tube.toml");
        std::fs::write(&path, TUBE.replace("scan", "link")).unwrap();
        let e = Case::from_file(&path).unwrap_err().to_string();
        assert!(e.contains("leads out"), "{e}");
    }
}

/// The preview has the cells that the check counts, also when it is thinned out.
#[test]
fn a_preview_shows_the_cells() {
    let text = include_str!("../../../cases/cylinder2d.toml");
    let case = Case::from_toml(text).unwrap().with_resolution(10);
    let (check, p) = (case.check().unwrap(), case.preview(1 << 24).unwrap());
    let count = |p: &olb_case::Preview, part| p.parts.iter().filter(|&&q| q == part).count();
    assert_eq!(p.size.iter().product::<usize>(), check.cells);
    assert_eq!(p.parts.len(), check.cells);
    assert_eq!(count(&p, Part::Fluid), check.fluid_cells);
    assert!(count(&p, Part::Opening) > 0 && count(&p, Part::Wall) > 0);
    assert!(count(&p, Part::Obstacle) > 0);

    let thin = case.preview(check.cells / 3).unwrap();
    assert_eq!(thin.size, p.size.map(|n| n.div_ceil(2)));
    assert_eq!(thin.spacing, 2.0 * p.spacing);
    for y in 0..thin.size[1] {
        for x in 0..thin.size[0] {
            let one = thin.parts[x + thin.size[0] * y];
            assert_eq!(one, p.parts[2 * x + p.size[0] * 2 * y]);
        }
    }
    let bytes = thin.to_bytes();
    assert_eq!(
        (&bytes[..4], bytes.len()),
        (&b"OLBG"[..], 52 + thin.parts.len())
    );
}

/// Each axis is where the format says: a box that lies at another place on each.
#[test]
fn a_preview_in_space_has_its_axes() {
    let text = include_str!("../../../cases/cavity3d.toml").to_string()
        + "\n[[obstacle]]\nshape = \"cuboid\"\norigin = [0.2, 0.4, 0.6]\nsize = [0.2, 0.1, 0.3]\n";
    let case = Case::from_toml(&text).unwrap().with_resolution(20);
    let p = case.preview(1 << 24).unwrap();
    let [nx, ny, _] = p.size;
    let mut sum = [0.0; 3];
    let mut n = 0.0;
    // a plain body acts like a wall; the walls of the box are its outermost cells
    for (k, _) in (p.parts.iter().enumerate()).filter(|(_, q)| **q == Part::Wall) {
        let at = [k % nx, k / nx % ny, k / (nx * ny)];
        if (0..3).any(|d| at[d] == 0 || at[d] + 1 == p.size[d]) {
            continue;
        }
        (0..3).for_each(|d| sum[d] += p.origin[d] + p.spacing * at[d] as f64);
        n += 1.0;
    }
    for (s, middle) in sum.iter().zip([0.3, 0.45, 0.75]) {
        assert!((s / n - middle).abs() < 0.03, "{:?}", sum.map(|s| s / n));
    }
}

/// The box of an STL file as an obstacle covers the same cells as the built-in box.
#[test]
fn an_stl_box_is_a_cuboid() {
    let dir = Dir::new("stl");
    let quads = [
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
        [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
        [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
    ];
    let mut stl = String::from("solid box\n");
    for q in quads {
        for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
            stl += "facet normal 0 0 0\nouter loop\n";
            t.iter()
                .for_each(|v: &[i32; 3]| stl += &format!("vertex {} {} {}\n", v[0], v[1], v[2]));
            stl += "endloop\nendfacet\n";
        }
    }
    std::fs::write(dir.join("box.stl"), stl + "endsolid box\n").unwrap();
    let common = r#"
name = "box"
lattice = "D3Q19"
[physics]
length = 1.0
velocity = 1.0
viscosity = 0.1
[numerics]
resolution = 10
relaxation_time = 0.6
collision = "bgk"
[domain]
size = [3.0, 3.0, 3.0]
[run]
max_time = 1.0
interval = 1.0
[[obstacle]]
"#;
    let count = |body: &str| {
        let path = dir.join("box.toml");
        std::fs::write(&path, format!("{common}{body}")).unwrap();
        Case::from_file(&path).unwrap().check().unwrap().fluid_cells
    };
    // cell centres are at odd multiples of 0.05: no one lies on the surface
    let stl = "shape = \"stl\"\nfile = \"box.stl\"\nunit = 1.0\noffset = [1.0, 0.7, 1.3]\n";
    let cuboid = "shape = \"cuboid\"\norigin = [1.0, 0.7, 1.3]\nsize = [1.0, 1.0, 1.0]\n";
    assert_eq!(count(stl), count(cuboid));
    assert_eq!(count(stl), 27000 - 1000);
    assert_eq!(count(&format!("{stl}curved = true\n")), 27000 - 1000);
}
