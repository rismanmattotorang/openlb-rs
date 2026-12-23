// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases with two fluids.

use olb_case::{Case, Frame, Observer, Options};

const DROP: &str = include_str!("../../../cases/drop2d.toml");

/// Keeps the last picture, with all cells.
#[derive(Default)]
struct Last(Option<Frame>);
impl Observer for Last {
    fn frame_cells(&self) -> usize {
        1 << 20
    }
    fn frame(&mut self, f: Frame) {
        self.0 = Some(f);
    }
}

/// C9 in a case: the pressure in a drop within 4 % of Young and Laplace, and the amount of the
/// second fluid stays.
#[test]
#[ignore = "physics"]
fn young_laplace() {
    let case = Case::from_toml(DROP).unwrap();
    let mut last = Last::default();
    let report = case.observe(&Options::default(), &mut last).unwrap();
    let (f, fluids) = (last.0.unwrap(), report.fluids.unwrap());
    let n = f.size[0];
    assert_eq!(f.liquid.len(), n * n);
    let jump = f64::from(f.pressure[n / 2 * n + n / 2] - f.pressure[0]);
    // the radius after the start, from the area. Away from the rim a cell counts as full or
    // empty: the smooth rim alone would add π²α²/3 to the square of the radius.
    let full = |s: f32| (0.5 - (1.0 - 2.0 * f64::from(s)) / 1.6).clamp(0.0, 1.0);
    let area: f64 = f.liquid.iter().map(|&s| full(s)).sum::<f64>() / (n * n) as f64;
    let radius = (area / std::f64::consts::PI).sqrt();
    let ratio = jump * radius / 5.2083333e-5;
    println!("radius {radius:.4} m, pressure jump {jump:.4e} Pa, {ratio:.4} of theory; {fluids:?}");
    assert!((ratio - 1.0).abs() < 0.04, "{ratio}");
    assert!((fluids.share / fluids.share_at_start - 1.0).abs() < 1e-6);
    assert!((fluids.share - std::f64::consts::PI / 16.0).abs() < 0.01);
}

/// The file of a short run names the second fluid; boxes count like drops.
#[test]
fn two_fluids_run() {
    let short = DROP.replace("max_time = 166.7", "max_time = 1.0");
    let boxed = short.replace(
        "[[fluids.drop]]\ncenter = [0.5, 0.5, 0.0]\nradius = 0.25",
        "[[fluids.box]]\nfrom = [0.25, 0.25]\nto = [0.75, 0.75]",
    );
    assert_ne!(short, boxed);
    let case = Case::from_toml(&boxed).unwrap();
    let dir = std::env::temp_dir().join(format!("olb-phases-{}", std::process::id()));
    let options = Options {
        output: Some(dir.clone()),
        ..Options::default()
    };
    let report = case.run(&options, &mut |_| {}).unwrap();
    let fluids = report.fluids.unwrap();
    assert!((fluids.share_at_start - 0.25).abs() < 0.01, "{fluids:?}");
    assert!((fluids.share / fluids.share_at_start - 1.0).abs() < 1e-9);
    let image = std::fs::read(dir.join("drop2d.vti")).unwrap();
    assert!(image.windows(12).any(|w| w == b"second_fluid"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_two_fluids_need() {
    let refused = |from: &str, to: &str| {
        let case = Case::from_toml(&DROP.replace(from, to)).unwrap();
        let run = case.run(&Options::default(), &mut |_| {});
        case.check().and(run).unwrap_err().to_string()
    };
    assert!(refused("tension = 5.2083333e-5", "tension = 0.0").contains("fluids"));
    assert!(refused("tension = 5.2083333e-5", "tension = 1.0").contains("too much"));
    assert!(refused("collision = \"bgk\"", "collision = \"trt\"").contains("bgk"));
    assert!(refused("radius = 0.25", "radius = -1.0").contains("fluids"));
}
