// SPDX-License-Identifier: GPL-3.0-or-later
//! Liquids with a free surface in case files.

use olb_case::{Case, Frame, Observer, Options};

const SLOSHING: &str = include_str!("../../../cases/sloshing2d.toml");

/// Keeps every picture, with all cells.
#[derive(Default)]
struct Pictures(Vec<Frame>);
impl Observer for Pictures {
    fn frame_cells(&self) -> usize {
        1 << 24
    }
    fn wants_frame(&mut self) -> bool {
        true
    }
    fn frame(&mut self, f: Frame) {
        self.0.push(f);
    }
}

fn watch(case: &Case, blocks: usize) -> Vec<Frame> {
    let mut pictures = Pictures::default();
    let options = Options {
        blocks,
        ..Options::default()
    };
    case.observe(&options, &mut pictures).unwrap();
    pictures.0
}

/// Liquid in a picture, in cells.
fn volume(f: &Frame) -> f64 {
    f.liquid.iter().map(|&v| f64::from(v)).sum()
}

/// A column of liquid in a corner of a box, which collapses.
fn dam(more: &str) -> Result<Case, olb_case::CaseError> {
    Case::from_toml(&format!(
        r#"
name = "dam"
lattice = "D2Q9"
[physics]
length = 0.05
velocity = 1.0
viscosity = 1e-4
acceleration = [0.0, -9.81, 0.0]
[numerics]
resolution = 25
lattice_velocity = 0.05
collision = "bgk"
[domain]
size = [0.1, 0.05]
[liquid]
box = [{{ from = [0.0, 0.0], to = [0.03, 0.04] }}]
[run]
max_time = 0.1
interval = 0.01
{more}
"#
    ))
}

#[test]
fn a_column_collapses_and_keeps_its_liquid() {
    let frames = watch(&dam("").unwrap(), 1);
    let (first, last) = (&frames[0], frames.last().unwrap());
    // 15 by 20 cells at the start
    assert!(
        (volume(first) / 300.0 - 1.0).abs() < 0.02,
        "{}",
        volume(first)
    );
    assert!((volume(last) / volume(first) - 1.0).abs() < 1e-3);
    // the liquid has reached cells beyond the column
    let [nx, _, _] = last.size;
    let floor = |f: &Frame| (0..nx).filter(|&x| f.liquid[nx + x] > 0.5).count();
    assert!(
        floor(last) > floor(first) + 3,
        "{} {}",
        floor(first),
        floor(last)
    );
    // blocks do not change the bits
    let other = watch(&dam("").unwrap(), 3);
    let bits = |f: &Frame| -> Vec<u32> { f.liquid.iter().map(|v| v.to_bits()).collect() };
    assert!(bits(other.last().unwrap()) == bits(last));
}

#[test]
fn what_a_liquid_cannot_be_combined_with() {
    let refused = |more: &str| dam(more).and_then(|c| c.check()).unwrap_err().to_string();
    let opening = "[[opening]]\nface = \"x+\"\npressure = 0.0";
    assert!(refused(opening).contains("liquid"));
    let text = |old: &str, new: &str| {
        let case = Case::from_toml(&SLOSHING.replace(old, new));
        case.and_then(|c| c.check()).unwrap_err().to_string()
    };
    assert!(text("[0.0, -9.81, 0.0]", "[1.0, -9.81, 0.0]").contains("axis"));
    assert!(text("periodic = [\"x\"]", "periodic = [\"y\"]").contains("periodic"));
    assert!(text("level = 0.040\n", "").contains("liquid"));
}

/// Small waves on a liquid of depth h have ω² = g k tanh(k h); viscosity damps them at the
/// rate 2 ν k², which lowers the frequency a little.
#[test]
#[ignore = "physics"]
fn a_standing_wave_has_the_frequency_of_small_waves() {
    let frames = watch(&Case::from_toml(SLOSHING).unwrap(), 2);
    let k = std::f64::consts::TAU / 0.128;
    // the part of the surface that has the shape of the wave, in cells
    let wave = |f: &Frame| -> f64 {
        let [nx, ny, _] = f.size;
        let column = |x: usize| {
            (0..ny)
                .map(|y| f64::from(f.liquid[y * nx + x]))
                .sum::<f64>()
        };
        let shape = |x: usize| (k * (f.origin[0] + x as f64 * f.spacing)).cos();
        (0..nx).map(|x| column(x) * shape(x)).sum::<f64>() * 2.0 / nx as f64
    };
    assert!((wave(&frames[0]) - 4.0).abs() < 0.1, "{}", wave(&frames[0]));
    let mut crossings = Vec::new();
    for pair in frames.windows(2) {
        let (before, now) = (wave(&pair[0]), wave(&pair[1]));
        if before * now < 0.0 {
            let part = before / (before - now);
            crossings.push(pair[0].time + part * (pair[1].time - pair[0].time));
        }
    }
    println!("{crossings:?}");
    assert!(crossings.len() >= 3);
    let last = crossings.len() - 1;
    let measured = std::f64::consts::PI * last as f64 / (crossings[last] - crossings[0]);
    let damping = 2.0 * 1.834e-4 * k * k;
    let exact = (9.81 * k * (k * 0.040).tanh() - damping * damping).sqrt();
    println!("measured {measured:.3} rad/s, exact {exact:.3}");
    assert!((measured / exact - 1.0).abs() < 0.03);
    let (first, end) = (volume(&frames[0]), volume(frames.last().unwrap()));
    assert!((end / first - 1.0).abs() < 1e-3);
}
