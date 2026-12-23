// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases with a finer grid in a box.

use olb_case::{Case, Frame, Observer, Options};

const CYLINDER: &str = include_str!("../../../cases/cylinder2d.toml");

fn drag(text: &str) -> f64 {
    let case = Case::from_toml(text).unwrap();
    let report = case.run(&Options::default(), &mut |_| {}).unwrap();
    println!(
        "{} steps, residual {:.1e}, {:?}",
        report.steps, report.residual, report.force
    );
    report.force.unwrap().drag
}

const CHANNEL: &str = r#"
name = "channel"
lattice = "D2Q9"
[physics]
length = 1.0
velocity = 1.0
viscosity = 0.1
acceleration = [0.8, 0.0, 0.0]
[numerics]
resolution = 16
relaxation_time = 0.8
collision = "bgk"
[domain]
size = [1.0, 1.0]
periodic = ["x"]
[run]
max_time = 20.0
interval = 5.0
"#;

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

fn picture(text: &str) -> Frame {
    let mut last = Last::default();
    let case = Case::from_toml(text).unwrap();
    case.observe(&Options::default(), &mut last).unwrap();
    last.0.unwrap()
}

/// A flow that does not change along the channel passes a finer grid in its middle. The
/// picture of the coarse grid shows the finer one where it lies.
#[test]
fn a_channel_with_a_finer_part() {
    let part = "[refine]\nfrom = [0.25, 0.25]\nto = [0.75, 0.75]\n";
    let (plain, refined) = (picture(CHANNEL), picture(&format!("{CHANNEL}{part}")));
    assert_eq!(plain.size, refined.size);
    let peak = plain.velocity.iter().map(|u| u[0]).fold(0.0, f32::max);
    assert!(peak > 0.9, "{peak}");
    let apart = (plain.velocity.iter().zip(&refined.velocity))
        .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
        .fold(0.0, f32::max);
    println!("peak {peak}, largest difference {apart}");
    assert!(apart < 0.01 * peak, "{apart}");
}

#[test]
fn what_a_finer_grid_needs() {
    let refused = |more: &str| {
        let case = Case::from_toml(&format!("{CHANNEL}{more}")).unwrap();
        let run = case.run(&Options::default(), &mut |_| {});
        case.check().and(run).unwrap_err().to_string()
    };
    // too close to a wall, too small, and on an obstacle
    assert!(refused("[refine]\nfrom = [0.25, 0.0]\nto = [0.75, 0.5]\n").contains("two cells"));
    assert!(refused("[refine]\nfrom = [0.25, 0.25]\nto = [0.5, 0.75]\n").contains("six cells"));
    let body = "[[obstacle]]\nshape = \"sphere\"\ncenter = [0.25, 0.5, 0.0]\nradius = 0.1\n";
    let on = format!("[refine]\nfrom = [0.25, 0.25]\nto = [0.75, 0.75]\n{body}");
    assert!(refused(&on).contains("closer than two cells"));
    let series = "[refine]\nfrom = [0.25, 0.25]\nto = [0.75, 0.75]\n";
    let with = CHANNEL.replace("interval = 5.0", "interval = 5.0\nseries = true");
    let case = Case::from_toml(&format!("{with}{series}")).unwrap();
    assert!(case.check().unwrap_err().to_string().contains("refine"));
}

/// The drag of the cylinder of Schäfer and Turek on a coarse grid, with and without a finer
/// grid around the cylinder, and on a grid that is as fine everywhere.
#[test]
#[ignore = "physics"]
fn a_finer_grid_around_a_cylinder() {
    let coarse = CYLINDER.replace("resolution = 20", "resolution = 10");
    let part = format!("{coarse}\n[refine]\nfrom = [0.08, 0.08]\nto = [0.45, 0.33]\n");
    let (plain, refined, fine) = (drag(&coarse), drag(&part), drag(CYLINDER));
    println!("drag: coarse {plain:.4}, with a finer part {refined:.4}, fine {fine:.4}");
    assert!((refined - fine).abs() < 0.5 * (plain - fine).abs());
}
