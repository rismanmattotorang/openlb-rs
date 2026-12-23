// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases with rigid bodies.

use olb_case::{Case, Options};

const DISC: &str = include_str!("../../../cases/sinking_disc2d.toml");

/// The disc reaches the velocity of Faxén's drag; see the case file.
#[test]
#[ignore = "physics"]
fn a_disc_sinks_between_walls() {
    let case = Case::from_toml(DISC).unwrap();
    let report = case.run(&Options::default(), &mut |_| {}).unwrap();
    let b = &report.bodies[0];
    println!("{b:?}");
    assert!((b.velocity[0] / 0.05 - 1.0).abs() < 0.05);
    assert!((b.position[1] - 0.5).abs() < 1e-6 && b.spin[2].abs() < 1e-6);
    // its weight in the fluid balances the drag
    let weight = (2.0 - 1.0) * std::f64::consts::PI * 0.01 * 2.6320;
    assert!((b.force[0] / -weight - 1.0).abs() < 0.01, "{}", b.force[0]);
}

/// The start of the fall, the table of the path, and a body that is driven.
#[test]
fn bodies_move() {
    let short = DISC.replace("max_time = 6.25", "max_time = 0.25");
    let case = Case::from_toml(&short).unwrap();
    let dir = std::env::temp_dir().join(format!("olb-bodies-{}", std::process::id()));
    let options = Options {
        output: Some(dir.clone()),
        ..Options::default()
    };
    let report = case.run(&options, &mut |_| {}).unwrap();
    let b = &report.bodies[0];
    assert!(b.velocity[0] > 0.0 && b.velocity[0] < 0.05 && b.position[0] > 1.75);
    let table = std::fs::read_to_string(dir.join("sinking_disc2d_bodies.csv")).unwrap();
    assert_eq!(table.lines().count(), 2);
    std::fs::remove_dir_all(&dir).unwrap();

    let driven = short.replace("density = 2.0", "spin = [0.0, 0.0, 1.0]");
    let report = Case::from_toml(&driven).unwrap();
    let report = report.run(&Options::default(), &mut |_| {}).unwrap();
    let b = &report.bodies[0];
    assert!((b.position[0] - 1.75).abs() < 1e-12 && b.velocity == [0.0; 3]);
    assert!((b.spin[2] - 1.0).abs() < 1e-12);
    // the fluid holds it back
    assert!(b.torque[2] < 0.0);
}

#[test]
fn what_bodies_need() {
    let refused = |from: &str, to: &str| {
        let case = Case::from_toml(&DISC.replace(from, to)).unwrap();
        case.check().unwrap_err().to_string()
    };
    assert!(refused("radius = 0.1", "").contains("a radius or a size"));
    assert!(refused("density = 2.0", "").contains("either a density"));
    assert!(refused("density = 2.0", "density = 2.0\nspin = [0.0, 0.0, 1.0]").contains("either"));
    assert!(refused("collision = \"bgk\"", "collision = \"trt\"").contains("bgk only"));
}
