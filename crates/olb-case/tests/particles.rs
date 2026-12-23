// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases with particles.

use olb_case::{Case, Options};

const DEPOSITION: &str = include_str!("../../../cases/deposition2d.toml");

/// One half of the particles reaches the floor, the other half the outlet; see the case file.
#[test]
fn particles_sink_in_a_channel() {
    let coarse = DEPOSITION.replace("resolution = 40", "resolution = 20");
    let case = Case::from_toml(&coarse).unwrap();
    let dir = std::env::temp_dir().join(format!("olb-particles-{}", std::process::id()));
    let options = Options {
        output: Some(dir.clone()),
        ..Options::default()
    };
    let report = case.run(&options, &mut |_| {}).unwrap();
    let p = report.particles.unwrap();
    println!("{p:?}");
    assert_eq!(p.count, 2000);
    assert_eq!(p.moving, 0);
    assert_eq!(p.escaped[0], 0);
    assert_eq!(p.deposited + p.escaped[1], 2000);
    let share = p.deposited as f64 / 2000.0;
    assert!((share - 0.5).abs() < 0.02, "{share}");
    let table = std::fs::read_to_string(dir.join("deposition2d_particles.csv")).unwrap();
    assert_eq!(table.lines().count(), 2001);
    assert_eq!(table.matches(",deposited,").count(), p.deposited);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_particles_need() {
    let refused = |from: &str, to: &str| {
        let case = Case::from_toml(&DEPOSITION.replace(from, to)).unwrap();
        case.check().unwrap_err().to_string()
    };
    assert!(refused("radius = 1e-4", "radius = 0.0").contains("particles"));
    assert!(refused("count = 2000", "count = 0").contains("1 to 10 million"));
    assert!(refused("to = [0.2, 1.0]", "to = [0.2]").contains("coordinates"));
}
