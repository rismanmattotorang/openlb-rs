// SPDX-License-Identifier: GPL-3.0-or-later
//! Studies of cases with uncertain inputs.

use olb_case::Options;
use olb_uq::{StudyError, study};

const DEPOSITION: &str = include_str!("../../../cases/deposition2d.toml");

/// The share of the particles that reaches the floor, with a gravity known within a fifth:
/// the exact share s solves s² (3 − 2 s) = g / (2 g₀).
#[test]
#[ignore = "physics"]
fn deposition_with_uncertain_gravity() {
    let g0 = 8341.675;
    let plan = format!(
        "[uncertainty]\npoints = 3\n[[uncertainty.input]]\nkey = \"physics.gravity.1\"\nuniform = [{}, {}]\n",
        -1.2 * g0,
        -0.8 * g0
    );
    let text = DEPOSITION.replace("resolution = 40", "resolution = 20") + &plan;
    let got = study(&text, &Options::default(), &mut |k, n| {
        println!("run {k} of {n}")
    })
    .unwrap();
    assert_eq!((got.samples.len(), got.inputs.len()), (3, 1));
    let share = |g: f64| {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..60 {
            let s: f64 = 0.5 * (low + high);
            if s * s * (3.0 - 2.0 * s) < g / (2.0 * g0) {
                low = s
            } else {
                high = s
            }
        }
        low
    };
    let n = 2000;
    let at = |k: usize| share(g0 * (0.8 + 0.4 * (k as f64 + 0.5) / n as f64));
    let mean = (0..n).map(at).sum::<f64>() / n as f64;
    let spread = ((0..n).map(|k| (at(k) - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let found = got.outputs.iter().find(|o| o.name == "deposited").unwrap();
    println!("{found:?}, exact mean {mean:.4}, deviation {spread:.4}");
    assert!((found.mean - mean).abs() < 0.01);
    assert!((found.deviation / spread - 1.0).abs() < 0.1);
    assert!((found.sensitivity[0] - 1.0).abs() < 1e-9);
    let gone = got.outputs.iter().find(|o| o.name == "escaped_1").unwrap();
    assert!((found.mean + gone.mean - 1.0).abs() < 1e-9);
}

#[test]
fn what_a_study_needs() {
    let refused = |more: &str| {
        let text = format!("{DEPOSITION}{more}");
        study(&text, &Options::default(), &mut |_, _| {}).unwrap_err()
    };
    assert!(matches!(refused(""), StudyError::Nothing));
    let input = |key: &str, more: &str| {
        format!("[uncertainty]\n[[uncertainty.input]]\nkey = \"{key}\"\n{more}\n")
    };
    let none = refused(&input("physics.nothing", "uniform = [1.0, 2.0]"));
    assert!(matches!(none, StudyError::Key(_)), "{none}");
    let text = refused(&input("name", "uniform = [1.0, 2.0]"));
    assert!(matches!(text, StudyError::Key(_)), "{text}");
    let both = refused(&input("physics.viscosity", ""));
    assert!(matches!(both, StudyError::Distribution(_)), "{both}");
    let order = input("physics.viscosity", "uniform = [0.1, 0.2]")
        .replace("[uncertainty]", "[uncertainty]\norder = 3");
    assert!(matches!(refused(&order), StudyError::Plan(_)));
}
