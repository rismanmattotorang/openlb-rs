// SPDX-License-Identifier: GPL-3.0-or-later
//! Physics acceptance: analytic solutions and published data, not OpenLB.
//! The `#[ignore]`d tests take a minute; `cargo xtask gate` runs them in release mode.

use olb_case::{Case, CaseError, Options, Report};
use olb_cell::Params;
use olb_core::units::{Length, Time, Velocity, Viscosity};
use olb_descriptor::{D2Q9, D3Q19, NavierStokes};
use olb_dynamics::{Bgk, Collision, Rlb, Trt};
use olb_functors::{ErrorNorms, order_of_convergence, taylor_green};
use olb_lattice::{BlockSpec, DynamicsId, LatticeSpec, SuperLattice};

const POISEUILLE: &str = include_str!("../../../cases/poiseuille2d.toml");
const OPEN: &str = include_str!("../../../cases/poiseuille2d_open.toml");
const CAVITY: &str = include_str!("../../../cases/cavity2d.toml");
const SPHERE: &str = include_str!("../../../cases/sphere3d.toml");
const CAVITY3D: &str = include_str!("../../../cases/cavity3d.toml");

fn run(text: &str, resolution: usize) -> Report {
    let case = Case::from_toml(text).unwrap().with_resolution(resolution);
    case.run(&Options::default(), &mut |_| {}).unwrap()
}

fn l2(text: &str, resolution: usize) -> f64 {
    let report = run(text, resolution);
    assert!(report.converged, "residual {:e}", report.residual);
    report.error.expect("the case has a reference").l2
}

/// TRT with magic 3/16 reproduces the parabola exactly, on any grid.
#[test]
fn trt_channel_is_exact() {
    for resolution in [6, 12] {
        let e = l2(POISEUILLE, resolution);
        assert!(e < 1e-6, "resolution {resolution}: {e:e}");
    }
}

/// The counterexample: the same channel with BGK has a wall-position error of order dx².
#[test]
fn bgk_channel_converges_with_second_order() {
    let text = POISEUILLE.replace("\"trt\"", "\"bgk\"");
    let (coarse, fine) = (l2(&text, 8), l2(&text, 16));
    let order = order_of_convergence(coarse, fine, 2.0);
    assert!(coarse > 1e-4, "{coarse:e}");
    assert!(
        (1.8..2.4).contains(&order),
        "order {order}: {coarse:e} {fine:e}"
    );
}

#[test]
#[ignore = "physics"]
fn open_channel_converges_with_second_order() {
    let (coarse, fine) = (l2(OPEN, 20), l2(OPEN, 40));
    let order = order_of_convergence(coarse, fine, 2.0);
    assert!(fine < 3e-3, "{fine:e}");
    assert!(
        (1.7..2.6).contains(&order),
        "order {order}: {coarse:e} {fine:e}"
    );
}

#[test]
#[ignore = "physics"]
fn cavity_matches_ghia() {
    let e = l2(CAVITY, 64);
    assert!(e < 0.02, "{e:e}");
}

fn vortex<D: NavierStokes, K: Collision<f64>>(bulk: K, n: usize) -> f64 {
    let (nu, tau, end) = (0.05, 0.8, 1.0);
    let dx = 1.0 / n as f64;
    let dt = (tau - 0.5) / 3.0 * dx * dx / nu;
    let steps = (end / dt).round() as u64;
    let size = [n, n, if D::D == 3 { 3 } else { 1 }];
    let spec = LatticeSpec {
        size,
        periodic: [true, true, D::D == 3],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size,
        }],
    };
    let exact = |r: [i32; 3], t: f64| {
        let p = [
            Length::new(f64::from(r[0]) * dx),
            Length::new(f64::from(r[1]) * dx),
        ];
        taylor_green(
            p,
            Length::new(1.0),
            Velocity::new(1.0),
            Viscosity::new(nu),
            Time::new(t),
        )
        .map(|v| v.si())
    };
    let mut params = Params::new(1.0 / tau);
    params.magic = 0.25;
    let mut l = SuperLattice::<f64, D>::new(bulk, spec, params).unwrap();
    l.set_dynamics(|_| Some(DynamicsId::BULK));
    l.define_equilibrium(|r| {
        let u = exact(r, 0.0).map(|v| v * dt / dx);
        // The pressure of the exact solution. Starting from uniform density instead sends out
        // sound waves whose velocity is of order u · Ma, an error of first order in dx.
        let c = |a: usize| (2.0 * std::f64::consts::TAU * f64::from(r[a]) * dx).cos();
        let rho = 1.0 - 0.75 * (dt / dx).powi(2) * (c(0) + c(1));
        (rho, [u[0], u[1], 0.0])
    });
    (0..steps).for_each(|_| l.step());
    let t = steps as f64 * dt;
    let cells = (0..n as i32).flat_map(|x| (0..n as i32).map(move |y| [x, y, 0]));
    ErrorNorms::relative(cells.map(|r| {
        let u = l.rho_u(r).1.map(|v| v * dx / dt);
        ([u[0], u[1]], exact(r, t))
    }))
    .unwrap()
    .l2
}

#[test]
#[ignore = "physics"]
fn taylor_green_decays_with_second_order() {
    fn check<D: NavierStokes, K: Collision<f64> + Copy>(k: K, coarse: usize) {
        let (a, b) = (vortex::<D, K>(k, coarse), vortex::<D, K>(k, 2 * coarse));
        let order = order_of_convergence(a, b, 2.0);
        println!("{} {} order {order:.3}: {a:.3e} {b:.3e}", D::NAME, K::NAME);
        assert!(
            (1.8..2.3).contains(&order),
            "{} order {order}: {a:e} {b:e}",
            K::NAME
        );
    }
    check::<D2Q9, _>(Bgk, 24);
    check::<D2Q9, _>(Trt, 24);
    check::<D2Q9, _>(Rlb, 24);
    check::<D3Q19, _>(Bgk, 16);
}

/// Obstacle, openings, LES and single precision together, in several blocks.
#[test]
#[ignore = "physics"]
fn three_dimensional_cases_run() {
    for (text, resolution) in [(SPHERE, 6), (CAVITY3D, 12)] {
        let text = text
            .replace("max_time = 2.0", "max_time = 0.5")
            .replace("= 40.0", "= 10.0");
        let case = Case::from_toml(&text).unwrap().with_resolution(resolution);
        let mut last = None;
        case.run(
            &Options {
                blocks: 4,
                ..Default::default()
            },
            &mut |p| last = Some(*p),
        )
        .unwrap();
        let p = last.unwrap();
        assert!((p.average_rho - 1.0).abs() < 0.05, "{p:?}");
        assert!(p.max_u > 0.02 && p.max_u < 0.2, "{p:?}");
    }
}

/// A run in blocks, on several threads, or interrupted and resumed, gives the same bits.
#[test]
fn blocks_and_restart_do_not_change_the_result() {
    let dir = std::env::temp_dir().join(format!("olb-case-{}", std::process::id()));
    let long = OPEN
        .replace("residual = 1e-7", "")
        .replace("max_time = 30.0", "max_time = 1.0");
    let short = long.replace("max_time = 1.0", "max_time = 0.5");
    let go = |text: &str, name: &str, blocks, resume| {
        let o = Options {
            blocks,
            output: Some(dir.join(name)),
            resume,
        };
        let case = Case::from_toml(text).unwrap().with_resolution(10);
        let report = case.run(&o, &mut |_| {}).unwrap();
        (
            std::fs::read(&report.files[0]).unwrap(),
            report.files[1].clone(),
        )
    };
    let (whole, _) = go(&long, "whole", 1, None);
    let (blocks, _) = go(&long, "blocks", 3, None);
    let (half, checkpoint) = go(&short, "half", 1, None);
    let (resumed, _) = go(&long, "resumed", 1, Some(checkpoint));
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    for threads in [1, 3] {
        let (threaded, _) = pool(threads).install(|| go(&long, "threads", 3, None));
        assert!(whole == threaded, "{threads} threads");
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(whole != half);
    assert!(whole == blocks, "blocks");
    assert!(whole == resumed, "restart");
}

/// The residual compares whole intervals, also when a run was interrupted inside one.
#[test]
fn a_resumed_run_converges_at_the_same_step() {
    let dir = std::env::temp_dir().join(format!("olb-residual-{}", std::process::id()));
    let text = CAVITY
        .replace("interval = 0.5", "interval = 1.0")
        .replace("residual = 1e-6", "residual = 1e-2");
    let go = |time: &str, resume| {
        let text = text.replace("max_time = 60.0", time);
        let case = Case::from_toml(&text).unwrap().with_resolution(20);
        let output = Some(dir.clone());
        case.run(
            &Options {
                blocks: 1,
                output,
                resume,
            },
            &mut |_| {},
        )
        .unwrap()
    };
    let whole = go("max_time = 60.0", None);
    let part = go("max_time = 1.995", None);
    assert!(whole.converged && !part.converged);
    let resumed = go("max_time = 60.0", Some(part.files[1].clone()));
    assert_eq!((resumed.steps, resumed.converged), (whole.steps, true));
    // the same file does not fit a case with other physics
    let other = text
        .replace("viscosity = 0.01", "viscosity = 0.02")
        .replace("reference = \"ghia_re100\"", "");
    let o = Options {
        blocks: 1,
        output: None,
        resume: Some(resumed.files[1].clone()),
    };
    let case = Case::from_toml(&other).unwrap().with_resolution(20);
    let error = case.run(&o, &mut |_| {}).unwrap_err();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(error.to_string().contains("other physics"), "{error}");
}

/// Bounce-back walls stand exactly where the case file puts them.
#[test]
fn the_simulated_domain_is_the_requested_one() {
    for text in [POISEUILLE, OPEN, CAVITY, SPHERE, CAVITY3D] {
        let check = Case::from_toml(text).unwrap().check().unwrap();
        assert!(check.warnings.is_empty(), "{:?}", check.warnings);
    }
    let odd = POISEUILLE.replace("size = [0.2, 1.0]", "size = [0.2, 1.01]");
    assert_eq!(
        Case::from_toml(&odd)
            .unwrap()
            .check()
            .unwrap()
            .warnings
            .len(),
        1
    );
    // the peak velocity of the channel is the one in the file: 1 m/s, 0.1·3/6 in lattice units
    let mut last = 0.0;
    let case = Case::from_toml(POISEUILLE).unwrap().with_resolution(11);
    case.run(&Options::default(), &mut |p| last = p.max_u)
        .unwrap();
    let peak = last / case.check().unwrap().lattice_velocity;
    assert!((peak - 1.0).abs() < 1e-6, "{peak}");
}

#[test]
fn the_readme_example_is_a_case() {
    let readme = include_str!("../../../README.md");
    let start = readme.find("```toml").unwrap() + 7;
    let end = start + readme[start..].find("```").unwrap();
    Case::from_toml(&readme[start..end])
        .unwrap()
        .check()
        .unwrap();
}

/// Cases whose numbers are plausible one by one and wrong together.
#[test]
fn misleading_cases_are_refused() {
    let refused = |text: String, reason: &str| {
        let case = Case::from_toml(&text).unwrap().with_resolution(20);
        let error = case.check().unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    };
    let free = CAVITY.replace("reference = \"ghia_re100\"", "");
    refused(
        OPEN.replace("\"bgk\"", "\"const_rho_bgk\""),
        "const_rho_bgk",
    );
    refused(
        free.replace("[1.0, 0.0, 0.0]", "[5.0, 0.0, 0.0]"),
        "lattice units",
    );
    refused(
        CAVITY.replace("[1.0, 0.0, 0.0]", "[0.5, 0.0, 0.0]"),
        "ghia_re100",
    );
    refused(
        OPEN.replace("pressure = 0.0", "pressure = -1000.0"),
        "density",
    );
    refused(
        SPHERE.replace("radius = 0.05", "radius = nan"),
        "obstacle 0",
    );
    refused(
        SPHERE.replace("radius = 0.05", "radius = -0.05"),
        "obstacle 0",
    );
    refused(
        SPHERE.replace("[0.25, 0.2, 0.2]", "[2.5, 0.2, 0.2]"),
        "no fluid cell",
    );
    refused(free.clone() + "max_memory_gib = 1e-6", "GiB");
    let disc = "\n[[obstacle]]\nshape = \"sphere\"\ncenter = [0.5, 0.5, 0.0]\nradius = 0.2\n";
    refused(free + disc, "bounce_back");
}

#[test]
fn every_case_file_passes_the_check() {
    for text in [POISEUILLE, OPEN, CAVITY, SPHERE, CAVITY3D] {
        Case::from_toml(text).unwrap().check().unwrap();
    }
}

#[test]
fn mistakes_are_reported() {
    let fails = |from: &str, to: &str| {
        let text = CAVITY.replace(from, to);
        assert_ne!(text, CAVITY, "{from}");
        let result = Case::from_toml(&text).and_then(|c| c.check().map(|_| ()));
        result.expect_err(&format!("accepted {to}")).to_string()
    };
    for (from, to) in [
        ("viscosity = 0.01", "viscosity = -0.01"),
        ("viscosity = 0.01", "viscosity = nan"),
        ("viscosity = 0.01", "viscosty = 0.01"),
        ("length = 1.0", "length = 0.0"),
        ("resolution = 128", "resolution = 0"),
        ("lattice_velocity = 0.1", "lattice_velocity = 0.9"),
        ("lattice_velocity = 0.1", ""),
        ("size = [1.0, 1.0]", "size = [1.0]"),
        ("\"D2Q9\"", "\"D2Q10\""),
        ("face = \"y+\"", "face = \"z+\""),
        ("max_time = 60.0", "max_time = 0.0"),
    ] {
        assert!(!fails(from, to).is_empty());
    }
}

#[test]
fn divergence_is_an_error() {
    let text = CAVITY
        .replace("viscosity = 0.01", "viscosity = 1e-5")
        .replace("const_rho_bgk", "bgk")
        .replace("reference = \"ghia_re100\"", "");
    let case = Case::from_toml(&text).unwrap().with_resolution(24);
    match case.run(&Options::default(), &mut |_| {}) {
        Err(CaseError::Diverged { step }) => assert!(step > 0),
        // the check may already refuse it
        Err(CaseError::Invalid(_)) => {}
        other => panic!("{other:?}"),
    }
}
