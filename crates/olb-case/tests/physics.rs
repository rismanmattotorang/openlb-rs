// SPDX-License-Identifier: GPL-3.0-or-later
//! Physics acceptance: analytic solutions and published data, not OpenLB.
//! The `#[ignore]`d tests take a minute; `cargo xtask gate` runs them in release mode.

use olb_case::{Case, CaseError, Options, Report};
use olb_cell::Params;
use olb_core::units::{Length, Time, Velocity, Viscosity};
use olb_descriptor::{D2Q9, D3Q19};
use olb_dynamics::{Bgk, Collision, Rlb, Trt};
use olb_functors::{ErrorNorms, order_of_convergence, taylor_green};
use olb_lattice::{BlockSpec, CompiledLattice, DynamicsId, Kernels, LatticeSpec, SuperLattice};

const POISEUILLE: &str = include_str!("../../../cases/poiseuille2d.toml");
const OPEN: &str = include_str!("../../../cases/poiseuille2d_open.toml");
const CAVITY: &str = include_str!("../../../cases/cavity2d.toml");
const SPHERE: &str = include_str!("../../../cases/sphere3d.toml");
const CYLINDER: &str = include_str!("../../../cases/cylinder2d.toml");
const SHEDDING: &str = include_str!("../../../cases/cylinder2d_unsteady.toml");
const STEP: &str = include_str!("../../../cases/bstep2d.toml");
const CAVITY3D: &str = include_str!("../../../cases/cavity3d.toml");

/// On these small grids a second thread costs more than it computes.
fn run_blocks(case: &Case, blocks: usize) -> Report {
    let options = Options {
        blocks,
        ..Default::default()
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    pool.unwrap()
        .install(|| case.run(&options, &mut |_| {}))
        .unwrap()
}

fn run(text: &str, resolution: usize) -> Report {
    let case = Case::from_toml(text).unwrap().with_resolution(resolution);
    run_blocks(&case, 1)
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

/// C5, steady: Schäfer and Turek 2D-1. Drag 5.5795 and lift 0.010619 (Nabh).
#[test]
#[ignore = "physics"]
fn cylinder_drag_and_lift() {
    // half the resolution of the case file: a tenth of the time, an error of 1.5 %
    let report = run(CYLINDER, 10);
    let f = report.force.expect("the case measures a force");
    assert!((f.drag / 5.5795 - 1.0).abs() < 0.025, "{f:?}");
    assert!((f.lift - 0.010619).abs() < 0.001, "{f:?}");
    assert!(f.oscillation.is_none(), "{f:?}");
}

/// What the curved wall is for: on the same grid a staircase has over twice the error.
#[test]
#[ignore = "physics"]
fn a_staircase_cylinder_is_worse() {
    let error = |text: &str| (run(text, 10).force.unwrap().drag / 5.5795 - 1.0).abs();
    let stairs = error(&CYLINDER.replace("curved = true", ""));
    let curved = error(CYLINDER);
    assert!(stairs > 2.0 * curved, "{stairs} {curved}");
}

/// C5, unsteady: Schäfer and Turek 2D-2. Strouhal number 0.302, largest drag 3.22 and
/// largest lift 0.986 (FeatFlow). Several blocks.
#[test]
#[ignore = "physics"]
fn cylinder_sheds_vortices() {
    let case = Case::from_toml(SHEDDING).unwrap();
    let f = run_blocks(&case, 6).force.unwrap();
    let o = f.oscillation.expect("the wake oscillates");
    assert!((o.frequency / 0.302 - 1.0).abs() < 0.02, "{f:?}");
    assert!((f.max_drag.unwrap() / 3.22 - 1.0).abs() < 0.03, "{f:?}");
    assert!((o.max / 0.986 - 1.0).abs() < 0.06, "{f:?}");
}

/// C6: the flow of Armaly et al. reattaches 5.0 step heights behind the step.
#[test]
#[ignore = "physics"]
fn flow_reattaches_behind_the_step() {
    let report = run(STEP, 34);
    assert!(report.converged);
    let x = report.reattachment.expect("the case measures it");
    assert!((x / 5.0 - 1.0).abs() < 0.05, "{x}");
}

fn vortex<D: CompiledLattice, K: Collision<f64> + Kernels<D>>(bulk: K, n: usize) -> f64 {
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
    fn check<D: CompiledLattice, K: Collision<f64> + Kernels<D>>(k: K, coarse: usize) {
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
            ..Options::default()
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

/// The curved wall and the force do not depend on the blocks either.
#[test]
fn a_cylinder_in_blocks_has_the_same_drag() {
    let text = CYLINDER
        .replace("max_time = 20.0", "max_time = 0.6")
        .replace("start_up = 10.0", "start_up = 0.3");
    let case = Case::from_toml(&text).unwrap().with_resolution(10);
    let run = |blocks| {
        let f = run_blocks(&case, blocks).force.unwrap();
        [f.drag.to_bits(), f.lift.to_bits()]
    };
    let one = run(1);
    assert_eq!(run(4), one);
    assert_eq!(run(9), one);
}

/// The fast kernels solve the same equations: the result differs by rounding only.
#[test]
fn the_fast_optimiser_changes_only_rounding() {
    let fast = POISEUILLE.replace("collision =", "optimiser = \"fast\"\ncollision =");
    let e = l2(&fast, 12);
    assert!(e < 1e-6, "{e:e}");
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
                ..Options::default()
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
        ..Options::default()
    };
    let case = Case::from_toml(&other).unwrap().with_resolution(20);
    let error = case.run(&o, &mut |_| {}).unwrap_err();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(error.to_string().contains("other physics"), "{error}");
}

/// Bounce-back walls stand exactly where the case file puts them.
#[test]
fn the_simulated_domain_is_the_requested_one() {
    for text in [
        POISEUILLE, OPEN, CAVITY, SPHERE, CAVITY3D, CYLINDER, SHEDDING, STEP,
    ] {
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
        CYLINDER.replace("obstacle = 0", "obstacle = 1"),
        "no obstacle 1",
    );
    refused(
        CYLINDER.replace("area = 0.1", "area = 0.0"),
        "velocity, area and length",
    );
    refused(
        SPHERE.replace("[0.25, 0.2, 0.2]", "[2.5, 0.2, 0.2]"),
        "no fluid cell",
    );
    refused(free.clone() + "max_memory_gib = 1e-6", "GiB");
    let disc = "\n[[obstacle]]\nshape = \"sphere\"\ncenter = [0.5, 0.5, 0.0]\nradius = 0.2\n";
    refused(free + disc, "bounce_back");
    let refused = |text: &str, from: &str, to: &str, reason: &str| {
        assert!(text.contains(from), "{from}");
        refused(text.replacen(from, to, 1), reason);
    };
    refused(CYLINDER, "start_up = 10", "start_up = 40", "shorter");
    refused(CYLINDER, "[0.2, 0.2, 0.0]", "[0.2, 0.2, 0.04]", "third");
    let twin = "[[obstacle]]\nshape = \"sphere\"\ncenter = [0.25, 0.2, 0.0]\nradius = 0.05\n\n[force]\nobstacle = 1 #";
    refused(CYLINDER, "[force]\nobstacle = 0", twin, "covers");
    let ceiling = "origin = [0.0, 0.5, 0.0]";
    refused(STEP, "origin = [0.0, 0.0, 0.0]", ceiling, "lower y wall");
}

/// A body on a periodic face would lose its other half.
#[test]
fn bodies_across_periodic_faces_are_refused() {
    let channel = POISEUILLE
        .replace("reference = \"poiseuille\"", "")
        .replace("size = [0.2, 1.0]", "size = [1.0, 1.0]");
    let body = |x: f64| {
        let text = format!(
            "{channel}\n[[obstacle]]\nshape = \"sphere\"\ncenter = [{x}, 0.5, 0.0]\nradius = 0.2\ncurved = true\n"
        );
        let case = Case::from_toml(&text).unwrap().with_resolution(20);
        case.check().map_err(|e| e.to_string())
    };
    let error = body(0.0).unwrap_err();
    assert!(error.contains("periodic x"), "{error}");
    assert!(body(0.5).unwrap().warnings.is_empty());
}

/// A body on the wall is allowed, but the user hears what that means.
#[test]
fn the_check_names_incomplete_forces_and_walls() {
    let clear = Case::from_toml(CYLINDER).unwrap().with_resolution(20);
    assert!(clear.check().unwrap().warnings.is_empty());
    let low = CYLINDER.replace("[0.2, 0.2, 0.0]", "[0.2, 0.04, 0.0]");
    let warnings = Case::from_toml(&low)
        .unwrap()
        .with_resolution(20)
        .check()
        .unwrap()
        .warnings
        .join(" ");
    assert!(warnings.contains("half-way bounce-back"), "{warnings}");
    assert!(warnings.contains("reference pressure"), "{warnings}");
}

#[test]
fn every_case_file_passes_the_check() {
    for text in [
        POISEUILLE, OPEN, CAVITY, SPHERE, CAVITY3D, CYLINDER, SHEDDING, STEP,
    ] {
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
