// SPDX-License-Identifier: GPL-3.0-or-later
//! M2, M3 and M5: predictions and closures under the control of the solver.
use olb_boundary::{Boundary, set_boundary, set_bulk};
use olb_case::{Case, Flow, Options};
use olb_cell::Params;
use olb_core::units::Length;
use olb_data::Recipe;
use olb_descriptor::D2Q9;
use olb_dynamics::{Bgk, Guo, SmagorinskyBgk};
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{BulkKernel, Order, SuperLattice};
use olb_ml::{
    FieldModel, LearnedViscosity, Mlp, Pod, Prediction, smagorinsky_ratio, solve, verify,
};
use olb_platform_simd::vectorised;

const CAVITY: &str = include_str!("../../../cases/cavity2d.toml");
const RECIPE: &str = r#"
name = "cavity"
case = "cavity.toml"
samples = 8
seed = 3
test = 0.125
[vary]
"physics.viscosity" = { from = 0.01, to = 0.05, scale = "log" }
"#;

fn small() -> String {
    CAVITY
        .replace("reference = \"ghia_re100\"", "")
        .replace("resolution = 128", "resolution = 24")
        .replace("interval = 0.5", "interval = 0.25")
}

/// M2 and M5: a model that learned seven cavities predicts the eighth. The solver confirms
/// it, gets to the same steady state as from rest, and needs less time.
#[test]
fn a_prediction_shortens_the_run() {
    let dir = std::env::temp_dir().join(format!("olb-ml-{}", std::process::id()));
    let plan = toml::from_str::<Recipe>(RECIPE)
        .unwrap()
        .plan(small())
        .unwrap();
    let set = plan
        .generate(&dir, &mut |_, s| assert!(s.converged))
        .unwrap();
    let mut model = Pod::train(&set, &dir, 1e-8).unwrap();
    let test = set
        .samples
        .iter()
        .position(|s| s.split == olb_data::Split::Test)
        .unwrap();
    let text = set.case_text(test).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    let case = Case::from_toml(&text).unwrap();
    let guess = model.predict_case(&text).unwrap();
    let (cold, from_rest) = solve(&case, None, Options::default()).unwrap();
    let v = verify(&case, &guess, Options::default()).unwrap();
    let start = v.report.start.unwrap();
    let again = Prediction {
        flow: cold.clone(),
        outside: vec![],
    };
    let again = verify(&case, &again, Options::default()).unwrap();
    println!("from its own end: {} steps", again.report.steps);
    assert!(4 * again.report.steps < from_rest.steps);
    println!(
        "{} shapes, outside {:?}, prediction off by {:.2e}; {} instead of {} steps",
        model.shapes(),
        guess.outside,
        v.error,
        v.report.steps,
        from_rest.steps
    );
    assert!(start.admitted && start.changed == 0.0, "{start:?}");
    assert!(v.error < 0.05);
    assert!(v.report.converged && 3 * v.report.steps < 2 * from_rest.steps);
    let apart = |a: &Flow, b: &Flow| {
        let pairs = a.velocity.iter().flatten().zip(b.velocity.iter().flatten());
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    };
    let off = apart(&again.flow, &v.flow);
    assert!(off < 1e-3, "the two steady states differ by {off:e}");

    // a case with another geometry or lid is not what the model knows
    let other = text.replace("lattice_velocity = 0.1", "lattice_velocity = 0.05");
    assert!(model.predict_case(&other).is_err());
}

/// Nonsense does not reach the lattice: single cells are replaced, a flow that fails the trial
/// is dropped, and the run is the one from rest.
#[test]
fn a_bad_prediction_does_no_harm() {
    let text = small().replace("max_time = 60.0", "max_time = 1.0");
    let case = Case::from_toml(&text).unwrap();
    let (rest, _) = solve(&case, None, Options::default()).unwrap();
    let run = |flow: Flow| {
        let p = Prediction {
            flow,
            outside: vec![],
        };
        verify(&case, &p, Options::default())
    };
    let mut holes = rest.clone();
    for k in (100..400).step_by(37) {
        holes.velocity[k] = [f64::NAN; 3];
        holes.pressure[k + 1] = f64::INFINITY;
        holes.velocity[k + 2] = [500.0, 0.0, 0.0];
    }
    let v = run(holes).unwrap();
    assert!(v.report.start.unwrap().changed > 0.0);
    assert!(v.flow.velocity.iter().flatten().all(|u| u.abs() <= 1.01));

    // all cells far too fast and dense, against each other
    let n = rest.velocity.len();
    let sign = |k: usize| if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    let wild = Flow {
        velocity: (0..n)
            .map(|k| [50.0 * sign(k), 50.0 * sign(k / 3), 0.0])
            .collect(),
        pressure: (0..n).map(|k| 1e4 * sign(k / 2)).collect(),
    };
    let v = run(wild).unwrap();
    assert!(!v.report.start.unwrap().admitted);
    assert_eq!(v.flow, rest);

    let short = Flow {
        velocity: vec![[0.0; 3]; 3],
        pressure: vec![0.0; 3],
    };
    assert!(run(short).is_err());

    // without a residual the end would depend on the start
    let open = text.replace("residual = ", "# ");
    let p = Prediction {
        flow: rest,
        outside: vec![],
    };
    let refused = verify(&Case::from_toml(&open).unwrap(), &p, Options::default());
    assert!(refused.unwrap_err().to_string().contains("steady"));
}

/// A driven channel that starts from its own end is there at once: the force, the stress and
/// what the walls hold belong to the start.
#[test]
fn a_forced_channel_starts_where_it_ended() {
    const CHANNEL: &str = include_str!("../../../cases/poiseuille2d.toml");
    let text = CHANNEL
        .replace("resolution = 50", "resolution = 24")
        .replace("residual = 1e-9", "residual = 1e-6");
    for walls in ["bounce_back", "interpolated"] {
        let text = text.replace("bounce_back", walls);
        let case = Case::from_toml(&text).unwrap();
        let (flow, cold) = solve(&case, None, Options::default()).unwrap();
        let (_, warm) = solve(&case, Some(flow), Options::default()).unwrap();
        println!("{walls}: {} instead of {} steps", warm.steps, cold.steps);
        assert!(cold.converged && warm.converged && warm.start.unwrap().admitted);
        assert!(10 * warm.steps < cold.steps);
    }
}

/// A cavity at a low viscosity, on 32 cells.
fn turbulent(kernel: Box<dyn BulkKernel<f64, D2Q9>>, force: f64) -> SuperLattice<f64, D2Q9> {
    let n = 32;
    let grid = CuboidDecomposition::new(2, Point::default(), Length::new(1.0), [n, n, 1]).unwrap();
    let last = n as i32 - 1;
    let g = SuperGeometry::from_fn(grid, |[x, y, _]| {
        if y == last && x > 0 && x < last {
            3
        } else if x == 0 || y == 0 || x == last || y == last {
            2
        } else {
            1
        }
    });
    let mut p = Params::new(1.0 / 0.503);
    p.smagorinsky = 0.14;
    let mut l = SuperLattice::with_kernel(kernel, g.grid().into(), p).unwrap();
    l.order = Order::Deterministic;
    set_bulk(&mut l, &g, 1);
    set_boundary::<Bgk, _, _>(&mut l, &g, 2, Boundary::BounceBack).unwrap();
    set_boundary::<Bgk, _, _>(&mut l, &g, 3, Boundary::LocalVelocity).unwrap();
    l.define_velocity(|r| (g.get(r) == 3).then_some([0.1, 0.0, 0.0]));
    if force != 0.0 {
        l.define_force(|_| [0.0, force, 0.0]);
    }
    l.define_equilibrium(|_| (1.0, [0.0; 3]));
    l.initialize();
    for _ in 0..4000 {
        l.step();
    }
    l
}

/// M3: a network that learned the Smagorinsky model gives its flow. One with broken weights
/// gives it too, because the classical model answers for it.
#[test]
fn a_learned_closure_and_its_guard() {
    let of = |k: i32| {
        let s = 1e-5 * 1.2f64.powi(k);
        (
            vec![LearnedViscosity::feature(s)],
            vec![smagorinsky_ratio(s, 0.14)],
        )
    };
    let mut pairs: Vec<_> = (0..60).map(of).collect();
    pairs.push((vec![0.0], vec![0.0]));
    let mut net = Mlp::new(&[1, 8, 8, 1], 1).unwrap();
    let error = net.train(&pairs, 4000).unwrap();
    println!("the network is off by {:.1e} (rms)", error.sqrt());

    let classical = turbulent(vectorised(SmagorinskyBgk), 0.0);
    let flow = |l: &SuperLattice<f64, D2Q9>| -> Vec<f64> {
        let all = l.gather_rho_u().unwrap();
        all.iter().flat_map(|(_, u)| [u[0], u[1]]).collect()
    };
    let truth = flow(&classical);
    let distance = |l: &SuperLattice<f64, D2Q9>| {
        let f = flow(l);
        let off: f64 = f.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum();
        (off / truth.iter().map(|v| v * v).sum::<f64>()).sqrt()
    };

    let learned = LearnedViscosity::new(net.clone(), 0.14, 5.0, false).unwrap();
    let count = learned.fallbacks();
    let off = distance(&turbulent(Box::new(learned), 0.0));
    println!(
        "learned closure: velocity off by {off:.1e}, {} fallbacks",
        count.count()
    );
    assert!(off < 0.01 && count.count() == 0);

    let mut broken = net.to_tensors();
    broken.arrays.get_mut("1.bias").unwrap().1[0] = f64::NAN;
    let broken = Mlp::from_tensors(&broken).unwrap();
    let guarded = LearnedViscosity::new(broken.clone(), 0.14, 5.0, false).unwrap();
    let count = guarded.fallbacks();
    let off = distance(&turbulent(Box::new(guarded), 0.0));
    println!("broken closure: velocity off by {off:.1e}");
    assert!(off < 1e-9, "{off:e}");
    assert_eq!(count.count(), 30 * 30 * 4000);

    // the same guard under a force
    let truth = flow(&turbulent(
        vectorised(Guo::<SmagorinskyBgk>::default()),
        1e-5,
    ));
    let guarded = LearnedViscosity::new(broken, 0.14, 5.0, true).unwrap();
    let got = flow(&turbulent(Box::new(guarded), 1e-5));
    let off = got.iter().zip(&truth).map(|(a, b)| (a - b).abs());
    let off = off.fold(0.0, f64::max);
    println!("broken closure with a force: velocity off by {off:.1e}");
    assert!(off < 1e-9, "{off:e}");
    assert!(LearnedViscosity::new(Mlp::new(&[2, 1], 0).unwrap(), 0.1, 1.0, false).is_err());
}

/// M6: how long the models of this crate take, next to the solver.
#[test]
#[ignore = "physics"]
fn latency() {
    use std::time::Instant;
    let (n, shapes, samples) = (96usize, 8usize, 32usize);
    let cells = n * n * n;
    let mut t = olb_ml::Tensors::default();
    for (k, v) in [
        ("kind", "olb-pod"),
        ("parameters", "physics.viscosity"),
        ("case", CAVITY),
    ] {
        t.meta.insert(k.into(), v.into());
    }
    let mut put = |name: &str, shape: Vec<usize>| {
        let data = (0..shape.iter().product::<usize>()).map(|k| (k % 7) as f64);
        let data = data.collect();
        t.arrays.insert(name.into(), (shape, data));
    };
    put("ranges", vec![1, 2]);
    put("log", vec![1]);
    put("points", vec![samples, 1]);
    put("mean", vec![4 * cells]);
    put("shapes", vec![shapes, 4 * cells]);
    put("weights", vec![shapes, samples + 2]);
    put("pressure_unit", vec![1]);
    t.arrays.insert("size".into(), (vec![3], vec![n as f64; 3]));
    let mut model = Pod::from_tensors(&t).unwrap();
    let begin = Instant::now();
    let flow = model.predict(&[0.5]).unwrap().flow;
    assert_eq!(flow.velocity.len(), cells);
    println!(
        "prediction of {n}^3 cells from {shapes} shapes: {:.1?}",
        begin.elapsed()
    );

    let time = |kernel| {
        let begin = Instant::now();
        turbulent(kernel, 0.0);
        begin.elapsed().as_secs_f64()
    };
    let classical = time(vectorised(SmagorinskyBgk));
    let net = Mlp::new(&[1, 8, 8, 1], 1).unwrap();
    let learned = LearnedViscosity::new(net, 0.14, 5.0, false).unwrap();
    let ratio = time(Box::new(learned)) / classical;
    println!("a step with a learned closure takes {ratio:.0} times as long as a classical one");
}
