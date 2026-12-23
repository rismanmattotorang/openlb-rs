// SPDX-License-Identifier: GPL-3.0-or-later
//! T2: polynomial chaos agrees with OpenLB to rounding, and with exact results.
use olb_cell::Params;
use olb_descriptor::D2Q9;
use olb_lattice::{BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, SuperLattice};
use olb_testkit::Golden;
use olb_uq::{Chaos, Input, UqError};
use std::f64::consts::PI;

fn close(what: &str, got: f64, want: f64) {
    assert!(
        (got - want).abs() < 1e-12 * want.abs().max(1.0),
        "{what}: {got} {want}"
    );
}

#[test]
fn equals_openlb() {
    for case in ["uniform", "normal", "mixed"] {
        let g = Golden::load(&format!("uq/chaos/{case}"));
        let inputs: Vec<Input> = (g.all("input"))
            .map(|l| match l.int(0) {
                0 => Input::Uniform {
                    low: l.real(1),
                    high: l.real(2),
                },
                _ => Input::Normal {
                    mean: l.real(1),
                    deviation: l.real(2),
                },
            })
            .collect();
        let order = g.one("order");
        let chaos = Chaos::new(&inputs, order.int(0) as usize, order.int(1) as usize).unwrap();
        let samples = chaos.samples();
        assert_eq!(samples.len(), g.all("sample").len());
        for ((x, w), want) in samples.iter().zip(chaos.weights()).zip(g.all("sample")) {
            close("weight", w, want.real(0));
            for (k, x) in x.iter().enumerate() {
                close("sample", *x, want.real(1 + k));
            }
        }
        let model = |x: &Vec<f64>| {
            let y = (0.3 * x[0]).exp();
            let more = x.get(1).map_or(0.0, |z| x[0] * z + z.sin());
            vec![y + more]
        };
        let results: Vec<_> = samples.iter().map(model).collect();
        let fit = chaos.fit(&results).unwrap();
        for ((term, c), want) in fit.coefficients().zip(g.all("coefficient")) {
            close("coefficient", c[0], want.real(0));
            for (k, n) in term.iter().enumerate() {
                assert_eq!(*n as i64, want.int(1 + k));
            }
        }
        close("mean", fit.mean()[0], g.one("moments").real(0));
        close("deviation", fit.deviation()[0], g.one("moments").real(1));
    }
}

/// Exact for polynomials: y = a² b + 3 c with independent inputs.
#[test]
fn moments_and_shares() {
    let normal = |mean, deviation| Input::Normal { mean, deviation };
    let uniform = |low, high| Input::Uniform { low, high };
    let chaos = Chaos::new(
        &[normal(0.0, 1.0), uniform(0.0, 1.0), uniform(-1.0, 1.0)],
        3,
        4,
    )
    .unwrap();
    let model = |x: &Vec<f64>| vec![x[0] * x[0] * x[1] + 3.0 * x[2], 7.0];
    let results: Vec<_> = chaos.samples().iter().map(model).collect();
    let fit = chaos.fit(&results).unwrap();
    // E a⁴ = 3, E b² = 1/3: the first part has the variance 1 − 1/4, the second 9/3
    close("mean", fit.mean()[0], 0.5);
    close("deviation", fit.deviation()[0], 3.75f64.sqrt());
    close("share of c", fit.sensitivity(2)[0], 0.8);
    // of the first part, all but Var(b) = 1/12 goes with a
    close(
        "share of a",
        fit.sensitivity(0)[0],
        (0.75 - 1.0 / 12.0) / 3.75,
    );
    close(
        "another point",
        fit.at(&[0.3, 0.7, -0.2]).unwrap()[0],
        0.09 * 0.7 - 0.6,
    );
    close("a constant", fit.deviation()[1], 0.0);
}

#[test]
fn bad_plans() {
    let input = Input::Uniform {
        low: 0.0,
        high: 1.0,
    };
    let flat = Input::Uniform {
        low: 1.0,
        high: 1.0,
    };
    assert_eq!(
        Chaos::new(&[input, flat], 1, 2).unwrap_err(),
        UqError::Input(1)
    );
    assert!(Chaos::new(&[], 1, 2).is_err() && Chaos::new(&[input; 9], 1, 9).is_err());
    assert_eq!(
        Chaos::new(&[input], 3, 3).unwrap_err(),
        UqError::Order { order: 3 }
    );
    assert!(
        Chaos::new(&[input], 1, 2)
            .unwrap()
            .fit(&[vec![1.0]])
            .is_err()
    );
}

/// The decay of a Taylor-Green vortex when the viscosity is uncertain, as in upstream's
/// example tgv2d: the mean of exp(−a ν) over a uniform ν is known.
#[test]
fn a_decaying_vortex() {
    let (n, steps) = (32usize, 200);
    let k = 2.0 * PI / n as f64;
    let energy = |viscosity: f64| {
        let spec = LatticeSpec {
            size: [n, n, 1],
            periodic: [true, true, false],
            blocks: vec![BlockSpec {
                origin: [0; 3],
                size: [n, n, 1],
            }],
        };
        let p = Params::new(1.0 / (3.0 * viscosity + 0.5));
        let kernel = D2Q9::kernel(Model::Bgk, false).unwrap();
        let mut l = SuperLattice::<f64, D2Q9>::with_kernel(kernel, spec, p).unwrap();
        l.set_dynamics(|_| Some(DynamicsId::BULK));
        l.define_equilibrium(|r| {
            let (x, y) = (k * f64::from(r[0]), k * f64::from(r[1]));
            let rho = 1.0 - 0.75 * 1e-4 * ((2.0 * x).cos() + (2.0 * y).cos());
            let u = [-0.01 * x.cos() * y.sin(), 0.01 * x.sin() * y.cos(), 0.0];
            (rho, u)
        });
        l.initialize();
        // the start has no viscous stress; it builds up within a few steps
        (0..50).for_each(|_| l.step());
        let total = |l: &SuperLattice<f64, D2Q9>| -> f64 {
            let square = |u: [f64; 3]| u[0] * u[0] + u[1] * u[1];
            l.spec().iter().map(|r| square(l.rho_u(r).1)).sum()
        };
        let start = total(&l);
        (0..steps).for_each(|_| l.step());
        total(&l) / start
    };
    let (low, high) = (0.02, 0.06);
    let chaos = Chaos::new(&[Input::Uniform { low, high }], 3, 4).unwrap();
    let results: Vec<_> = chaos.samples().iter().map(|x| vec![energy(x[0])]).collect();
    let fit = chaos.fit(&results).unwrap();
    // the energy falls with exp(−4 ν k² t)
    let a = 4.0 * k * k * f64::from(steps);
    let mean_of = |a: f64| ((-a * low).exp() - (-a * high).exp()) / (a * (high - low));
    let mean = mean_of(a);
    let deviation = (mean_of(2.0 * a) - mean * mean).sqrt();
    let (got, spread) = (fit.mean()[0], fit.deviation()[0]);
    println!("mean {got:.5} (theory {mean:.5}), deviation {spread:.5} (theory {deviation:.5})");
    assert!((got / mean - 1.0).abs() < 0.01);
    assert!((spread / deviation - 1.0).abs() < 0.01);
}
