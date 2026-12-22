// SPDX-License-Identifier: GPL-3.0-or-later
//! Reads the cause of a flow from the flow: the adjoint and the optimiser together.
use olb_ad::{Adjoint, AdjointError, Controls, Kind};
use olb_descriptor::{D2Q9, Descriptor};
use olb_dynamics::{Bgk, Guo};
use olb_opt::{End, Lbfgs};

const N: [usize; 2] = [6, 12];
const STEPS: u64 = 10;
/// Unit of the force, so that all parameters are of the order 1.
const F: f64 = 1e-4;

/// The momentum of all cells along x.
fn momentum(f: &[f64]) -> impl Iterator<Item = f64> {
    let of = |f: &[f64]| (0..9).map(|i| f64::from(D2Q9::C[i][0]) * f[i]).sum();
    f.chunks(9).map(of)
}

/// A channel is driven by a force that differs from row to row, in a fluid of unknown
/// viscosity. The velocity of the first steps is known; the force and the viscosity are not.
#[test]
fn force_and_viscosity_from_the_velocity() {
    let kinds = |c: usize| {
        if c.is_multiple_of(N[1]) || c % N[1] == N[1] - 1 {
            Kind::Wall
        } else {
            Kind::Fluid
        }
    };
    let model = Adjoint::<_, D2Q9>::new(
        Guo::<Bgk>::default(),
        [N[0], N[1], 1],
        [true, false, false],
        (0..N[0] * N[1]).map(kinds).collect(),
        6,
    )
    .unwrap();
    let rest = model.equilibrium(|_| (1.0, [0.0; 3]));
    // the first parameter is the frequency, the others are the force in the rows
    let controls = |x: &[f64]| Controls {
        parameters: [x[0], 0.0, 0.0],
        force: (0..model.cells())
            .map(|c| match kinds(c) {
                Kind::Wall => [0.0; 3],
                Kind::Fluid => [x[c % N[1]] * F, 0.0, 0.0],
            })
            .collect(),
    };
    let truth: Vec<f64> = std::iter::once(1.3)
        .chain((1..N[1] - 1).map(|y| 1.0 + 0.5 * (y as f64).sin()))
        .collect();
    let data = std::cell::RefCell::new(Vec::new());
    let record = |_: u64, f: &[f64], _: Option<&mut [f64]>| {
        data.borrow_mut().push(momentum(f).collect::<Vec<f64>>());
        0.0
    };
    model.run(&controls(&truth), &rest, STEPS, &record).unwrap();
    let data = data.into_inner();

    let misfit = |step: u64, f: &[f64], gradient: Option<&mut [f64]>| {
        let data = &data[step as usize - 1];
        let off: Vec<f64> = momentum(f).zip(data).map(|(a, b)| (a - b) / F).collect();
        if let Some(g) = gradient {
            for (g, off) in g.chunks_mut(9).zip(&off) {
                for (i, g) in g.iter_mut().enumerate() {
                    *g += off / F * f64::from(D2Q9::C[i][0]);
                }
            }
        }
        off.iter().map(|o| 0.5 * o * o).sum()
    };
    let start = [vec![1.0], vec![1.0; N[1] - 2]].concat();
    let bounds = [vec![[0.5, 1.9]], vec![[-5.0, 5.0]; N[1] - 2]].concat();
    let search = Lbfgs {
        iterations: 80,
        tolerance: 1e-6,
        first_step: 0.1,
        ..Lbfgs::default()
    };
    let found = search.minimise(&start, &bounds, |x| -> Result<_, AdjointError> {
        let o = model.gradient(&controls(x), &rest, STEPS, &misfit)?;
        let mut g = vec![o.gradient.parameters[0]];
        g.resize(x.len(), 0.0);
        for (c, f) in o.gradient.force.iter().enumerate() {
            if kinds(c) == Kind::Fluid {
                g[c % N[1]] += f[0] * F;
            }
        }
        Ok((o.cost, g))
    });
    let found = found.unwrap();
    let worst = (found.at.iter().zip(&truth)).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "{:?} after {} runs, worst parameter off by {worst:.1e}",
        found.end, found.evaluations
    );
    assert_ne!(found.end, End::Stalled);
    assert!(found.value < 1e-6 * found.history[0]);
    assert!(worst < 0.01, "{:?}\n{truth:?}", found.at);
}
