// SPDX-License-Identifier: GPL-3.0-or-later
//! M4: derivatives against finite differences, against each other, and the adjoint's forward
//! run against the lattice.
use olb_ad::{Adjoint, Controls, Dual, Kind, plain};
use olb_boundary::{Boundary, set_boundary, set_bulk};
use olb_cell::Params;
use olb_core::Float;
use olb_core::trace::Expr;
use olb_core::units::Length;
use olb_descriptor::{D2Q9, D3Q19, NavierStokes};
use olb_dynamics::{Bgk, Collision, ForcedTrt, Guo, SmagorinskyBgk, Trt};
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{BulkKernel, Order, SuperLattice};
use olb_testkit::at;

const STEPS: u64 = 25;
const PARAMETERS: [f64; 3] = [1.6, 0.25, 0.14];

fn size<D: NavierStokes>() -> [usize; 3] {
    [8, 7, if D::D == 3 { 5 } else { 1 }]
}
/// Walls at both ends of y and a block inside.
fn wall([x, y, _]: [usize; 3]) -> bool {
    y == 0 || y == 6 || (x == 3 && y == 3)
}
fn start(r: [usize; 3]) -> (f64, [f64; 3]) {
    let r = r.map(|v| v as i32);
    if wall(r.map(|v| v as usize)) {
        return (1.0, [0.0; 3]);
    }
    (
        1.0 + 0.01 * at(r, 0),
        [0.05 * at(r, 1), 0.04 * at(r, 2), 0.0],
    )
}
fn push(r: [usize; 3]) -> [f64; 3] {
    let r = r.map(|v| v as i32);
    [1e-3 * at(r, 3), 1e-3 * at(r, 4), 0.0]
}

/// The same flow on a lattice of any scalar.
fn lattice<R: Float, D: NavierStokes>(
    kernel: Box<dyn BulkKernel<R, D>>,
    parameters: [R; 3],
    scale: R,
) -> SuperLattice<R, D> {
    let grid = CuboidDecomposition::new(D::D, Point::default(), Length::new(1.0), size::<D>());
    let grid = grid.unwrap().with_periodicity([true, false, D::D == 3]);
    let of = |r: [i32; 3]| r.map(|v| v as usize);
    let g = SuperGeometry::from_fn(grid, |r| if wall(of(r)) { 2 } else { 1 });
    let mut p = Params::new(parameters[0]);
    p.magic = parameters[1];
    p.smagorinsky = parameters[2];
    let mut l = SuperLattice::<R, D>::with_kernel(kernel, g.grid().into(), p).unwrap();
    l.order = Order::Deterministic;
    set_bulk(&mut l, &g, 1);
    set_boundary::<Bgk, _, _>(&mut l, &g, 2, Boundary::BounceBack).unwrap();
    l.define_force(|r| push(of(r)).map(|f| R::from_f64(f) * scale));
    l.define_equilibrium(|r| {
        let (rho, u) = start(of(r));
        (R::from_f64(rho), u.map(R::from_f64))
    });
    l.initialize();
    l
}

/// Half the squared momentum of all cells, after every step.
fn cost<D: NavierStokes>(_: u64, f: &[f64], gradient: Option<&mut [f64]>) -> f64 {
    let momentum = |f: &[f64]| -> [f64; 3] {
        std::array::from_fn(|d| (0..D::Q).map(|i| f64::from(D::C[i][d]) * f[i]).sum())
    };
    if let Some(g) = gradient {
        for (g, f) in g.chunks_mut(D::Q).zip(f.chunks(D::Q)) {
            let j = momentum(f);
            for (i, g) in g.iter_mut().enumerate() {
                *g += (0..3).map(|d| f64::from(D::C[i][d]) * j[d]).sum::<f64>();
            }
        }
    }
    f.chunks(D::Q)
        .map(|f| 0.5 * momentum(f).iter().map(|j| j * j).sum::<f64>())
        .sum()
}

fn model<K: Collision<f64> + Collision<Expr> + Collision<Dual<4>>, D: NavierStokes>(k: K) {
    let name = <K as Collision<f64>>::NAME;
    let [nx, ny, nz] = size::<D>();
    let place = |c: usize| [c / (ny * nz), c / nz % ny, c % nz];
    let kinds = (0..nx * ny * nz).map(|c| {
        if wall(place(c)) {
            Kind::Wall
        } else {
            Kind::Fluid
        }
    });
    let periodic = [true, false, D::D == 3];
    let adjoint = Adjoint::<K, D>::new(k, size::<D>(), periodic, kinds.collect(), 4).unwrap();
    let controls = Controls {
        parameters: PARAMETERS,
        force: (0..adjoint.cells()).map(|c| push(place(c))).collect(),
    };
    let first = adjoint.equilibrium(start);
    let cost = cost::<D>;
    let got = adjoint.gradient(&controls, &first, STEPS, &cost).unwrap();

    // forwards it is the lattice, bit by bit
    let mut l = lattice::<f64, D>(plain(k), PARAMETERS, 1.0);
    let mut total = 0.0;
    for step in 1..=STEPS {
        l.step();
        total += cost(step, &l.gather_populations().unwrap(), None);
    }
    assert!(got.end == l.gather_populations().unwrap(), "{name}");
    assert_eq!(got.cost, total);

    // the parameters and the strength of the force, forwards with dual numbers
    let p = std::array::from_fn(|k| Dual::<4>::parameter(PARAMETERS[k], k));
    let mut l = lattice::<Dual<4>, D>(plain(k), p, Dual::parameter(1.0, 3));
    let mut slope = [0.0; 4];
    for _ in 0..STEPS {
        l.step();
        let f = l.gather_populations().unwrap();
        for cell in f.chunks(D::Q) {
            for d in 0..3 {
                let c = |i: usize| Dual::<4>::constant(f64::from(D::C[i][d]));
                let j = (0..D::Q).fold(Dual::default(), |s, i| s + c(i) * cell[i]);
                (0..4).for_each(|k| slope[k] += (j * j).slope[k] * 0.5);
            }
        }
    }
    let along = controls.force.iter().zip(&got.gradient.force);
    let along: f64 = along
        .map(|(f, g)| (0..3).map(|d| f[d] * g[d]).sum::<f64>())
        .sum();
    let [a, b, c] = got.gradient.parameters;
    for (backward, forward) in [a, b, c, along].into_iter().zip(slope) {
        let off = (backward - forward).abs();
        assert!(
            off <= 1e-9 * forward.abs().max(1e-6),
            "{name}: {backward:e} {forward:e}"
        );
    }
    assert!(slope[0] != 0.0 && slope[3] != 0.0);

    // single forces and populations, by central differences
    let value = |c: &Controls, f: &[f64]| adjoint.run(c, f, STEPS, &cost).unwrap().0;
    for cell in [ny * nz + 2 * nz, 4 * ny * nz + 4 * nz] {
        let h = 1e-5;
        let mut two = [controls.clone(), controls.clone()];
        two[0].force[cell][0] += h;
        two[1].force[cell][0] -= h;
        let slope = (value(&two[0], &first) - value(&two[1], &first)) / (2.0 * h);
        let off = got.gradient.force[cell][0] - slope;
        assert!(
            off.abs() < 1e-6 * slope.abs(),
            "{name}: {off:e} of {slope:e}"
        );
        let mut two = [first.clone(), first.clone()];
        two[0][cell * D::Q + 3] += h;
        two[1][cell * D::Q + 3] -= h;
        let slope = (value(&controls, &two[0]) - value(&controls, &two[1])) / (2.0 * h);
        let off = got.gradient.initial[cell * D::Q + 3] - slope;
        assert!(
            off.abs() < 1e-6 * slope.abs().max(1e-3),
            "{name}: {off:e} of {slope:e}"
        );
    }
}

#[test]
fn forwards_backwards_and_differences_agree() {
    model::<_, D2Q9>(Guo::<Bgk>::default());
    model::<_, D2Q9>(ForcedTrt);
    model::<_, D2Q9>(Guo::<SmagorinskyBgk>::default());
    model::<_, D3Q19>(Guo::<Bgk>::default());
}

#[test]
fn mistakes_are_errors() {
    use olb_dynamics::ConstRhoBgk;
    let kinds = vec![Kind::Fluid; 16];
    let new = |size| Adjoint::<Trt, D2Q9>::new(Trt, size, [true; 3], kinds.clone(), 2);
    assert!(new([4, 4, 1]).is_ok());
    assert!(new([4, 5, 1]).is_err());
    assert!(new([4, 2, 2]).is_err());
    let average = Adjoint::<_, D2Q9>::new(ConstRhoBgk, [4, 4, 1], [true; 3], kinds.clone(), 2);
    assert!(average.is_err());
}
