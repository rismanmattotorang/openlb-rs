// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: curved walls and the force on a body equal OpenLB SISD bitwise.
use olb_boundary::{Boundary, Bouzidi, set_boundary, set_bulk};
use olb_cell::Params;
use olb_core::units::Length;
use olb_descriptor::*;
use olb_dynamics::*;
use olb_functors::MomentumExchange;
use olb_geometry::{CuboidDecomposition, Point, Shape, SuperGeometry};
use olb_lattice::{CompiledLattice, Kernels, Order, SuperLattice};
use olb_testkit::{Golden, Hash, assert_bits, at};

const BODY: u16 = 5;

struct Setup<D: NavierStokes> {
    lattice: SuperLattice<f64, D>,
    geometry: SuperGeometry,
    walls: Bouzidi<f64>,
}

/// The body of `oracle/lockstep.cpp`: it touches a wall and leaves narrow gaps.
fn build<D: CompiledLattice, K: Collision<f64> + Kernels<D>>(
    g: &Golden,
    moving: bool,
    parts: [usize; 3],
) -> Setup<D> {
    let ints = |k: &str| g.one(k).ints();
    let size = std::array::from_fn(|d| ints("size")[d] as usize);
    let grid = CuboidDecomposition::new(D::D, Point::default(), Length::new(1.0), size)
        .unwrap()
        .with_periodicity(std::array::from_fn(|d| ints("periodic")[d] == 1))
        .split(parts)
        .unwrap();
    let material = ints("material");
    let mut it = material.iter();
    let geometry = SuperGeometry::from_fn(grid, |_| *it.next().unwrap() as u16);
    let mut params = Params::new(g.one("omega").real(0));
    params.magic = 0.1875;
    let mut lattice =
        SuperLattice::<f64, D>::new(K::default(), geometry.grid().into(), params).unwrap();
    set_bulk(&mut lattice, &geometry, 1);
    set_boundary::<Bgk, _, _>(&mut lattice, &geometry, 2, Boundary::BounceBack).unwrap();
    let (center, radius) = if D::D == 2 {
        (Point::new(6.2, 3.3, 0.0), 2.4)
    } else {
        (Point::new(4.2, 3.3, 2.9), 2.1)
    };
    let radius = Length::new(radius);
    let body = Shape::Sphere { center, radius };
    let (mut walls, fallback) = Bouzidi::new::<D>(&geometry, BODY, 1, &body);
    assert_eq!(fallback.missed, 0);
    assert!(fallback.enclosed > 0 && fallback.enclosed < fallback.links);
    if moving {
        let c = center.si();
        walls.set_velocity::<D>(&geometry, |p| {
            let p = p.si();
            let w = if D::D == 3 { 0.005 } else { 0.0 };
            [-0.01 * (p[1] - c[1]), 0.01 * (p[0] - c[0]), w]
        });
    }
    walls.clone().install(&mut lattice).unwrap();
    let state = |r| {
        (
            0.99 + 0.02 * at(r, 0),
            [1, 2, 3].map(|k| -0.05 + 0.1 * at(r, k)),
        )
    };
    lattice.define_equilibrium(state);
    lattice.initialize();
    Setup {
        lattice,
        geometry,
        walls,
    }
}

/// Cells outside the body. OpenLB runs operators inside it too, without effect outside.
fn hash<D: NavierStokes>(s: &Setup<D>) -> u64 {
    let mut h = Hash::default();
    for r in s.geometry.grid().iter() {
        if s.geometry.get(r) != BODY {
            let f = s.lattice.populations(r).unwrap();
            f.as_ref().iter().for_each(|&v| h.add(v));
        }
    }
    h.0
}

fn lockstep<D: CompiledLattice, K: Collision<f64> + Kernels<D>>(case: &str, moving: bool) {
    let unit = format!("lockstep/{}/{case}", D::NAME);
    let g = Golden::load(&unit);
    let mut s = build::<D, K>(&g, moving, [1; 3]);
    let outside = |r: &[i32; 3]| s.geometry.get(*r) != BODY;
    let mut lines = 0;
    for (r, line) in s.geometry.grid().iter().filter(outside).zip(g.all("q")) {
        let own = [s.walls.distances::<D>(r), s.walls.velocities::<D>(r)];
        for (own, want) in own.iter().zip(line.reals().chunks(D::Q)) {
            // pops without a link: OpenLB leaves the initial value
            assert_bits(&format!("{unit} walls at {r:?}"), own.as_ref(), want);
        }
        lines += 1;
    }
    assert!(lines > 50);
    let exchange = MomentumExchange::new::<D>(&s.geometry, BODY, 1);
    let steps: Vec<_> = g.all("step").collect();
    assert!(steps.len() > 20 && g.all("body").count() == steps.len() - 1);
    assert_eq!(hash(&s), steps[0].bits(1), "{unit}: initial state");
    for ((step, stat), body) in steps[1..].iter().zip(g.all("stat")).zip(g.all("body")) {
        s.lattice.step_with_statistics();
        let n = step.int(0);
        assert_eq!(
            hash(&s),
            step.bits(1),
            "{unit}: populations differ at step {n}"
        );
        let t = s.lattice.statistics();
        let got = [t.average_rho, t.average_energy, t.max_u];
        assert_bits(&format!("{unit} statistics {n}"), &got, &stat.reals()[1..]);
        let force = exchange.force(&s.lattice);
        let want = [1, 2, 3].map(|k| body.real(k));
        assert_bits(&format!("{unit} force {n}"), &force, &want);
    }

    // the decomposition changes neither populations nor force
    let run = |parts| {
        let mut s = build::<D, K>(&g, moving, parts);
        s.lattice.order = Order::Deterministic;
        (0..12).for_each(|_| s.lattice.step());
        (hash(&s), exchange.force(&s.lattice).map(f64::to_bits))
    };
    let one = run([1; 3]);
    for parts in [[2, 1, 1], [3, 2, 1]] {
        assert_eq!(run(parts), one, "{unit} on {parts:?} blocks");
    }
}

fn all<D: CompiledLattice>() {
    lockstep::<D, Bgk>("bouzidi_bgk", false);
    lockstep::<D, Trt>("bouzidi_trt", false);
    lockstep::<D, Bgk>("bouzidi_velocity_bgk", true);
}

#[test]
fn circle() {
    all::<D2Q9>();
}
#[test]
fn sphere() {
    all::<D3Q19>();
}
