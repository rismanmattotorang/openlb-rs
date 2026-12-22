// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: whole time steps equal OpenLB SISD bitwise, population by population.
use olb_boundary::{Boundary::*, *};
use olb_cell::Params;
use olb_core::units::Length;
use olb_descriptor::*;
use olb_dynamics::*;
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{CompiledLattice, Kernels, Order, SuperLattice};
use olb_testkit::{Golden, Hash, assert_bits, at};

/// Rebuild the recorded set-up on any decomposition.
fn build<D: CompiledLattice, K: Collision<f64> + Kernels<D>, M: Collision<f64>>(
    g: &Golden,
    boundaries: &[(u16, Boundary)],
    parts: [usize; 3],
) -> SuperLattice<f64, D> {
    let ints = |k: &str| g.one(k).ints();
    assert_eq!(ints("dq"), [D::D as i64, D::Q as i64]);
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
    params.smagorinsky = 0.14;
    params.magic = 0.1875;
    let mut lattice =
        SuperLattice::<f64, D>::new(K::default(), geometry.grid().into(), params).unwrap();
    set_bulk(&mut lattice, &geometry, 1);
    for &(m, b) in boundaries {
        set_boundary::<M, _, _>(&mut lattice, &geometry, m, b).unwrap();
    }
    let rho = |r| 0.99 + 0.02 * at(r, 0);
    let u = |r| [1, 2, 3].map(|k| -0.05 + 0.1 * at(r, k));
    lattice.define_density(|r| (geometry.get(r) > 1).then(|| rho(r)));
    lattice.define_velocity(|r| (geometry.get(r) > 1).then(|| u(r)));
    if g.one("force").int(0) == 1 {
        lattice.define_force(|r| [4, 5, 6].map(|k| -1e-4 + 2e-4 * at(r, k)));
    }
    lattice.define_equilibrium(|r| (rho(r), u(r)));
    lattice
}

fn hash<D: CompiledLattice>(l: &SuperLattice<f64, D>) -> u64 {
    let mut h = Hash::default();
    for r in l.spec().iter() {
        l.populations(r)
            .unwrap()
            .as_ref()
            .iter()
            .for_each(|&v| h.add(v));
    }
    h.0
}

/// `K` collides the bulk and `M` the walls.
fn lockstep<D: CompiledLattice, K: Collision<f64> + Kernels<D>, M: Collision<f64>>(
    case: &str,
    boundaries: &[(u16, Boundary)],
) {
    let unit = format!("lockstep/{}/{case}", D::NAME);
    let g = Golden::load(&unit);
    let mut lattice = build::<D, K, M>(&g, boundaries, [1; 3]);
    lattice.initialize();
    let mut dump = g.all("f");
    let last = g.all("step").count() as i64 - 1;
    assert!(last >= 5);
    for (line, stat) in g
        .all("step")
        .zip(std::iter::once(None).chain(g.all("stat").map(Some)))
    {
        let step = line.int(0);
        if step > 0 {
            lattice.step_with_statistics();
        }
        if step == 1 || step == last {
            for r in lattice.spec().iter() {
                let what = format!("{unit} step {step} cell {r:?}");
                assert_bits(
                    &what,
                    lattice.populations(r).unwrap().as_ref(),
                    &dump.next().unwrap().reals(),
                );
            }
        }
        assert_eq!(
            hash(&lattice),
            line.bits(1),
            "{unit}: populations differ after step {step}"
        );
        if let Some(stat) = stat {
            assert_eq!(stat.int(0), step);
            let s = lattice.statistics();
            let want = [stat.real(1), stat.real(2), stat.real(3)];
            assert_bits(
                &format!("{unit} statistics {step}"),
                &[s.average_rho, s.average_energy, s.max_u],
                &want,
            );
        }
    }
    decomposition_independent::<D, K, M>(&g, boundaries, &unit);
}

/// Theorem 7: in deterministic order the result does not depend on the decomposition.
fn decomposition_independent<
    D: CompiledLattice,
    K: Collision<f64> + Kernels<D>,
    M: Collision<f64>,
>(
    g: &Golden,
    boundaries: &[(u16, Boundary)],
    unit: &str,
) {
    let run = |parts| {
        let mut l = build::<D, K, M>(g, boundaries, parts);
        l.order = Order::Deterministic;
        l.initialize();
        (0..12).for_each(|_| l.step_with_statistics());
        (hash(&l), l.statistics())
    };
    let z = if D::D == 3 { 2 } else { 1 };
    let one = run([1; 3]);
    for parts in [[2, 1, 1], [1, 2, z], [3, 2, z]] {
        assert_eq!(run(parts), one, "{unit} on {parts:?} blocks");
    }
}

fn bulk<D: CompiledLattice>() {
    lockstep::<D, Bgk, Bgk>("periodic_bgk", &[]);
    lockstep::<D, ConstRhoBgk, ConstRhoBgk>("periodic_const_rho_bgk", &[]);
    lockstep::<D, Trt, Bgk>("periodic_trt", &[]);
    lockstep::<D, Rlb, Bgk>("periodic_rlb", &[]);
    lockstep::<D, SmagorinskyBgk, Bgk>("periodic_smagorinsky_bgk", &[]);
    lockstep::<D, Guo<SmagorinskyBgk>, Bgk>("periodic_smagorinsky_forced_bgk", &[]);
}

fn bounce_back<D: CompiledLattice>() {
    lockstep::<D, Guo<Bgk>, Bgk>("channel_bounce_back_forced", &[(2, BounceBack)]);
    lockstep::<D, Guo<Bgk>, Bgk>("obstacle_bounce_back_forced", &[(2, BounceBack)]);
}

fn velocity<D: CompiledLattice>() {
    lockstep::<D, Bgk, Bgk>("box_interpolated_bgk", &[(2, InterpolatedVelocity)]);
    lockstep::<D, ConstRhoBgk, ConstRhoBgk>(
        "box_interpolated_const_rho_bgk",
        &[(2, InterpolatedVelocity)],
    );
    lockstep::<D, Bgk, Bgk>("box_local_bgk", &[(2, LocalVelocity)]);
    lockstep::<D, Bgk, Bgk>("ell_interpolated_bgk", &[(2, InterpolatedVelocity)]);
    lockstep::<D, Bgk, Bgk>("ell_local_bgk", &[(2, LocalVelocity)]);
    lockstep::<D, Bgk, Bgk>("channel_interpolated_bgk", &[(2, InterpolatedVelocity)]);
}

fn pressure<D: CompiledLattice>() {
    for axis in ["x", "y"] {
        let set = |v, p| [(2, v), (3, v), (4, p)];
        lockstep::<D, Bgk, Bgk>(
            &format!("duct_{axis}_interpolated"),
            &set(InterpolatedVelocity, InterpolatedPressure),
        );
        lockstep::<D, Bgk, Bgk>(
            &format!("duct_{axis}_local"),
            &set(LocalVelocity, LocalPressure),
        );
    }
}

macro_rules! suite {
    ($($name:ident: $f:ident::<$d:ty>;)*) => { $(#[test] fn $name() { $f::<$d>(); })* };
}
suite! {
    d2q9_bulk: bulk::<D2Q9>;
    d2q9_bounce_back: bounce_back::<D2Q9>;
    d2q9_velocity: velocity::<D2Q9>;
    d2q9_pressure: pressure::<D2Q9>;
    d3q19_bulk: bulk::<D3Q19>;
    d3q19_bounce_back: bounce_back::<D3Q19>;
    d3q19_velocity: velocity::<D3Q19>;
    d3q19_pressure: pressure::<D3Q19>;
}

#[test]
fn d3q27() {
    lockstep::<D3Q27, Bgk, Bgk>("periodic_bgk", &[]);
    lockstep::<D3Q27, Bgk, Bgk>("box_local_bgk", &[(2, LocalVelocity)]);
}

/// A pressure condition on a corner is refused, not ignored.
#[test]
fn unsupported_cells_are_an_error() {
    let grid = CuboidDecomposition::new(2, Point::default(), Length::new(1.0), [6, 6, 1]).unwrap();
    let geometry =
        SuperGeometry::from_fn(grid, |r| if r[0] % 5 == 0 || r[1] % 5 == 0 { 2 } else { 1 });
    let mut l =
        SuperLattice::<f64, D2Q9>::new(Bgk, geometry.grid().into(), Params::new(1.0)).unwrap();
    let e = set_boundary::<Bgk, _, _>(&mut l, &geometry, 2, LocalPressure).unwrap_err();
    assert!(
        matches!(
            e,
            BoundaryError::Unsupported {
                cell: [0, 0, 0],
                ..
            }
        ),
        "{e}"
    );
}

/// Cases run in deterministic order. Where operators of one level do not read each other's
/// cells, that order must still equal OpenLB bitwise; the levels themselves must be kept.
#[test]
fn deterministic_order_equals_upstream_without_interaction() {
    fn check<D: CompiledLattice>(case: &str, boundaries: &[(u16, Boundary)]) {
        let g = Golden::load(&format!("lockstep/{}/{case}", D::NAME));
        let mut l = build::<D, Bgk, Bgk>(&g, boundaries, [2, 1, 1]);
        l.order = Order::Deterministic;
        l.initialize();
        for line in g.all("step") {
            if line.int(0) > 0 {
                l.step();
            }
            assert_eq!(hash(&l), line.bits(1), "{} {case}", D::NAME);
        }
    }
    for case in ["box", "ell", "channel"] {
        check::<D2Q9>(
            &format!("{case}_interpolated_bgk"),
            &[(2, InterpolatedVelocity)],
        );
    }
    check::<D2Q9>("box_local_bgk", &[(2, LocalVelocity)]);
    check::<D3Q19>("box_local_bgk", &[(2, LocalVelocity)]);
    check::<D3Q19>("periodic_bgk", &[]);
}
