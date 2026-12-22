// SPDX-License-Identifier: GPL-3.0-or-later
//! Generated kernels against the operators they were generated from.
use olb_cell::{CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::*;
use olb_dynamics::*;
use olb_kernels::{CompiledLattice, Kernels};
use olb_testkit::Rng;

fn sample<R: Float, D: Descriptor>(rng: &mut Rng, size: f64) -> (LocalCell<R, D>, Params<R>) {
    // zeros of both signs are the inputs an optimiser gets wrong
    let mut draw = |size: f64| match rng.next_u64() % 8 {
        0 => R::from_f64(0.0),
        1 => R::from_f64(-0.0),
        _ => R::from_f64(rng.range(-size, size)),
    };
    let mut c = LocalCell::<R, D>::new(D::pops(|_| draw(size)));
    c.force = std::array::from_fn(|d| if d < D::D { draw(size) } else { R::zero() });
    let mut p = Params::new(R::from_f64(rng.range(0.55, 1.95)));
    p.smagorinsky = R::from_f64(rng.range(0.05, 0.2));
    p.average_rho = R::from_f64(rng.range(0.95, 1.05));
    (c, p)
}

fn bits<R: Float>(pops: &[R], s: CellStatistic<R>) -> Vec<u64> {
    let all = pops.iter().chain([&s.rho, &s.u_sqr]);
    all.map(|v| v.to_f64().to_bits()).collect()
}

/// Packet 2.2: bitwise equal for every model and lattice, in both precisions.
fn exact<K: Collision<R> + Kernels<D>, R: Float, D: NavierStokes>() {
    let mut rng = Rng(41);
    for n in 0..300 {
        let (mut a, p) = sample::<R, D>(&mut rng, if n < 100 { 0.02 } else { 1e-9 });
        let mut b = a.pops;
        let x = K::collide::<D, _, _>(Bulk, &mut a, &mut { p });
        let y = <K as Kernels<D>>::exact(&mut b, &a.force, &p);
        assert_eq!(
            bits(a.pops.as_ref(), x),
            bits(b.as_ref(), y),
            "{} {}",
            K::NAME,
            D::NAME
        );
    }
}

/// Class T1′ in the maximum norm of a cell: 1e-12 in double and 1e-5 in single precision.
fn fast<K: Collision<R> + Kernels<D>, R: Float, D: NavierStokes>() {
    let mut rng = Rng(43);
    let limit = if R::BYTES == 8 { 1e-12 } else { 1e-5 };
    for _ in 0..300 {
        let (mut a, p) = sample::<R, D>(&mut rng, 0.02);
        let mut b = a.pops;
        K::collide::<D, _, _>(Bulk, &mut a, &mut { p });
        <K as Kernels<D>>::fast(&mut b, &a.force, &p);
        let (mut error, mut size) = (0.0f64, 0.0f64);
        for (i, (x, y)) in a.pops.as_ref().iter().zip(b.as_ref()).enumerate() {
            error = error.max((x.to_f64() - y.to_f64()).abs());
            size = size.max((D::t::<f64>(i) + x.to_f64()).abs());
        }
        assert!(error < limit * size, "{} {}: {error:e}", K::NAME, D::NAME);
    }
}

fn all<D: CompiledLattice>() {
    macro_rules! check {
        ($($k:ty),*) => {$(
            exact::<$k, f64, D>();
            exact::<$k, f32, D>();
            fast::<$k, f64, D>();
            fast::<$k, f32, D>();
        )*};
    }
    check!(Bgk, ConstRhoBgk, Trt, Rlb, SmagorinskyBgk);
    check!(Guo<Bgk>, Guo<Trt>, Guo<SmagorinskyBgk>, ForcedTrt);
}

#[test]
fn d2q9() {
    all::<D2Q9>();
}
#[test]
fn d3q15() {
    all::<D3Q15>();
}
#[test]
fn d3q19() {
    all::<D3Q19>();
}
#[test]
fn d3q27() {
    all::<D3Q27>();
}

/// An operator without generated kernels works through `plain_kernels!`.
#[test]
fn foreign_model() {
    #[derive(Clone, Copy, Debug, Default)]
    struct Mine;
    impl<R: olb_core::Real> Collision<R> for Mine {
        const NAME: &'static str = "mine";
        fn collide<D: NavierStokes, M: Momenta<R, D>, C: olb_cell::Cell<R, D>>(
            momenta: M,
            cell: &mut C,
            p: &mut Params<R>,
        ) -> CellStatistic<R> {
            Bgk::collide::<D, M, C>(momenta, cell, p)
        }
    }
    olb_kernels::plain_kernels!(Mine);
    exact::<Mine, f64, D3Q19>();
}
