// SPDX-License-Identifier: GPL-3.0-or-later
//! Properties that hold for every input: exact conservation and traceability.
use olb_cell::{Cell, LocalCell, Params};
use olb_core::trace::{Expr, trace};
use olb_core::{Rational, Real, Sqrt};
use olb_descriptor::*;
use olb_dynamics::*;
use olb_testkit::Rng;

/// Mass and momentum as exact fractions.
fn invariants<D: Descriptor>(c: &LocalCell<Rational, D>) -> [Rational; 4] {
    let mut s = [Rational::zero(); 4];
    for i in 0..D::Q {
        s[0] = s[0] + c.pop(i);
        for d in 0..3 {
            s[d + 1] = s[d + 1] + c.pop(i) * D::c::<Rational>(i, d);
        }
    }
    s
}

fn sample<D: Descriptor>(rng: &mut Rng) -> LocalCell<Rational, D> {
    // the density is fixed to one so that 128-bit fractions suffice
    let mut pops: Vec<i64> = (0..D::Q).map(|_| (rng.next_u64() % 7) as i64 - 3).collect();
    pops[0] -= pops.iter().sum::<i64>();
    LocalCell::new(D::pops(|i| Rational::from_ratio(pops[i], 24)))
}

fn conserves<K: Collision<Rational>, D: NavierStokes>() {
    let mut rng = Rng(7);
    for k in 1..8 {
        let mut c = sample::<D>(&mut rng);
        let before = invariants(&c);
        K::collide::<D, _, _>(Bulk, &mut c, &mut Params::new(Rational::from_ratio(k, 4)));
        assert_eq!(invariants(&c), before, "{} on {}", K::NAME, D::NAME);
    }
}

/// Proposition 2: conservation is exact, not approximate.
#[test]
fn collisions_conserve_mass_and_momentum_exactly() {
    fn all<D: NavierStokes>() {
        conserves::<Bgk, D>();
        conserves::<Trt, D>();
        conserves::<Rlb, D>();
        conserves::<ConstRhoBgk, D>();
    }
    all::<D2Q9>();
    all::<D3Q15>();
    all::<D3Q19>();
    all::<D3Q27>();
}

/// Momentum gained in one collision divided by the force, per axis.
fn momentum_gain<K: Collision<Rational>, D: NavierStokes>() -> [Rational; 3] {
    let mut c = sample::<D>(&mut Rng(11));
    let z = if D::D == 3 { 1 } else { 0 };
    c.force = [
        Rational::from_ratio(1, 5),
        Rational::from_ratio(-1, 3),
        Rational::from_ratio(z, 7),
    ];
    let before = invariants(&c);
    let mut p = Params::new(Rational::from_ratio(5, 4));
    p.magic = Rational::from_ratio(3, 16);
    K::collide::<D, _, _>(Bulk, &mut c, &mut p);
    let after = invariants(&c);
    assert_eq!(after[0], before[0], "{} creates mass", K::NAME);
    std::array::from_fn(|d| {
        if d < D::D {
            (after[d + 1] - before[d + 1]) / c.force[d]
        } else {
            Rational::one()
        }
    })
}

/// A body force adds exactly `F` to the momentum and nothing to the mass.
#[test]
fn forcing_adds_the_force() {
    let one = [Rational::one(); 3];
    assert_eq!(momentum_gain::<Guo<Bgk>, D2Q9>(), one);
    assert_eq!(momentum_gain::<Guo<Bgk>, D3Q19>(), one);
    assert_eq!(momentum_gain::<ForcedTrt, D2Q9>(), one);
    assert_eq!(momentum_gain::<ForcedTrt, D3Q15>(), one);
    assert_eq!(momentum_gain::<ForcedTrt, D3Q19>(), one);
}

/// Upstream's forced TRT does not: at tau = 0.8 and magic = 3/16 it applies 59/72 of `F`.
/// The golden test `collide/*/forced_trt` shows that OpenLB really behaves this way.
#[test]
fn upstream_forced_trt_applies_the_wrong_force() {
    let gain = momentum_gain::<Guo<Trt>, D3Q19>();
    assert_eq!(gain, [Rational::from_ratio(59, 72); 3]);
}

fn unpack<R: Real, D: Descriptor>(x: &[R]) -> (LocalCell<R, D>, Params<R>) {
    let mut c = LocalCell::new(D::pops(|i| x[i]));
    let q = D::Q;
    c.force = [x[q], x[q + 1], x[q + 2]];
    c.velocity = [x[q + 3], x[q + 4], x[q + 5]];
    c.density = x[q + 6];
    (
        c,
        Params {
            omega: x[q + 7],
            smagorinsky: x[q + 8],
            magic: x[q + 9],
            average_rho: x[q + 10],
        },
    )
}

fn run<K: Collision<R>, R: Sqrt, D: NavierStokes>(x: &[R], wall: Option<momenta::Wall>) -> Vec<R> {
    let (mut c, mut p) = unpack::<R, D>(x);
    match wall {
        None => K::collide::<D, _, _>(Bulk, &mut c, &mut p),
        Some(w) => combined_rlb::<K, R, D, _, _>(w, &mut c, &mut p),
    };
    c.pops.as_ref().to_vec()
}

/// Decision D11: each kernel is one straight-line program whose value is bitwise the kernel's.
fn traceable<K: Collision<f64> + Collision<Expr>, D: NavierStokes>(wall: Option<momenta::Wall>) {
    let program = trace(D::Q + 11, |x| run::<K, Expr, D>(x, wall));
    let mut rng = Rng(3);
    for _ in 0..50 {
        let mut x: Vec<f64> = (0..D::Q + 6).map(|_| rng.range(-0.02, 0.02)).collect();
        x.extend([1.01, rng.range(0.6, 1.9), 0.15, 0.2, 0.99]);
        let (a, b) = (program.eval(&x), run::<K, f64, D>(&x, wall));
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{} on {}",
                <K as Collision<f64>>::NAME,
                D::NAME
            );
        }
    }
}

#[test]
fn every_kernel_is_traceable() {
    fn all<D: NavierStokes>() {
        traceable::<Bgk, D>(None);
        traceable::<ConstRhoBgk, D>(None);
        traceable::<Trt, D>(None);
        traceable::<Rlb, D>(None);
        traceable::<SmagorinskyBgk, D>(None);
        traceable::<Guo<Bgk>, D>(None);
        traceable::<Guo<Trt>, D>(None);
        traceable::<ForcedTrt, D>(None);
        traceable::<Guo<SmagorinskyBgk>, D>(None);
        for w in [
            momenta::Wall::RegularizedVelocity { axis: 1, side: -1 },
            momenta::Wall::RegularizedPressure { axis: 0, side: 1 },
            momenta::Wall::Inner { normal: [1, -1, 0] },
        ] {
            traceable::<Bgk, D>(Some(w));
        }
    }
    all::<D2Q9>();
    all::<D3Q19>();
}
