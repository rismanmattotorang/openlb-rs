// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2006, 2007 Jonas Latt, 2012, 2015 Mathias J. Krause, Patrick Nathen
//   Copyright (C) 2021 Adrian Kummerlaender
//! Collision operators.
//!
//! Upstream: src/dynamics/{collision,collisionLES,forcing,dynamics}.h @ 11b5b76e

use crate::equilibrium::{from_pi, norm_sqr, regularized, second_order_all};
use crate::fast;
use crate::momenta::Bulk;
use crate::momenta::{Forced, Momenta};
use olb_cell::{Cell, CellStatistic, Params};
use olb_core::{Real, Sqrt};
use olb_descriptor::{Descriptor, NavierStokes};

/// A local collision operator.
pub trait Collision<R: Real>: Copy + Default + Send + Sync + 'static {
    /// Name as used in case files and golden data.
    const NAME: &'static str;
    /// Does the operator read the body force?
    const FORCED: bool = false;
    /// Does the operator read the average density of the previous step?
    const AVERAGE_RHO: bool = false;

    /// Collide one cell in place.
    ///
    /// `p` is a per-cell copy: a turbulence model replaces `omega`, and forcing then uses
    /// the replaced value.
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R>;

    /// The same operator on a bulk cell, written for few operations: equal in exact
    /// arithmetic, different in rounding. The kernel generator uses it in fast mode.
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        Self::collide::<D, _, C>(Bulk, cell, p)
    }

    /// Macroscopic density and velocity as this operator defines them.
    #[inline(always)]
    fn rho_u<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &C,
    ) -> (R, [R; 3]) {
        momenta.rho_u(cell)
    }

    /// Non-equilibrium stress as this operator defines it.
    #[inline(always)]
    fn stress<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(momenta: M, cell: &C) -> [R; 6] {
        let (rho, u) = momenta.rho_u(cell);
        momenta.stress(cell, rho, &u)
    }
}

/// Moments, equilibrium and statistic of a cell.
#[inline(always)]
fn equilibrium<R: Real, D: Descriptor, M: Momenta<R, D>, C: Cell<R, D>>(
    momenta: M,
    cell: &C,
) -> (D::Pops<R>, CellStatistic<R>) {
    let (rho, u) = momenta.rho_u(cell);
    (
        second_order_all::<R, D>(rho, &u),
        CellStatistic {
            rho,
            u_sqr: norm_sqr::<R, D>(&u),
        },
    )
}

/// Single relaxation time.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bgk;
impl<R: Real> Collision<R> for Bgk {
    const NAME: &'static str = "bgk";
    #[inline(always)]
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R> {
        let (eq, stat) = equilibrium::<R, D, M, C>(momenta, cell);
        for i in 0..D::Q {
            cell.set_pop(
                i,
                cell.pop(i) * (R::one() - p.omega) + p.omega * eq.as_ref()[i],
            );
        }
        stat
    }
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        fast::bgk::<R, D, C>(cell, p.omega)
    }
}

/// BGK that rescales the density towards a global average of one.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstRhoBgk;
impl<R: Real> Collision<R> for ConstRhoBgk {
    const NAME: &'static str = "const_rho_bgk";
    const AVERAGE_RHO: bool = true;
    #[inline(always)]
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R> {
        let (eq, stat) = equilibrium::<R, D, M, C>(momenta, cell);
        let delta = R::one() - p.average_rho;
        let ratio = R::one() + delta / stat.rho;
        for i in 0..D::Q {
            let (e, t) = (eq.as_ref()[i], D::t::<R>(i));
            cell.set_pop(
                i,
                ratio * (e + t) - t + (R::one() - p.omega) * (cell.pop(i) - e),
            );
        }
        CellStatistic {
            rho: stat.rho + delta,
            u_sqr: stat.u_sqr,
        }
    }
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        fast::const_rho_bgk::<R, D, C>(cell, p)
    }
}

/// Relaxation frequency of the odd moments for a given magic parameter.
#[inline(always)]
fn odd_omega<R: Real>(p: &Params<R>) -> R {
    let half = R::from_ratio(1, 2);
    R::one() / (p.magic / (R::one() / p.omega - half) + half)
}

/// Two relaxation times with a fixed magic parameter.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trt;
impl<R: Real> Collision<R> for Trt {
    const NAME: &'static str = "trt";
    #[inline(always)]
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R> {
        let half = R::from_ratio(1, 2);
        let (eq, stat) = equilibrium::<R, D, M, C>(momenta, cell);
        let opp = |i: usize| usize::from(D::OPPOSITE[i]);
        let f: D::Pops<R> = D::pops(|i| cell.pop(i));
        let (f, eq) = (f.as_ref(), eq.as_ref());
        let omega2 = odd_omega(p);
        for i in 0..D::Q {
            let plus = half * (f[i] + f[opp(i)]) - half * (eq[i] + eq[opp(i)]);
            let minus = half * (f[i] - f[opp(i)]) - half * (eq[i] - eq[opp(i)]);
            cell.set_pop(i, f[i] - (p.omega * plus + omega2 * minus));
        }
        stat
    }
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        fast::trt::<R, D, C>(cell, p.omega, odd_omega(p))
    }
}

/// Regularised BGK (Latt and Chopard).
#[derive(Clone, Copy, Debug, Default)]
pub struct Rlb;
impl<R: Real> Collision<R> for Rlb {
    const NAME: &'static str = "rlb";
    #[inline(always)]
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R> {
        let (rho, u) = momenta.rho_u(cell);
        let pi = momenta.stress(cell, rho, &u);
        let (eq, stat) = equilibrium::<R, D, M, C>(momenta, cell);
        let relax = R::one() - p.omega;
        cell.set_pop(0, eq.as_ref()[0] + relax * from_pi::<R, D>(0, &pi));
        for i in 1..=D::Q / 2 {
            let neq = relax * from_pi::<R, D>(i, &pi);
            cell.set_pop(i, eq.as_ref()[i] + neq);
            cell.set_pop(i + D::Q / 2, eq.as_ref()[i + D::Q / 2] + neq);
        }
        stat
    }
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        fast::rlb::<R, D, C>(cell, p.omega)
    }
}

/// BGK with the Smagorinsky eddy viscosity.
#[derive(Clone, Copy, Debug, Default)]
pub struct SmagorinskyBgk;
impl<R: Sqrt> Collision<R> for SmagorinskyBgk {
    const NAME: &'static str = "smagorinsky_bgk";
    #[inline(always)]
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R> {
        let (rho, u) = momenta.rho_u(cell);
        let pi = momenta.stress(cell, rho, &u);
        let two = R::int(2);
        let mut sqr = pi[0] * pi[0] + two * pi[1] * pi[1] + pi[2] * pi[2];
        if D::D == 3 {
            sqr = sqr + (pi[2] * pi[2] + pi[3] * pi[3] + two * pi[4] * pi[4] + pi[5] * pi[5]);
        }
        let inv = D::inv_cs2::<R>();
        let factor = p.smagorinsky * p.smagorinsky * inv * inv * two * two.sqrt();
        let tau = R::one() / p.omega;
        let eddy = R::from_ratio(1, 2) * ((tau * tau + factor / rho * sqr.sqrt()).sqrt() - tau);
        p.omega = R::one() / (tau + eddy);
        Bgk::collide::<D, M, C>(momenta, cell, p)
    }
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        fast::smagorinsky_bgk::<R, D, C>(cell, p)
    }
}

/// Body force after Guo, Zheng and Shi around any collision operator.
#[derive(Clone, Copy, Debug, Default)]
pub struct Guo<K>(pub K);

macro_rules! guo {
    ($scalar:ident, $inner:ty, $name:literal, $fast:expr) => {
        impl<R: $scalar> Collision<R> for Guo<$inner> {
            const NAME: &'static str = $name;
            const FORCED: bool = true;
            #[inline(always)]
            fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
                momenta: M,
                cell: &mut C,
                p: &mut Params<R>,
            ) -> CellStatistic<R> {
                let forced = Forced(momenta);
                let (rho, u) = Momenta::<R, D>::rho_u(&forced, cell);
                <$inner as Collision<R>>::collide::<D, Forced<M>, C>(forced, cell, p);
                add_force::<R, D, C>(cell, rho, &u, p.omega);
                CellStatistic {
                    rho,
                    u_sqr: norm_sqr::<R, D>(&u),
                }
            }
            #[inline(always)]
            fn fast<D: NavierStokes, C: Cell<R, D>>(
                cell: &mut C,
                p: &mut Params<R>,
            ) -> CellStatistic<R> {
                $fast(cell, p)
            }
            #[inline(always)]
            fn rho_u<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
                momenta: M,
                cell: &C,
            ) -> (R, [R; 3]) {
                Momenta::<R, D>::rho_u(&Forced(momenta), cell)
            }
            #[inline(always)]
            fn stress<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
                momenta: M,
                cell: &C,
            ) -> [R; 6] {
                let forced = Forced(momenta);
                let (rho, u) = Momenta::<R, D>::rho_u(&forced, cell);
                Momenta::<R, D>::stress(&forced, cell, rho, &u)
            }
        }
    };
}
guo!(Real, Bgk, "forced_bgk", |cell, p: &mut Params<R>| {
    fast::forced_bgk::<R, D, C>(cell, p.omega)
});
guo!(Real, Trt, "forced_trt", |cell, p: &mut Params<R>| {
    fast::forced_trt::<R, D, C>(cell, p.omega, odd_omega(p), p.omega)
});
guo!(
    Sqrt,
    SmagorinskyBgk,
    "smagorinsky_forced_bgk",
    |cell, p: &mut Params<R>| fast::smagorinsky_forced_bgk::<R, D, C>(cell, p)
);

#[inline(always)]
fn add_force<R: Real, D: Descriptor, C: Cell<R, D>>(cell: &mut C, rho: R, u: &[R; 3], omega: R) {
    let inv = D::inv_cs2::<R>();
    let inv4 = inv * inv;
    let force = cell.force();
    let scale = rho * (R::one() - omega * R::from_ratio(1, 2));
    for i in 0..D::Q {
        let mut cu = R::zero();
        for d in 0..D::D {
            cu = cu + D::c::<R>(i, d) * u[d];
        }
        cu = cu * inv4;
        let mut term = R::zero();
        for d in 0..D::D {
            let c = D::c::<R>(i, d);
            term = term + ((c - u[d]) * inv + cu * c) * force[d];
        }
        cell.set_pop(i, cell.pop(i) + term * (scale * D::t::<R>(i)));
    }
}

/// TRT with a body force, each parity scaled by its own relaxation frequency.
///
/// This is not `Guo<Trt>`. Upstream scales the whole force term with the frequency of the
/// even moments. The odd part carries the momentum, so there the fluid receives
/// `F · (1 + (ω⁻ − ω⁺)/2)` instead of `F`. `Guo<Trt>` keeps that behaviour for comparison
/// with the oracle; simulations use this operator.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForcedTrt;
impl<R: Real> Collision<R> for ForcedTrt {
    const NAME: &'static str = "forced_trt_split";
    const FORCED: bool = true;
    #[inline(always)]
    fn collide<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &mut C,
        p: &mut Params<R>,
    ) -> CellStatistic<R> {
        let forced = Forced(momenta);
        let (rho, u) = Momenta::<R, D>::rho_u(&forced, cell);
        Trt::collide::<D, Forced<M>, C>(forced, cell, p);
        let (inv, half) = (D::inv_cs2::<R>(), R::from_ratio(1, 2));
        let force = cell.force();
        let even = rho * (R::one() - half * p.omega);
        let odd = rho * (R::one() - half * odd_omega(p));
        let dot = |a: &[R; 3], b: &[R; 3]| (0..D::D).fold(R::zero(), |s, d| s + a[d] * b[d]);
        let uf = dot(&u, &force);
        for i in 0..D::Q {
            let c: [R; 3] = std::array::from_fn(|d| D::c::<R>(i, d));
            let (cu, cf) = (dot(&c, &u), dot(&c, &force));
            let term = odd * inv * cf + even * inv * (inv * cu * cf - uf);
            cell.set_pop(i, cell.pop(i) + D::t::<R>(i) * term);
        }
        CellStatistic {
            rho,
            u_sqr: norm_sqr::<R, D>(&u),
        }
    }
    #[inline(always)]
    fn rho_u<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
        momenta: M,
        cell: &C,
    ) -> (R, [R; 3]) {
        Momenta::<R, D>::rho_u(&Forced(momenta), cell)
    }
    #[inline(always)]
    fn stress<D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(momenta: M, cell: &C) -> [R; 6] {
        let forced = Forced(momenta);
        let (rho, u) = Momenta::<R, D>::rho_u(&forced, cell);
        Momenta::<R, D>::stress(&forced, cell, rho, &u)
    }
    #[inline(always)]
    fn fast<D: NavierStokes, C: Cell<R, D>>(cell: &mut C, p: &mut Params<R>) -> CellStatistic<R> {
        fast::forced_trt::<R, D, C>(cell, p.omega, odd_omega(p), odd_omega(p))
    }
}

/// Full-way bounce-back: every population is reversed.
#[inline(always)]
pub fn bounce_back<R: Real, D: Descriptor, C: Cell<R, D>>(cell: &mut C) {
    for i in 1..=D::Q / 2 {
        let (a, b) = (cell.pop(i), cell.pop(i + D::Q / 2));
        cell.set_pop(i, b);
        cell.set_pop(i + D::Q / 2, a);
    }
}

/// Regularise a boundary cell, then collide it with `K`.
#[inline(always)]
pub fn combined_rlb<K: Collision<R>, R: Real, D: NavierStokes, M: Momenta<R, D>, C: Cell<R, D>>(
    momenta: M,
    cell: &mut C,
    p: &mut Params<R>,
) -> CellStatistic<R> {
    let (rho, u) = momenta.rho_u(cell);
    let pi = momenta.stress(cell, rho, &u);
    let pops = regularized::<R, D>(rho, &u, &pi);
    for i in 0..D::Q {
        cell.set_pop(i, pops.as_ref()[i]);
    }
    K::collide::<D, M, C>(momenta, cell, p)
}
