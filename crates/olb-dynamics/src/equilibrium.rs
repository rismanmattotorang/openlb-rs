// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2006, 2007 Jonas Latt
//   Copyright (C) 2021 Adrian Kummerlaender
//! Equilibrium and non-equilibrium expansions. All values are deviations `f − t`.
//!
//! Upstream: src/dynamics/lbm.h @ 11b5b76e

use olb_core::Real;
use olb_descriptor::Descriptor;

/// Squared Euclidean norm over the lattice dimension.
#[inline(always)]
pub fn norm_sqr<R: Real, D: Descriptor>(u: &[R; 3]) -> R {
    let mut s = u[0] * u[0];
    for d in 1..D::D {
        s = s + u[d] * u[d];
    }
    s
}

/// Second-order equilibrium of population `i`, minus its weight.
#[inline(always)]
pub fn second_order<R: Real, D: Descriptor>(i: usize, rho: R, u: &[R; 3], u_sqr: R) -> R {
    let inv = D::inv_cs2::<R>();
    let half = R::from_ratio(1, 2);
    let mut cu = R::zero();
    for d in 0..D::D {
        cu = cu + D::c::<R>(i, d) * u[d];
    }
    rho * D::t::<R>(i) * (R::one() + inv * cu + inv * inv * half * cu * cu - inv * half * u_sqr)
        - D::t::<R>(i)
}

/// All second-order equilibrium populations.
#[inline(always)]
pub fn second_order_all<R: Real, D: Descriptor>(rho: R, u: &[R; 3]) -> D::Pops<R> {
    let u_sqr = norm_sqr::<R, D>(u);
    D::pops(|i| second_order::<R, D>(i, rho, u, u_sqr))
}

/// Non-equilibrium population `i` from the non-equilibrium stress.
#[inline(always)]
pub fn from_pi<R: Real, D: Descriptor>(i: usize, pi: &[R; 6]) -> R {
    let inv = D::inv_cs2::<R>();
    let mut sum = R::zero();
    let mut k = 0;
    for a in 0..D::D {
        for b in a..D::D {
            let cc = R::int(i64::from(D::C[i][a]) * i64::from(D::C[i][b]));
            let q = if a == b {
                cc - R::one() / inv
            } else {
                cc * R::int(2)
            };
            sum = sum + q * pi[k];
            k += 1;
        }
    }
    sum * (D::t::<R>(i) * inv * inv / R::int(2))
}

/// Regularised populations: equilibrium plus the part carried by the stress.
#[inline(always)]
pub fn regularized<R: Real, D: Descriptor>(rho: R, u: &[R; 3], pi: &[R; 6]) -> D::Pops<R> {
    let eq = second_order_all::<R, D>(rho, u);
    D::pops(|i| eq.as_ref()[i] + from_pi::<R, D>(i, pi))
}
