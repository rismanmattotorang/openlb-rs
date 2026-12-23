// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2018 Robin Trunk, Sam Avis
//   Copyright (C) 2020, 2021 Adrian Kummerlaender
//! Collisions of the two-phase models. What the phases do to each other comes from a
//! coupling between two steps, see `olb-couplings`.

use crate::equilibrium::{norm_sqr, second_order_all};
use crate::momenta::{Bulk, Momenta};
use olb_cell::{Cell, CellStatistic};
use olb_core::Real;
use olb_descriptor::NavierStokes;

/// BGK towards a velocity that is shifted by the force, for the pseudopotential model of Shan
/// and Chen. The velocity of the cell is the one without the force.
///
/// X. Shan, H. Chen, Phys. Rev. E 47 (1993), 1815.
///
/// Upstream: ForcedShanChenBGKdynamics in src/dynamics/dynamics.h with
/// ExternalVelocityTuple @ 11b5b76e
#[inline(always)]
pub fn shan_chen<R: Real, D: NavierStokes, C: Cell<R, D>>(
    cell: &mut C,
    omega: R,
) -> CellStatistic<R> {
    let rho = Momenta::<R, D>::rho(&Bulk, cell);
    let (own, force) = (cell.velocity(), cell.force());
    let half = R::from_ratio(1, 2);
    let (mut real, mut shifted) = (own, own);
    for d in 0..D::D {
        real[d] = own[d] + force[d] * half;
        shifted[d] = own[d] + force[d] / omega;
    }
    let eq = second_order_all::<R, D>(rho, &shifted);
    for (i, &e) in eq.as_ref().iter().enumerate() {
        cell.set_pop(i, cell.pop(i) * (R::one() - omega) + omega * e);
    }
    CellStatistic {
        rho,
        u_sqr: norm_sqr::<R, D>(&real),
    }
}

/// Collision of the order parameter of a free-energy model: it moves with the velocity of
/// the cell and diffuses down the gradient of the chemical potential `mu`. The mobility is
/// `mobility (1/ω − 1/2)`.
///
/// Upstream: FreeEnergyBGKdynamics in src/dynamics/freeEnergyDynamics.h @ 11b5b76e, which
/// keeps the velocity in its field FORCE.
#[inline(always)]
pub fn order_parameter<R: Real, D: NavierStokes, C: Cell<R, D>>(
    cell: &mut C,
    omega: R,
    mobility: R,
    mu: R,
) -> CellStatistic<R> {
    let phi = Momenta::<R, D>::rho(&Bulk, cell);
    let u = cell.velocity();
    let eq = second_order_all::<R, D>(phi, &u);
    let rest = phi - mobility * D::inv_cs2::<R>() * mu;
    for (i, &e) in eq.as_ref().iter().enumerate() {
        let f = cell.pop(i) * (R::one() - omega) + omega * e;
        let t = D::t::<R>(i);
        cell.set_pop(
            i,
            if i == 0 {
                f + omega * (R::one() - t) * rest
            } else {
                f - omega * t * rest
            },
        );
    }
    CellStatistic {
        rho: phi,
        u_sqr: norm_sqr::<R, D>(&u),
    }
}
