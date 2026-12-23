// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2016 Thomas Henn, Fabian Klemens, Robin Trunk, Davide Dapelo
//   Copyright (C) 2023 Adrian Kummerlaender, Shota Ito
//! The homogenised method: a solid is a region where the fluid is pulled towards the velocity
//! of the solid. It covers porous media and bodies that move over the grid.
//!
//! The porosity of a cell is 1 in the fluid, 0 in a solid, and between them in a porous medium
//! or at the smooth edge of a body.

use crate::equilibrium::{norm_sqr, second_order_all};
use crate::momenta::{Bulk, Momenta};
use olb_cell::{Cell, CellStatistic};
use olb_core::Real;
use olb_descriptor::NavierStokes;

/// The velocity that a cell gets by the collision: towards that of the solid, and by the body
/// force. The solid sees the velocity after one half of the body force; so the balance is the
/// same whether a force or a pressure drives the flow.
#[inline(always)]
fn pulled<R: Real, D: NavierStokes>(
    u: &[R; 3],
    porosity: R,
    solid: &[R; 3],
    force: &[R; 3],
) -> [R; 3] {
    let mut plus = *u;
    for d in 0..D::D {
        let driven = u[d] + R::from_ratio(1, 2) * force[d];
        plus[d] = u[d] + (R::one() - porosity) * (solid[d] - driven) + force[d];
    }
    plus
}

/// BGK, then the difference of the equilibria for the velocity after and before the forces, of
/// A. L. Kupershtokh et al., Comput. Math. Appl. 58 (2009), 965. The momentum of the fluid
/// changes by exactly that difference. The body force is an extension; upstream has none here.
///
/// Upstream: forcing::fsi::HLBM in src/fsi/dynamics.h @ 11b5b76e
#[inline(always)]
pub fn homogenised<R: Real, D: NavierStokes, C: Cell<R, D>>(
    cell: &mut C,
    omega: R,
    porosity: R,
) -> CellStatistic<R> {
    let (rho, u) = Momenta::<R, D>::rho_u(&Bulk, cell);
    let plus = pulled::<R, D>(&u, porosity, &cell.velocity(), &cell.force());
    let eq = second_order_all::<R, D>(rho, &u);
    let new = second_order_all::<R, D>(rho, &plus);
    let (eq, new) = (eq.as_ref(), new.as_ref());
    for i in 0..D::Q {
        let f = cell.pop(i) * (R::one() - omega) + omega * eq[i];
        cell.set_pop(i, f + (new[i] - eq[i]));
    }
    CellStatistic {
        rho,
        u_sqr: norm_sqr::<R, D>(&u),
    }
}

/// Density and velocity of the fluid: the velocity is the mean of before and after the forces.
#[inline(always)]
pub fn homogenised_rho_u<R: Real, D: NavierStokes, C: Cell<R, D>>(
    cell: &C,
    porosity: R,
) -> (R, [R; 3]) {
    let (rho, u) = Momenta::<R, D>::rho_u(&Bulk, cell);
    let plus = pulled::<R, D>(&u, porosity, &cell.velocity(), &cell.force());
    let mut mean = u;
    for d in 0..D::D {
        mean[d] = R::from_ratio(1, 2) * (u[d] + plus[d]);
    }
    (rho, mean)
}

/// Force that the fluid exerts on the solid in a cell during the next collision, in lattice
/// units: what the solid takes from the momentum of the fluid.
#[inline(always)]
pub fn homogenised_drag<R: Real, D: NavierStokes, C: Cell<R, D>>(cell: &C, porosity: R) -> [R; 3] {
    let (rho, u) = Momenta::<R, D>::rho_u(&Bulk, cell);
    let force = cell.force();
    let plus = pulled::<R, D>(&u, porosity, &cell.velocity(), &force);
    let mut drag = [R::zero(); 3];
    for d in 0..D::D {
        drag[d] = rho * (u[d] + force[d] - plus[d]);
    }
    drag
}

/// Porosity of a medium with a permeability in units of the cell size squared. In a uniform
/// flow the pull `(1 − p) u` has to equal `ν U / K` with the mean velocity `U = (1 + p) u / 2`.
pub fn porosity_from_permeability(permeability: f64, viscosity: f64) -> f64 {
    let half = 0.5 * viscosity / permeability;
    ((1.0 - half) / (1.0 + half)).max(0.0)
}
