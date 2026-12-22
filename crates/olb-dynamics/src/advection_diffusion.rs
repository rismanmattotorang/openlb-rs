// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2008 Orestis Malaspinas, Andrea Parmigiani, Jonas Latt
//   Copyright (C) 2015 Mathias J. Krause, Asher Zarth
//   Copyright (C) 2019 Fabian Klemens, Davide Dapelo, Julius Woerner
//! Transport of a scalar, such as temperature or concentration, in a given velocity field.
//!
//! The scalar is the density of a second lattice. Its velocity comes from outside, and the
//! equilibrium is of first order, for which D2Q5 and D3Q7 are isotropic enough.
//!
//! Upstream: src/dynamics/advectionDiffusionDynamics.h,
//! src/boundary/dynamics/advectionDiffusionBoundaries.h @ 11b5b76e

use crate::equilibrium::norm_sqr;
use crate::momenta::{Bulk, Momenta};
use olb_cell::{Cell, CellStatistic, Params};
use olb_core::Real;
use olb_descriptor::Descriptor;

/// First-order equilibrium of population `i`, minus its weight.
#[inline(always)]
pub fn first_order<R: Real, D: Descriptor>(i: usize, rho: R, u: &[R; 3]) -> R {
    let mut cu = R::zero();
    for d in 0..D::D {
        cu = cu + D::c::<R>(i, d) * u[d];
    }
    rho * D::t::<R>(i) * (R::one() + cu * D::inv_cs2::<R>()) - D::t::<R>(i)
}

/// All first-order equilibrium populations.
#[inline(always)]
pub fn first_order_all<R: Real, D: Descriptor>(rho: R, u: &[R; 3]) -> D::Pops<R> {
    D::pops(|i| first_order::<R, D>(i, rho, u))
}

/// Relaxation of the scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Transport {
    /// Single relaxation time.
    #[default]
    Bgk,
    /// Two relaxation times: with a fixed magic parameter, walls stay in place for every
    /// diffusivity.
    Trt,
    /// Upstream's version of [`Transport::Trt`] for comparison with OpenLB. It exchanges the
    /// two rates, so that the diffusivity follows from the magic parameter and not from the
    /// relaxation time that was asked for (finding F27).
    UpstreamTrt,
    /// Only the flux relaxes, all higher moments are set to equilibrium.
    Rlb,
}

impl Transport {
    /// Name as used in case files and golden data.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bgk => "ad_bgk",
            Self::Trt => "ad_trt_corrected",
            Self::UpstreamTrt => "ad_trt",
            Self::Rlb => "ad_rlb",
        }
    }

    /// Collide a bulk cell. The velocity is the prescribed one of the cell.
    #[inline(always)]
    pub fn collide<R: Real, D: Descriptor, C: Cell<R, D>>(
        self,
        cell: &mut C,
        p: &Params<R>,
    ) -> CellStatistic<R> {
        let rho = Momenta::<R, D>::rho(&Bulk, cell);
        self.collide_towards::<R, D, C>(rho, cell, p)
    }

    /// Collide a cell towards the equilibrium of the scalar `rho`.
    #[inline(always)]
    pub fn collide_towards<R: Real, D: Descriptor, C: Cell<R, D>>(
        self,
        rho: R,
        cell: &mut C,
        p: &Params<R>,
    ) -> CellStatistic<R> {
        let u = cell.velocity();
        let eq = first_order_all::<R, D>(rho, &u);
        let eq = eq.as_ref();
        let (half, relax) = (R::from_ratio(1, 2), R::one() - p.omega);
        match self {
            Self::Bgk => {
                for i in 0..D::Q {
                    cell.set_pop(i, cell.pop(i) * relax + p.omega * eq[i]);
                }
            }
            Self::Trt | Self::UpstreamTrt => {
                let other = R::one() / (p.magic / (R::one() / p.omega - half) + half);
                let (even, odd) = match self {
                    Self::UpstreamTrt => (p.omega, other),
                    _ => (other, p.omega),
                };
                let f: D::Pops<R> = D::pops(|i| cell.pop(i));
                let f = f.as_ref();
                for i in 0..D::Q {
                    let o = usize::from(D::OPPOSITE[i]);
                    let plus = half * (f[i] + f[o]) - half * (eq[i] + eq[o]);
                    let minus = half * (f[i] - f[o]) - half * (eq[i] - eq[o]);
                    cell.set_pop(i, f[i] - (even * plus + odd * minus));
                }
            }
            Self::Rlb => {
                let mut flux = [R::zero(); 3];
                for i in 0..D::Q {
                    for d in 0..D::D {
                        flux[d] = flux[d] + D::c::<R>(i, d) * (cell.pop(i) - eq[i]);
                    }
                }
                for i in 0..D::Q {
                    let mut neq = R::zero();
                    for d in 0..D::D {
                        neq = neq + D::c::<R>(i, d) * flux[d];
                    }
                    let neq = neq * (D::t::<R>(i) * D::inv_cs2::<R>());
                    cell.set_pop(i, eq[i] + relax * neq);
                }
            }
        }
        CellStatistic {
            rho,
            u_sqr: norm_sqr::<R, D>(&u),
        }
    }
}

/// The outward normal for which upstream computes an edge of a 3-D wall. It exchanges the
/// two components of an edge along y, so that it completes the wrong populations where the
/// two differ (finding F26). Only a comparison with OpenLB needs this.
pub fn upstream_edge(normal: [i8; 3]) -> [i8; 3] {
    match normal {
        [x, 0, z] if x != 0 && z != 0 => [z, 0, x],
        n => n,
    }
}

/// A wall that keeps the scalar at a prescribed value, the density of the cell. `normal`
/// points out of the domain; at edges and corners it has several components. The wall cells
/// relax with [`Transport::Rlb`].
#[inline(always)]
pub fn fixed_value<R: Real, D: Descriptor, C: Cell<R, D>>(
    normal: [i8; 3],
    cell: &mut C,
    p: &Params<R>,
) -> CellStatistic<R> {
    let value = cell.density();
    let unknown = |i: usize| (0..D::D).map(|d| D::C[i][d] * normal[d]).sum::<i8>() < 0;
    if normal.iter().filter(|&&n| n != 0).count() == 1 {
        // one population is missing: it completes the sum
        let mut known = R::zero();
        for i in (0..D::Q).filter(|&i| !unknown(i)) {
            known = known + cell.pop(i);
        }
        for i in (0..D::Q).filter(|&i| unknown(i)) {
            cell.set_pop(i, value - R::one() - known);
        }
        return Transport::Rlb.collide_towards::<R, D, C>(value, cell, p);
    }
    // bounce-back of the non-equilibrium part
    let u = cell.velocity();
    for i in (0..D::Q).filter(|&i| unknown(i)) {
        let o = usize::from(D::OPPOSITE[i]);
        cell.set_pop(
            i,
            first_order::<R, D>(i, value, &u) - (cell.pop(o) - first_order::<R, D>(o, value, &u)),
        );
    }
    if D::D == 2 {
        // upstream does not pass the prescribed value to the collision of a 2-D corner
        return Transport::Rlb.collide::<R, D, C>(cell, p);
    }
    Transport::Rlb.collide_towards::<R, D, C>(value, cell, p)
}
