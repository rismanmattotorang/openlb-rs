// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2012, 2015 Mathias J. Krause, Vojtech Cvrcek, Davide Dapelo
//   Copyright (C) 2021 Adrian Kummerlaender, Nicolas Hafen, Mathias J. Krause
//! Generalised Newtonian fluids: the viscosity follows the shear rate.
//!
//! The relaxation frequency becomes a field. A collision estimates the shear rate with the
//! frequency of the step before and replaces it, so no iteration is needed.
//!
//! Upstream: src/dynamics/{nonNewtonianBGKdynamics,powerLawBGKdynamics}.h @ 11b5b76e

use crate::collision::{Bgk, Collision, Guo};
use crate::momenta::{Bulk, Momenta};
use olb_cell::{Cell, CellStatistic, Params};
use olb_core::Float;
use olb_descriptor::NavierStokes;

/// Kinematic viscosity as a function of the shear rate, in lattice units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Viscosity<R> {
    /// Between two plateaus: `ν∞ + (ν0 − ν∞) (1 + (λγ)^a)^((n−1)/a)`.
    CarreauYasuda {
        /// Viscosity at rest.
        nu_zero: R,
        /// Viscosity at high shear rates.
        nu_inf: R,
        /// Time constant.
        lambda: R,
        /// Exponent at high shear rates.
        n: R,
        /// Sharpness of the transition.
        a: R,
    },
    /// With a yield stress: `(k0 + k1 √γ)² / γ`.
    Casson {
        /// Square root of the yield stress over the density.
        k_zero: R,
        /// Square root of the viscosity at high shear rates.
        k_one: R,
    },
    /// Ostwald and de Waele: `m γ^(n−1)`.
    PowerLaw {
        /// Consistency.
        m: R,
        /// Exponent.
        n: R,
    },
    /// A power law with a yield stress: `m γ^(n−1) + τ/γ`.
    HerschelBulkley {
        /// Consistency.
        m: R,
        /// Exponent.
        n: R,
        /// Yield stress over the density.
        yield_stress: R,
        /// Lower bound of the shear rate, which replaces a rigid plug by a stiff fluid.
        shear_rate_min: R,
    },
}

/// A generalised Newtonian fluid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rheology<R> {
    /// Viscosity as a function of the shear rate.
    pub viscosity: Viscosity<R>,
    /// Bounds of the relaxation frequency. A fluid at rest below its yield stress has an
    /// infinite viscosity, which no explicit scheme can represent. Upstream bounds the power
    /// laws only; 0 and 2 leave every fluid as it is.
    pub omega: [R; 2],
}

fn max<R: Float>(a: R, b: R) -> R {
    if a < b { b } else { a }
}
fn min<R: Float>(a: R, b: R) -> R {
    if b < a { b } else { a }
}

impl<R: Float> Viscosity<R> {
    /// Kinematic viscosity at a shear rate.
    pub fn at(&self, gamma: R) -> R {
        let one = R::one();
        match *self {
            Self::CarreauYasuda {
                nu_zero,
                nu_inf,
                lambda,
                n,
                a,
            } => nu_inf + (nu_zero - nu_inf) * (one + (lambda * gamma).powf(a)).powf((n - one) / a),
            Self::Casson { k_zero, k_one } => {
                let gamma = max(gamma, R::EPSILON * R::int(10));
                let root = k_zero + k_one * gamma.sqrt();
                one / gamma * (root * root)
            }
            Self::PowerLaw { m, n } => m * gamma.powf(n - one),
            Self::HerschelBulkley {
                m,
                n,
                yield_stress,
                shear_rate_min,
            } => {
                let gamma = max(shear_rate_min, gamma);
                m * gamma.powf(n - one) + yield_stress / gamma
            }
        }
    }
}

impl<R: Float> Rheology<R> {
    /// Relaxation frequency at a shear rate, for a lattice with `1/cs² = inv_cs2`.
    pub fn omega_at(&self, gamma: R, inv_cs2: R) -> R {
        let omega = R::one() / (self.viscosity.at(gamma) * inv_cs2 + R::from_ratio(1, 2));
        max(min(omega, self.omega[1]), self.omega[0])
    }

    /// Collide a cell with BGK, and with a body force if `forced`. `omega` is the frequency
    /// of the last collision and receives the one of this collision.
    #[inline(always)]
    pub fn collide<D: NavierStokes, C: Cell<R, D>>(
        &self,
        cell: &mut C,
        omega: &mut R,
        forced: bool,
        params: &Params<R>,
    ) -> CellStatistic<R> {
        *omega = self.omega_at(shear_rate::<R, D, C>(cell, *omega, forced), D::inv_cs2());
        let mut p = Params {
            omega: *omega,
            ..*params
        };
        if forced {
            Guo::<Bgk>::collide::<D, _, _>(Bulk, cell, &mut p)
        } else {
            Bgk::collide::<D, _, _>(Bulk, cell, &mut p)
        }
    }
}

/// Shear rate `√(2 S:S)` of a bulk cell that relaxes with `omega`.
#[inline(always)]
pub fn shear_rate<R: Float, D: NavierStokes, C: Cell<R, D>>(cell: &C, omega: R, forced: bool) -> R {
    let (half, two) = (R::from_ratio(1, 2), R::int(2));
    let (rho, u) = Momenta::<R, D>::rho_u(&Bulk, cell);
    let mut pi = Momenta::<R, D>::stress(&Bulk, cell, rho, &u);
    if forced {
        let f = cell.force();
        let mut k = 0;
        for a in 0..D::D {
            for b in a..D::D {
                pi[k] = pi[k] + rho / two * (f[a] * u[b] + u[a] * f[b]);
                k += 1;
            }
        }
    }
    let mut sqr = pi[0] * pi[0] + two * pi[1] * pi[1] + pi[2] * pi[2];
    if D::D == 3 {
        sqr = sqr + (pi[2] * pi[2] + pi[3] * pi[3] + two * pi[4] * pi[4] + pi[5] * pi[5]);
    }
    let factor = half * D::inv_cs2::<R>() * omega / rho;
    (two * (factor * factor) * sqr).sqrt()
}
