// SPDX-License-Identifier: GPL-3.0-or-later
//! A network inside the collision.

use crate::{Mlp, ModelError, invalid};
use olb_cell::{LocalCell, Params};
use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_dynamics::rheology::shear_rate;
use olb_dynamics::{Bgk, Bulk, Collision, Guo, Momenta};
use olb_platform_simd::{Backend, BulkKernel, Rows, one_by_one};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts how often the classical model had to answer.
#[derive(Clone, Debug, Default)]
pub struct Fallbacks(Arc<AtomicU64>);

impl Fallbacks {
    /// Number of cell updates so far.
    pub fn count(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// BGK with an eddy viscosity from a network.
///
/// The network has one input and one output. The input is `ln(1 + s)`, where `s` is the
/// non-equilibrium stress `|Π|/(ρ τ²)` in lattice units, times 1000. The output is the eddy
/// viscosity as a share of the relaxation time. An answer that is not a number, negative or
/// above `max_ratio` is replaced by that of the Smagorinsky model, on this cell and step.
#[derive(Clone, Debug)]
pub struct LearnedViscosity {
    net: Mlp,
    smagorinsky: f64,
    max_ratio: f64,
    forced: bool,
    fallbacks: Fallbacks,
}

/// Eddy viscosity of the Smagorinsky model over the relaxation time, for `s` as above and
/// without its factor 1000. It equals that of [`olb_dynamics::SmagorinskyBgk`].
pub fn smagorinsky_ratio(s: f64, constant: f64) -> f64 {
    let factor = constant * constant * 9.0 * 2.0 * 2f64.sqrt();
    0.5 * ((1.0 + factor * s).sqrt() - 1.0)
}

const SCALE: f64 = 1000.0;

impl LearnedViscosity {
    /// Use a network. `smagorinsky` is the constant of the classical model.
    pub fn new(
        net: Mlp,
        smagorinsky: f64,
        max_ratio: f64,
        forced: bool,
    ) -> Result<Self, ModelError> {
        if net.shape() != [1, 1] {
            return invalid("the closure needs a network with one input and one output");
        }
        if !(max_ratio > 0.0 && max_ratio.is_finite() && smagorinsky.is_finite()) {
            return invalid("the bounds of the closure must be positive and finite");
        }
        Ok(Self {
            net,
            smagorinsky,
            max_ratio,
            forced,
            fallbacks: Fallbacks::default(),
        })
    }

    /// The input of the network for a stress `s`.
    pub fn feature(s: f64) -> f64 {
        (SCALE * s).ln_1p()
    }

    /// The counter of the classical answers. It stays connected to the lattice.
    pub fn fallbacks(&self) -> Fallbacks {
        self.fallbacks.clone()
    }

    fn ratio(&self, s: f64) -> f64 {
        let ratio = self.net.run(&[Self::feature(s)])[0];
        // a fluid at rest may come out a rounding error below zero
        if (-1e-3..=self.max_ratio).contains(&ratio) {
            return ratio.max(0.0);
        }
        self.fallbacks.0.fetch_add(1, Ordering::Relaxed);
        smagorinsky_ratio(s, self.smagorinsky).min(self.max_ratio)
    }
}

impl<R: Float, D: NavierStokes> BulkKernel<R, D> for LearnedViscosity {
    fn local_omega(&self) -> bool {
        true
    }
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        let tau = 1.0 / params.omega.to_f64();
        one_by_one::<R, D>(rows, |cell, omega| {
            // with the frequency 1 this is |Π|/ρ, but for a factor
            let stress = shear_rate::<R, D, _>(cell, R::one(), self.forced).to_f64();
            let stress = stress * 2f64.sqrt() / D::inv_cs2::<f64>();
            let ratio = self.ratio(stress / (tau * tau));
            *omega = R::from_f64(1.0 / (tau * (1.0 + ratio)));
            let mut p = Params {
                omega: *omega,
                ..*params
            };
            if self.forced {
                Guo::<Bgk>::collide::<D, _, _>(Bulk, cell, &mut p)
            } else {
                Bgk::collide::<D, _, _>(Bulk, cell, &mut p)
            }
        });
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        if self.forced {
            Guo::<Bgk>::rho_u::<D, _, _>(Bulk, cell)
        } else {
            Bulk.rho_u(cell)
        }
    }
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6] {
        if self.forced {
            Guo::<Bgk>::stress::<D, _, _>(Bulk, cell)
        } else {
            Bgk::stress::<D, _, _>(Bulk, cell)
        }
    }
}
