// SPDX-License-Identifier: GPL-3.0-or-later
//! What a collision operator sees: one cell, its parameters, and the statistic it returns.
#![forbid(unsafe_code)]

use olb_core::Real;
use olb_descriptor::Descriptor;

/// Access to one lattice cell.
///
/// Populations are stored as `f_i − t_i` (SPECS.md, decision D4): a fluid at rest with unit
/// density is all zeros and the density is `1 + Σ pop(i)`.
pub trait Cell<R: Real, D: Descriptor> {
    /// Stored population `i`.
    fn pop(&self, i: usize) -> R;
    /// Overwrite stored population `i`.
    fn set_pop(&mut self, i: usize, v: R);
    /// Prescribed density of a pressure boundary.
    fn density(&self) -> R;
    /// Prescribed velocity of a velocity boundary.
    fn velocity(&self) -> [R; 3];
    /// Body force per unit mass.
    fn force(&self) -> [R; 3];
}

/// A cell gathered into local variables.
#[derive(Clone, Copy, Debug)]
pub struct LocalCell<R: Real, D: Descriptor> {
    /// Populations as `f_i − t_i`.
    pub pops: D::Pops<R>,
    /// Prescribed density.
    pub density: R,
    /// Prescribed velocity.
    pub velocity: [R; 3],
    /// Body force per unit mass.
    pub force: [R; 3],
}

impl<R: Real, D: Descriptor> LocalCell<R, D> {
    /// A cell without prescribed fields: unit density, zero velocity, zero force.
    #[inline(always)]
    pub fn new(pops: D::Pops<R>) -> Self {
        Self {
            pops,
            density: R::one(),
            velocity: [R::zero(); 3],
            force: [R::zero(); 3],
        }
    }
}

impl<R: Real, D: Descriptor> Cell<R, D> for LocalCell<R, D> {
    #[inline(always)]
    fn pop(&self, i: usize) -> R {
        self.pops.as_ref()[i]
    }
    #[inline(always)]
    fn set_pop(&mut self, i: usize, v: R) {
        self.pops.as_mut()[i] = v;
    }
    #[inline(always)]
    fn density(&self) -> R {
        self.density
    }
    #[inline(always)]
    fn velocity(&self) -> [R; 3] {
        self.velocity
    }
    #[inline(always)]
    fn force(&self) -> [R; 3] {
        self.force
    }
}

/// Collision parameters shared by all cells of a lattice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params<R> {
    /// Relaxation frequency `1/τ`.
    pub omega: R,
    /// Smagorinsky constant.
    pub smagorinsky: R,
    /// TRT magic parameter Λ.
    pub magic: R,
    /// Average density of the previous step, read by the constant-density BGK operator.
    pub average_rho: R,
}

impl<R: Real> Params<R> {
    /// Parameters for relaxation frequency `omega`; Smagorinsky 0.15 and Λ = 3/16.
    pub fn new(omega: R) -> Self {
        Self {
            omega,
            smagorinsky: R::from_ratio(15, 100),
            magic: R::from_ratio(3, 16),
            average_rho: R::one(),
        }
    }
}

/// What a cell contributes to the lattice statistics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellStatistic<R> {
    /// Density.
    pub rho: R,
    /// Squared velocity.
    pub u_sqr: R,
}
