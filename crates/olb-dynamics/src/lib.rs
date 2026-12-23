// SPDX-License-Identifier: GPL-3.0-or-later
//! Collision operators, moments, equilibria and forcing.
//!
//! A model is a [`Collision`] applied with a choice of [`Momenta`], as in OpenLB's
//! `dynamics::Tuple`. The operation order of every formula is the upstream order: the
//! golden tests compare bitwise (tolerance class T1).
//!
//! All kernels are straight-line code. They branch on table entries and on the constant
//! orientation of a boundary, never on cell data.
#![forbid(unsafe_code)]

pub mod admissible;
pub mod advection_diffusion;
pub mod collision;
pub mod equilibrium;
pub mod fast;
pub mod momenta;
pub mod porous;
pub mod rheology;
pub mod two_phase;

pub use admissible::{Admitted, admit};
pub use advection_diffusion::Transport;
pub use collision::{
    Bgk, Collision, ConstRhoBgk, ForcedTrt, Guo, Rlb, SmagorinskyBgk, Trt, bounce_back,
    combined_rlb,
};
pub use momenta::{Bulk, Momenta};
pub use rheology::{Rheology, Viscosity};
