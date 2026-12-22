// SPDX-License-Identifier: GPL-3.0-or-later
//! Derivatives of simulations.
//!
//! * [`Dual`] is a scalar that carries derivatives along. A lattice of duals gives the exact
//!   derivatives with respect to a few parameters, for every model and boundary.
//! * [`Adjoint`] runs a simulation backwards. One such run gives the derivative of one number
//!   with respect to any number of parameters, for example a force on every cell.
#![forbid(unsafe_code)]

mod adjoint;
mod dual;
mod schedule;

pub use adjoint::{Adjoint, AdjointError, Controls, Cost, Gradient, Kind, Outcome};
pub use dual::{Dual, plain};
