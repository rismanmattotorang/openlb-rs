// SPDX-License-Identifier: GPL-3.0-or-later
//! Blood flow: fluid data, pulsating flow and indices of the wall shear stress.
//!
//! These are research tools. Nothing here has been validated for a clinical decision.
#![forbid(unsafe_code)]

pub mod blood;
mod indices;
mod womersley;

pub use indices::WallShearHistory;
pub use womersley::Womersley;
