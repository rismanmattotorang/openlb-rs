// SPDX-License-Identifier: GPL-3.0-or-later
//! Creams, gels and skin: from a rheometer curve to a fluid, and permeation through
//! membranes.
#![forbid(unsafe_code)]

mod membrane;
mod rheometer;

pub use membrane::{Membrane, MembraneError, Permeation};
pub use rheometer::{Fit, FitError, Sample, fit_herschel_bulkley, parse_curve};
