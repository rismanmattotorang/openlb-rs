// SPDX-License-Identifier: GPL-3.0-or-later
//! Foundations of openlb-rs: scalars, exact arithmetic, tracing and units.
//!
//! Every numerical kernel is generic over [`Real`]. The same source therefore runs on
//! `f64` and `f32` (simulation), on [`Rational`] (exact conservation tests) and on
//! [`trace::Expr`] (proof that a kernel is straight-line code).
#![forbid(unsafe_code)]

pub mod rational;
pub mod real;
pub mod reduce;
pub mod trace;
pub mod units;

pub use rational::Rational;
pub use real::{Float, Real, Sqrt};
pub use units::{UnitConverter, UnitError};
