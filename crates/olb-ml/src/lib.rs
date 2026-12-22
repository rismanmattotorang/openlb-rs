// SPDX-License-Identifier: GPL-3.0-or-later
//! Models that learned from flows, and the guards that keep the solver in charge.
//!
//! * [`FieldModel`] predicts a flow from the parameters of a case. [`Pod`] is one that needs
//!   no other software: the main shapes of the training flows, combined for new parameters.
//! * [`verify`] starts the solver from a prediction and says how far it was off. The solver
//!   takes no prediction as it is: `olb_case` projects it onto admissible states and tries it
//!   first (decision D16).
//! * [`LearnedViscosity`] puts a small network into the collision. Where its answer is not
//!   plausible, the classical model answers.
#![forbid(unsafe_code)]

mod closure;
mod field;
mod mlp;
mod pod;
mod tensors;
mod verify;

pub use closure::{Fallbacks, LearnedViscosity, smagorinsky_ratio};
pub use field::{FieldModel, ModelSpec, Prediction};
pub use mlp::Mlp;
pub use pod::Pod;
pub use tensors::Tensors;
pub use verify::{Verified, solve, verify};

/// Why a model cannot be made or used.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// The data do not fit the model.
    #[error("{0}")]
    Invalid(String),
    /// The model file is damaged or of another kind.
    #[error("not a model file: {0}")]
    Format(String),
    /// The data set cannot be read.
    #[error(transparent)]
    Data(#[from] olb_data::DataError),
    /// The simulation failed.
    #[error(transparent)]
    Case(#[from] olb_case::CaseError),
    /// A file could not be read or written.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn invalid<T>(message: impl Into<String>) -> Result<T, ModelError> {
    Err(ModelError::Invalid(message.into()))
}
