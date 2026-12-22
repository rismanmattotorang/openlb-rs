// SPDX-License-Identifier: GPL-3.0-or-later
//! Data sets of flows that anybody can make again, bit by bit.
//!
//! A [`Recipe`] names a case, the values to vary and a seed. [`Recipe::generate`] runs one
//! simulation per sample and writes its fields as Zarr arrays, next to a [`Manifest`] with
//! the case, the values and a checksum of every file. [`Manifest::reproduce`] runs a sample
//! again and compares.
//!
//! ```toml
//! name = "cavity"
//! case = "cavity2d.toml"      # relative to the recipe
//! samples = 16
//! seed = 1
//! test = 0.25                 # share of the samples that training must not see
//! [vary]
//! "physics.viscosity" = { from = 0.005, to = 0.02, scale = "log" }
//! ```
#![forbid(unsafe_code)]

mod array;
mod recipe;

pub use array::Array;
pub use recipe::{
    Manifest, Range, Recipe, Sample, Scale, Split, checksums, parameter, with_parameters,
};

/// Why a data set cannot be made or used.
#[derive(Debug, thiserror::Error)]
pub enum DataError {
    /// The recipe makes no sense.
    #[error("{0}")]
    Invalid(String),
    /// A recipe or a case is not valid TOML.
    #[error(transparent)]
    Toml(#[from] toml::de::Error),
    /// The case could not be written back.
    #[error(transparent)]
    Write(#[from] toml::ser::Error),
    /// Metadata cannot be read.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A simulation failed.
    #[error("sample {0}: {1}")]
    Case(usize, olb_case::CaseError),
    /// A file differs from the one that the manifest describes.
    #[error("{0} is not the file that the manifest describes")]
    Changed(String),
    /// A file could not be read or written.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn invalid<T>(message: impl Into<String>) -> Result<T, DataError> {
    Err(DataError::Invalid(message.into()))
}
