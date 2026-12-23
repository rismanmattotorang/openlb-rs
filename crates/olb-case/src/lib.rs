// SPDX-License-Identifier: GPL-3.0-or-later
//! A simulation as data: read a TOML file, check it, run it, compare it with a reference.
//!
//! ```no_run
//! let case = olb_case::Case::from_file("cases/cavity2d.toml".as_ref())?;
//! println!("{}", case.check()?);
//! let report = case.run(&Default::default(), &mut |_| {})?;
//! println!("{:?}", report.error);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]

mod cloud;
mod fluid;
mod liquid;
mod model;
mod observe;
mod phases;
mod preflight;
mod refine;
mod runner;
mod solid;

pub use cloud::ParticleReport;
pub use model::{Case, Rheology, Uncertain, Uncertainty};
pub use observe::{Frame, Observer, Quantity, Slice};
pub use olb_functors::{ErrorNorms, Oscillation};
pub use phases::FluidsReport;
pub use preflight::{Part, Preflight, Preview};
pub use runner::{Flow, Force, Options, Progress, Report, StartReport};
pub use solid::BodyReport;

/// Why a case cannot run or did not finish.
#[derive(Debug, thiserror::Error)]
pub enum CaseError {
    /// The file is not a case.
    #[error("cannot read the case: {0}")]
    Syntax(#[from] toml::de::Error),
    /// A value or a combination of values makes no sense.
    #[error("{0}")]
    Invalid(String),
    /// Unit conversion failed.
    #[error(transparent)]
    Units(#[from] olb_core::units::UnitError),
    /// The grid cannot be built or split.
    #[error(transparent)]
    Decomposition(#[from] olb_geometry::DecompositionError),
    /// The lattice cannot be built.
    #[error(transparent)]
    Lattice(#[from] olb_lattice::LatticeError),
    /// A finer grid cannot be coupled.
    #[error(transparent)]
    Refine(#[from] olb_lattice::RefineError),
    /// A boundary condition cannot be placed.
    #[error(transparent)]
    Boundary(#[from] olb_boundary::BoundaryError),
    /// The processes of a run do not have the same case.
    #[error("process {0} has another case than process 0: all need the same files and options")]
    Processes(usize),
    /// A file that the case names cannot be read.
    #[error("{0}: {1}")]
    File(String, std::io::Error),
    /// A file could not be written or read.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A checkpoint could not be used.
    #[error(transparent)]
    Checkpoint(#[from] olb_io::CheckpointError),
    /// The simulation became unstable.
    #[error(
        "the simulation diverged before step {step}: raise the resolution or the relaxation time, or lower the lattice velocity"
    )]
    Diverged {
        /// Step at which the divergence was noticed.
        step: u64,
    },
}

pub(crate) fn invalid<T>(message: impl Into<String>) -> Result<T, CaseError> {
    Err(CaseError::Invalid(message.into()))
}
