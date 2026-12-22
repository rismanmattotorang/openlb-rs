// SPDX-License-Identifier: GPL-3.0-or-later
//! Files: VTK image data for ParaView, checkpoints for restarts, Zarr arrays for data sets
//! and NIfTI masks.
#![forbid(unsafe_code)]

mod checkpoint;
mod nifti;
mod vti;
mod zarr;

pub use checkpoint::{CheckpointError, Context, fingerprint, fingerprint_bytes, load, save};
pub use nifti::{NiftiError, read_nifti, write_nifti};
pub use vti::{Field, VtiWriter};
pub use zarr::{ZarrSeries, zarr_group};
