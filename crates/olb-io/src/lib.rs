// SPDX-License-Identifier: GPL-3.0-or-later
//! Files: VTK image data for ParaView and checkpoints for restarts.
#![forbid(unsafe_code)]

mod checkpoint;
mod vti;

pub use checkpoint::{CheckpointError, Context, fingerprint, load, save};
pub use vti::{Field, VtiWriter};
