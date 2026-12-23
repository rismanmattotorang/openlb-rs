// SPDX-License-Identifier: GPL-3.0-or-later
//! Everything about pictures of a flow that needs neither a GPU nor a window: the messages
//! of the server, fields and quantities derived from them, slices, isosurfaces,
//! streamlines, colours, the camera, and a ray caster on the CPU that is the reference for
//! the one on the GPU.
//!
//! The methods are listed with their literature in `docs/gui/SPECS-GUI.md`, section 6.
#![forbid(unsafe_code)]

pub mod analyse;
pub mod camera;
pub mod cast;
pub mod color;
pub mod derive;
pub mod form;
pub mod grid;
pub mod iso;
pub mod net;
pub mod protocol;
pub mod report;
pub mod slice;
pub mod stream;
pub mod vti;

pub use camera::Camera;
pub use color::{Map, Transfer};
pub use derive::Quantity;
pub use grid::{Grid, Points, Scalar};
pub use iso::Mesh;
pub use slice::{Image, Slice};
