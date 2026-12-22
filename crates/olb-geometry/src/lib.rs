// SPDX-License-Identifier: GPL-3.0-or-later
//! Geometry: indicators, material numbers, cuboid decomposition and discrete normals.
//!
//! Material numbers follow the OpenLB convention: 0 is outside, 1 is fluid, every other
//! number names a boundary or a solid.
#![forbid(unsafe_code)]

pub mod balance;
mod decomposition;
pub mod indicator;
pub mod material;
pub mod normal;

pub use balance::Assignment;
pub use decomposition::{Cuboid, CuboidDecomposition, DecompositionError};
pub use indicator::{Indicator, Point, Shape, Surface};
pub use material::SuperGeometry;
pub use normal::{BoundaryType, discrete_normal};

/// Integer cell position in the global grid.
pub type LatticeR = [i32; 3];
