// SPDX-License-Identifier: GPL-3.0-or-later
//! The lattice engine: blocks, halo exchange, the time step and statistics.
//!
//! One time step is: collide, exchange, stream, then the post-stream operators level by
//! level with an exchange before each level (SPECS.md, section 4.4).
#![forbid(unsafe_code)]

mod block;
mod layout;
mod refined;
mod statistics;
mod super_lattice;

pub use layout::{BlockSpec, LatticeSpec};
pub use olb_kernels::{CompiledLattice, Kernels};
pub use olb_platform_simd::{
    Backend, BulkKernel, BulkKernels, GeneralisedNewtonian, Homogenised, Level, Model,
    OrderParameter, ShanChenBgk, SimdFloat,
};
pub use refined::{RefineError, Refined, finer_omega};
pub use statistics::Statistics;
pub use super_lattice::{
    Around, Coupled, DynamicsId, LatticeError, ScalarField, Site, SuperLattice, View, couple,
};

use olb_cell::{CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::Descriptor;

/// How operations whose result depends on evaluation order are evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    /// As OpenLB SISD on one block: statistics are summed in cell order and an operator sees
    /// what earlier operators of the same level wrote. Bitwise comparable with the oracle.
    /// Upstream derives the order inside a level from compiler-generated type names, so it is
    /// a property of the oracle build, not of the method.
    #[default]
    Upstream,
    /// Independent of the decomposition: statistics use a fixed pairwise tree over the
    /// global grid and operators of one level read the state before the level. OpenLB's GPU
    /// back ends evaluate operators in the same way.
    Deterministic,
}

/// Collision and moments of a non-bulk cell.
pub trait CellDynamics<R: Float, D: Descriptor>: Send + Sync {
    /// Collide the cell in place. `None` keeps the cell out of the statistics.
    fn collide(&self, cell: &mut LocalCell<R, D>, p: &mut Params<R>) -> Option<CellStatistic<R>>;
    /// Density and velocity.
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]);
}

/// The surroundings of a cell as a post-stream operator sees them.
pub trait Neighbourhood<R: Float, D: Descriptor> {
    /// The cell at an offset from the operator's cell.
    fn cell(&self, offset: [i32; 3]) -> LocalCell<R, D>;
    /// One population at an offset.
    fn population(&self, offset: [i32; 3], i: usize) -> R;
    /// Position of the operator's cell in the global grid.
    fn position(&self) -> [i32; 3];
    /// Density and velocity at an offset, as defined by the dynamics of that cell.
    fn rho_u(&self, offset: [i32; 3]) -> (R, [R; 3]);
}

/// An operator that runs after streaming and may read neighbours.
pub trait PostStreamOperator<R: Float, D: Descriptor>: Send + Sync {
    /// Levels run in ascending order; a level sees the results of the levels before it.
    fn level(&self) -> u8;
    /// Position inside a level under [`Order::Upstream`], where later operators see the
    /// results of earlier ones.
    fn rank(&self) -> u8 {
        0
    }
    /// Whether [`SuperLattice::initialize`] applies the operator to the initial state. `false`
    /// for an operator that stands for something upstream does between collision and
    /// streaming: before the first step there was no collision.
    fn at_start(&self) -> bool {
        true
    }
    /// Offsets the operator reads, besides the cell itself. They drive the halo exchange.
    fn reads(&self) -> Vec<[i32; 3]>;
    /// New populations of the cell.
    fn apply(&self, at: &dyn Neighbourhood<R, D>, p: &Params<R>) -> D::Pops<R>;
}
