// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2020 Alexander Schulz
//   Copyright (C) 2024 Adrian Kummerlaender
//! Boundary conditions.
//!
//! [`set_boundary`] classifies every cell of a material (flat wall, edge, corner), gives it
//! the matching dynamics and, for the interpolated conditions, a finite-difference operator.
//!
//! Upstream: src/boundary/{interpolatedVelocity,localVelocity,interpolatedPressure,localPressure}{2D,3D}.h @ 11b5b76e
#![forbid(unsafe_code)]

mod bouzidi;
mod finite_difference;
mod scalar;

pub use finite_difference::FiniteDifference;
pub use scalar::{set_fixed_value, set_outflow};

pub use bouzidi::{Bouzidi, Fallback};
use olb_cell::{CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_dynamics::momenta::Wall;
use olb_dynamics::{Collision, combined_rlb};
use olb_geometry::{BoundaryType, SuperGeometry};
use olb_lattice::{CellDynamics, DynamicsId, LatticeError, SuperLattice};
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::Arc;

/// The boundary conditions of the foundation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Full-way bounce-back: a wall at rest half a cell away from the last fluid cell.
    BounceBack,
    /// Prescribed velocity; stress from finite differences (Skordos).
    InterpolatedVelocity,
    /// Prescribed velocity; stress from the local populations (Latt and Chopard).
    LocalVelocity,
    /// Prescribed density; stress from finite differences. Flat walls only.
    InterpolatedPressure,
    /// Prescribed density; stress from the local populations. Flat walls only.
    LocalPressure,
}

/// Why a boundary condition cannot be placed.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum BoundaryError {
    /// The cell is no wall that this condition supports.
    #[error("{boundary:?} does not support the cell at {cell:?} ({kind:?}, normal {normal:?})")]
    Unsupported {
        /// Requested condition.
        boundary: Boundary,
        /// Position in the grid.
        cell: [i32; 3],
        /// Classification of the cell.
        kind: BoundaryType,
        /// Outward normal; zero if the cell could not be classified.
        normal: [i8; 3],
    },
    /// A wall with a fixed value of a transported scalar must be flat or an outer edge.
    #[error("no fixed value for the scalar at {cell:?} ({kind:?}, normal {normal:?})")]
    Scalar {
        /// Position in the grid.
        cell: [i32; 3],
        /// Classification of the cell.
        kind: BoundaryType,
        /// Outward normal; zero if the cell could not be classified.
        normal: [i8; 3],
    },
    /// The lattice refused the operator.
    #[error(transparent)]
    Lattice(#[from] LatticeError),
}

/// Collision `K` with the moments of a wall.
struct WallDynamics<K> {
    wall: Wall,
    /// Rebuild all populations from the moments before colliding.
    regularize: bool,
    _collision: PhantomData<K>,
}

impl<R: Float, D: NavierStokes, K: Collision<R>> CellDynamics<R, D> for WallDynamics<K> {
    fn collide(&self, cell: &mut LocalCell<R, D>, p: &mut Params<R>) -> Option<CellStatistic<R>> {
        Some(if self.regularize {
            combined_rlb::<K, R, D, _, _>(self.wall, cell, p)
        } else {
            K::collide::<D, _, _>(self.wall, cell, p)
        })
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        K::rho_u::<D, _, _>(self.wall, cell)
    }
}

/// Moments, regularisation and finite-difference operator of a wall cell.
fn select(boundary: Boundary, kind: BoundaryType, n: [i8; 3]) -> Option<(Wall, bool, bool)> {
    use Boundary::*;
    let axis = n.iter().position(|&c| c != 0)?;
    let side = n[axis];
    let velocity = matches!(boundary, InterpolatedVelocity | LocalVelocity);
    Some(match (kind, boundary) {
        (BoundaryType::Flat, InterpolatedVelocity) => (Wall::Velocity { axis, side }, false, true),
        (BoundaryType::Flat, LocalVelocity) => {
            (Wall::RegularizedVelocity { axis, side }, true, false)
        }
        (BoundaryType::Flat, InterpolatedPressure) => (Wall::Pressure { axis, side }, false, true),
        (BoundaryType::Flat, LocalPressure) => {
            (Wall::RegularizedPressure { axis, side }, true, false)
        }
        (BoundaryType::ExternalCorner | BoundaryType::ExternalEdge, _) if velocity => {
            (Wall::FixedVelocity, false, true)
        }
        (BoundaryType::InternalCorner | BoundaryType::InternalEdge, _) if velocity => {
            (Wall::Inner { normal: n }, true, false)
        }
        _ => return None,
    })
}

/// Classify all cells of a material without a lattice: the first cell that
/// [`set_boundary`] would refuse is an error.
pub fn check_boundary(
    geometry: &SuperGeometry,
    material: u16,
    boundary: Boundary,
) -> Result<(), BoundaryError> {
    if boundary == Boundary::BounceBack {
        return Ok(());
    }
    let cells = geometry.grid().iter();
    for cell in cells.filter(|&r| geometry.get(r) == material) {
        classify(geometry, cell, boundary)?;
    }
    Ok(())
}

type Selected = ([i8; 3], (Wall, bool, bool));

fn classify(
    geometry: &SuperGeometry,
    cell: [i32; 3],
    boundary: Boundary,
) -> Result<Selected, BoundaryError> {
    let (kind, normal) = geometry.normal(cell);
    match select(boundary, kind, normal) {
        Some(selected) => Ok((normal, selected)),
        None => Err(BoundaryError::Unsupported {
            boundary,
            cell,
            kind,
            normal,
        }),
    }
}

/// Collide the cells of a material with the bulk operator of the lattice.
pub fn set_bulk<R: Float, D: NavierStokes>(
    lattice: &mut SuperLattice<R, D>,
    geometry: &SuperGeometry,
    material: u16,
) {
    lattice.set_dynamics(|r| (geometry.get(r) == material).then_some(DynamicsId::BULK));
}

/// Impose a boundary condition on all cells of a material. `M` is the collision operator of
/// the wall cells; OpenLB uses BGK unless told otherwise.
///
/// Call it once per material and lattice.
pub fn set_boundary<M: Collision<R>, R: Float, D: NavierStokes>(
    lattice: &mut SuperLattice<R, D>,
    geometry: &SuperGeometry,
    material: u16,
    boundary: Boundary,
) -> Result<(), BoundaryError> {
    if boundary == Boundary::BounceBack {
        lattice.set_dynamics(|r| (geometry.get(r) == material).then_some(DynamicsId::BOUNCE_BACK));
        return Ok(());
    }
    let mut dynamics: HashMap<[i32; 3], DynamicsId> = HashMap::new();
    let mut known: HashMap<Wall, DynamicsId> = HashMap::new();
    let mut operators: BTreeMap<[i8; 3], Vec<[i32; 3]>> = BTreeMap::new();
    for cell in geometry
        .grid()
        .iter()
        .filter(|&r| geometry.get(r) == material)
    {
        let (normal, (wall, regularize, differences)) = classify(geometry, cell, boundary)?;
        let id = match known.get(&wall) {
            Some(&id) => id,
            None => {
                let d = WallDynamics::<M> {
                    wall,
                    regularize,
                    _collision: PhantomData,
                };
                let id = lattice.register(Arc::new(d))?;
                known.insert(wall, id);
                id
            }
        };
        dynamics.insert(cell, id);
        if differences {
            operators.entry(normal).or_default().push(cell);
        }
    }
    lattice.set_dynamics(|r| dynamics.get(&r).copied());
    for (normal, cells) in operators {
        lattice.add_operator(Arc::new(FiniteDifference::new(D::D, normal)), &cells)?;
    }
    Ok(())
}
