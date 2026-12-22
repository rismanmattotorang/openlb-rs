// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2024 Adrian Kummerlaender, Fedor Bukreev
//! Walls of a transported scalar.

use crate::BoundaryError;
use olb_cell::{Cell, CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_dynamics::advection_diffusion::{fixed_value, upstream_edge};
use olb_geometry::{BoundaryType, SuperGeometry};
use olb_lattice::{CellDynamics, DynamicsId, Order, SuperLattice};
use std::collections::HashMap;
use std::sync::Arc;

struct FixedValue {
    normal: [i8; 3],
}

impl<R: Float, D: Descriptor> CellDynamics<R, D> for FixedValue {
    fn collide(&self, cell: &mut LocalCell<R, D>, p: &mut Params<R>) -> Option<CellStatistic<R>> {
        Some(fixed_value::<R, D, _>(self.normal, cell, p))
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        (cell.density(), cell.velocity())
    }
}

/// Keep the scalar on all cells of a material at the density that is prescribed there, for
/// example a wall temperature. Offered on D2Q5 and D3Q7. Insulated walls are bounce-back.
/// A lattice in [`Order::Upstream`] repeats upstream's mistake at some edges (finding F26).
///
/// Upstream: src/boundary/advectionDiffusionDirichlet{2D,3D}.h @ 11b5b76e
pub fn set_fixed_value<R: Float, D: Descriptor>(
    lattice: &mut SuperLattice<R, D>,
    geometry: &SuperGeometry,
    material: u16,
) -> Result<(), BoundaryError> {
    let mut known: HashMap<[i8; 3], DynamicsId> = HashMap::new();
    let mut dynamics: HashMap<[i32; 3], DynamicsId> = HashMap::new();
    let cells = geometry.grid().iter();
    for cell in cells.filter(|&r| geometry.get(r) == material) {
        let (kind, normal) = geometry.normal(cell);
        let supported = matches!(
            kind,
            BoundaryType::Flat | BoundaryType::ExternalCorner | BoundaryType::ExternalEdge
        );
        if !supported || normal == [0; 3] || D::Q != 2 * D::D + 1 {
            return Err(BoundaryError::Scalar { cell, kind, normal });
        }
        let normal = if lattice.order == Order::Upstream {
            upstream_edge(normal)
        } else {
            normal
        };
        let id = match known.get(&normal) {
            Some(&id) => id,
            None => {
                let id = lattice.register(Arc::new(FixedValue { normal }))?;
                known.insert(normal, id);
                id
            }
        };
        dynamics.insert(cell, id);
    }
    lattice.set_dynamics(|r| dynamics.get(&r).copied());
    Ok(())
}
