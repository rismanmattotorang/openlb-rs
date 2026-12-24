// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2024 Adrian Kummerlaender, Fedor Bukreev
//   Copyright (C) 2023 Fedor Bukreev, Adrian Kummerländer
//! Walls of a transported scalar.

use crate::BoundaryError;
use olb_cell::{Cell, CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_dynamics::advection_diffusion::{fixed_value, upstream_edge};
use olb_geometry::{BoundaryType, SuperGeometry};
use olb_lattice::{
    CellDynamics, DynamicsId, Neighbourhood, Order, PostStreamOperator, SuperLattice,
};
use std::collections::{BTreeMap, HashMap, HashSet};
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

/// A cell of an outflow: it keeps what streams into it.
struct Passive;

impl<R: Float, D: Descriptor> CellDynamics<R, D> for Passive {
    fn collide(&self, _: &mut LocalCell<R, D>, _: &mut Params<R>) -> Option<CellStatistic<R>> {
        None
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        (cell.density(), cell.velocity())
    }
}

/// A population, and whether the cell where it arrives and the next one along its direction
/// are fluid cells in front of the outflow.
type Part = (usize, bool, bool);

/// What outflow cells send along some directions, written where it arrives.
struct Outflow {
    parts: Vec<Part>,
}

impl<R: Float, D: Descriptor> PostStreamOperator<R, D> for Outflow {
    fn level(&self) -> u8 {
        0
    }
    /// Upstream applies it between collision and streaming.
    fn at_start(&self) -> bool {
        false
    }
    fn reads(&self) -> Vec<[i32; 3]> {
        let parts = self.parts.iter();
        parts
            .flat_map(|&(i, ..)| [1, 2].map(|s| D::C[i].map(|c| s * i32::from(c))))
            .collect()
    }
    fn apply(&self, at: &dyn Neighbourhood<R, D>, _: &Params<R>) -> D::Pops<R> {
        let mut pops = at.cell([0; 3]).pops;
        let flag = |on: bool| if on { R::one() } else { R::zero() };
        for &(i, near, far) in &self.parts {
            let step = |s: i32| D::C[i].map(|c| s * i32::from(c));
            // Upstream takes these two from the first and the second cell before streaming;
            // streaming has moved both one cell on.
            let (a, b) = (at.population(step(1), i), at.population(step(2), i));
            let (near, far) = (flag(near), flag(far));
            // upstream's expression: the mean of both, the first alone, or a zero
            let v = near * a + near * far * b;
            pops.as_mut()[i] = v * (near - R::from_ratio(1, 2) * near * far);
        }
        pops
    }
}

/// Let the scalar leave through all cells of a material: what such a cell sends back into the
/// fluid is the mean of what the two fluid cells before it sent the same way, so the scalar
/// has no gradient across the outflow. The cells need a normal; those without one become
/// insulated, as upstream. Upstream offers this in 3-D only; the operator is the same in 2-D.
///
/// Upstream: src/boundary/setZeroGradientBoundary3D.hh and
/// src/boundary/postprocessor/zeroGradientLatticePostProcessor3D.h @ 11b5b76e
pub fn set_outflow<R: Float, D: Descriptor>(
    lattice: &mut SuperLattice<R, D>,
    geometry: &SuperGeometry,
    material: u16,
) -> Result<(), BoundaryError> {
    let grid = geometry.grid();
    let size = grid.size();
    let inside = |r: [i32; 3]| (0..3).all(|d| r[d] >= 0 && (r[d] as usize) < size[d]);
    let step = |r: [i32; 3], i: usize, s: i32| -> [i32; 3] {
        std::array::from_fn(|d| r[d] + s * i32::from(D::C[i][d]))
    };
    let (mut open, mut closed) = (Vec::new(), HashSet::new());
    let mut fluid = HashSet::new();
    for cell in grid.iter().filter(|&r| geometry.get(r) == material) {
        let (_, normal) = geometry.normal(cell);
        if normal == [0; 3] {
            closed.insert(cell);
            continue;
        }
        open.push(cell);
        for i in 0..D::Q {
            let inward: i32 = (0..3).map(|d| -i32::from(D::C[i][d] * normal[d])).sum();
            for r in [step(cell, i, 1), step(cell, i, 2)] {
                if inward > 0 && inside(r) && geometry.get(r) == 1 {
                    fluid.insert(r);
                }
            }
        }
    }
    // every population that leaves an outflow cell, by the cell where it arrives
    let mut arrivals: BTreeMap<[i32; 3], Vec<Part>> = BTreeMap::new();
    for &cell in &open {
        for i in 0..D::Q {
            let to = step(cell, i, 1);
            if inside(to) {
                let part = (i, fluid.contains(&to), fluid.contains(&step(to, i, 1)));
                arrivals.entry(to).or_default().push(part);
            }
        }
    }
    let mut alike: BTreeMap<Vec<Part>, Vec<[i32; 3]>> = BTreeMap::new();
    for (cell, mut parts) in arrivals {
        parts.sort_unstable();
        alike.entry(parts).or_default().push(cell);
    }
    for (parts, cells) in alike {
        lattice.add_operator(Arc::new(Outflow { parts }), &cells)?;
    }
    let passive = lattice.register(Arc::new(Passive))?;
    let open: HashSet<[i32; 3]> = open.into_iter().collect();
    lattice.set_dynamics(|r| {
        if open.contains(&r) {
            Some(passive)
        } else {
            closed.contains(&r).then_some(DynamicsId::BOUNCE_BACK)
        }
    });
    Ok(())
}
