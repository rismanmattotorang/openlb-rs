// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2012-2017 Lukas Baron, Tim Dornieden, Mathias J. Krause, Albert Mink,
//   Fabian Klemens, Benjamin Förster, Adrian Kummerlaender
//! The force of the fluid on a body.

use olb_core::Float;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_geometry::SuperGeometry;
use olb_lattice::SuperLattice;

type Position = [i32; 3];
/// Direction towards the fluid, and the fluid cell there.
type Link = (usize, Position);

/// Momentum exchange on every link between a body and the fluid.
///
/// A population that runs into the body gives up its momentum, and the one that comes back
/// takes momentum along. Both are stored without their weight; over the closed surface of a
/// body the weights cancel. For a body that touches a wall the result is therefore relative
/// to the reference pressure.
///
/// Upstream: src/functors/lattice/latticePhysBoundaryForce{2,3}D.hh @ 11b5b76e
#[derive(Clone, Debug)]
pub struct MomentumExchange {
    /// Cells of the body with their links.
    cells: Vec<(Position, Vec<Link>)>,
}

impl MomentumExchange {
    /// All links between the cells of `material` and those of `fluid`.
    pub fn new<D: Descriptor>(geometry: &SuperGeometry, material: u16, fluid: u16) -> Self {
        let grid = geometry.grid();
        let body = grid.iter().filter(|&r| geometry.get(r) == material);
        let cells = body.filter_map(|r| {
            let links = (1..D::Q).filter_map(|i| {
                let to = std::array::from_fn(|d| r[d] + i32::from(D::C[i][d]));
                (geometry.get(to) == fluid).then_some((i, to))
            });
            let links: Vec<_> = links.collect();
            (!links.is_empty()).then_some((r, links))
        });
        Self {
            cells: cells.collect(),
        }
    }

    /// Number of links.
    pub fn links(&self) -> usize {
        self.cells.iter().map(|(_, l)| l.len()).sum()
    }

    /// Force on the body in lattice units, per unit of depth in two dimensions. Evaluate it
    /// after a completed step.
    ///
    /// If several processes share the lattice, all of them must call it. Every one gets the
    /// whole force, with the bits that a single process would find.
    pub fn force<R: Float, D: NavierStokes>(&self, lattice: &SuperLattice<R, D>) -> [f64; 3] {
        if lattice.communicator().size() == 1 {
            return self.sum::<D>(|r, i| lattice.population(r, i).map_or(0.0, Float::to_f64));
        }
        // `sum` asks for the populations in the same order
        let (mut cells, mut directions) = (Vec::new(), Vec::new());
        for (solid, links) in &self.cells {
            for &(i, fluid) in links {
                cells.extend([fluid, *solid]);
                directions.extend([i, usize::from(D::OPPOSITE[i])]);
            }
        }
        let one = |k: usize, out: &mut Vec<R>| {
            out.extend(lattice.population(cells[k], directions[k]));
        };
        let mut values = lattice.share(&cells, 1, one).into_iter();
        self.sum::<D>(|_, _| values.next().map_or(0.0, Float::to_f64))
    }

    /// The force for populations that come from `f`, asked for in the order of the links: the
    /// one that arrives in the fluid, then the one that arrives in the body.
    fn sum<D: Descriptor>(&self, mut f: impl FnMut(Position, usize) -> f64) -> [f64; 3] {
        let mut total = [0.0; 3];
        for (solid, links) in &self.cells {
            let mut own = [0.0; 3];
            for &(i, fluid) in links {
                let into_fluid = f(fluid, i);
                let both = into_fluid + f(*solid, usize::from(D::OPPOSITE[i]));
                for (own, &c) in own.iter_mut().zip(&D::C[i]) {
                    *own -= f64::from(c) * both;
                }
            }
            for (total, own) in total.iter_mut().zip(own) {
                *total += own;
            }
        }
        total
    }
}

/// Force coefficients `2F / (ρ U² A)`: drag along x, lift along y. All arguments are in
/// lattice units with unit density; `area` is the frontal area, or the diameter in two
/// dimensions.
pub fn coefficients(force: [f64; 3], velocity: f64, area: f64) -> [f64; 3] {
    force.map(|f| 2.0 * f / (velocity * velocity * area))
}
