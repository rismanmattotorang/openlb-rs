// SPDX-License-Identifier: GPL-3.0-or-later
//! The shear stress that the fluid puts on a wall.

use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_geometry::SuperGeometry;
use olb_lattice::SuperLattice;

type Position = [i32; 3];

/// All offsets within two cells.
fn window(dim: usize) -> Vec<Position> {
    let depth = if dim == 3 { 2 } else { 0 };
    let mut window = Vec::new();
    for z in -depth..=depth {
        for y in -2..=2 {
            for x in -2..=2 {
                if [x, y, z] != [0; 3] {
                    window.push([x, y, z]);
                }
            }
        }
    }
    window
}

/// The direction in which the wall gets less around a cell. A gap of one cell has none.
fn smooth_normal(
    g: &SuperGeometry,
    window: &[Position],
    wall: u16,
    r: Position,
) -> Option<[f64; 3]> {
    let to = |c: &Position| -> Position { std::array::from_fn(|d| r[d] + c[d]) };
    let mut n = [0.0; 3];
    for c in window.iter().filter(|c| g.get(to(c)) == wall) {
        let near = 1.0 / f64::from(c.iter().map(|v| v * v).sum::<i32>());
        (0..3).for_each(|d| n[d] -= near * f64::from(c[d]));
    }
    let length = n.iter().map(|v| v * v).sum::<f64>().sqrt();
    (length > 1e-9).then(|| n.map(|v| v / length))
}

/// Shear stress on every fluid cell that touches a wall, extrapolated to the wall.
///
/// Upstream takes the stress of the neighbouring fluid cell as that of the wall
/// (src/functors/lattice/latticePhysWallShearStress3D.hh @ 11b5b76e), an error of first
/// order. Here the slope towards the next cell removes it where that cell is fluid.
///
/// On the steps of a voxelised curved wall single points can be off by a third at any
/// resolution, while the mean over the wall is within a few percent.
#[derive(Clone, Debug)]
pub struct WallShear {
    cells: Vec<(Position, [f64; 3])>,
    distance: f64,
}

impl WallShear {
    /// All cells of `fluid` with a neighbour of material `wall`. `distance` is that between
    /// such a cell and the wall in cells: 0.5 for bounce-back, 1 for walls on their cells.
    ///
    /// The normal is the direction in which the wall gets less within two cells, so it is
    /// smooth along a voxelised vessel.
    pub fn new(geometry: &SuperGeometry, wall: u16, fluid: u16, distance: f64) -> Self {
        let grid = geometry.grid();
        let window = window(grid.dim());
        let own = grid.iter().filter(|&r| geometry.get(r) == fluid);
        let cells = own.filter_map(|r| {
            let to = |c: &Position| -> Position { std::array::from_fn(|d| r[d] + c[d]) };
            let touches = |c: &&Position| {
                c.iter().map(|v| v.abs()).sum::<i32>() == 1 && geometry.get(to(c)) == wall
            };
            window.iter().find(touches)?;
            Some((r, smooth_normal(geometry, &window, wall, r)?))
        });
        Self {
            cells: cells.collect(),
            distance,
        }
    }

    /// The cells that upstream's functor reads: for every cell of `wall` with a discrete
    /// normal, the cell one step along it into the fluid, without a step to the wall. A fluid
    /// cell counts once for every wall cell that points to it. Upstream takes the normal from
    /// the surface description; here it is the smooth one of [`new`](Self::new).
    ///
    /// Upstream: src/functors/lattice/latticePhysWallShearStress3D.hh @ 11b5b76e
    pub fn beside(geometry: &SuperGeometry, wall: u16, fluid: u16) -> Self {
        let grid = geometry.grid();
        let window = window(grid.dim());
        let walls = grid.iter().filter(|&r| geometry.get(r) == wall);
        let cells = walls.filter_map(|r| {
            let outward = geometry.normal(r).1;
            let to: Position = std::array::from_fn(|d| r[d] - i32::from(outward[d]));
            let found = outward != [0; 3] && geometry.get(to) == fluid;
            found.then(|| smooth_normal(geometry, &window, wall, to).map(|n| (to, n)))?
        });
        Self {
            cells: cells.collect(),
            distance: 0.0,
        }
    }

    /// The cells with the normals of the wall, which point into the fluid.
    pub fn cells(&self) -> &[(Position, [f64; 3])] {
        &self.cells
    }

    /// Shear stress of the fluid on the wall over the density, in lattice units, for every
    /// cell of [`cells`](Self::cells). Evaluate it after a completed step. `omega` is the
    /// relaxation frequency of the fluid. A rheology keeps its own on every cell, which
    /// replaces it. The Smagorinsky model keeps none: there the eddy viscosity is missing
    /// from the result.
    ///
    /// # Panics
    /// If another process holds one of the cells.
    pub fn stress<R: Float, D: NavierStokes>(
        &self,
        lattice: &SuperLattice<R, D>,
        fluid: impl Fn(Position) -> bool,
        omega: f64,
    ) -> Vec<[f64; 3]> {
        let traction = |r: Position, n: &[f64; 3]| {
            let w = lattice.omega(r).map_or(omega, Float::to_f64);
            let s = lattice.stress(r).map(Float::to_f64);
            let s = if D::D == 3 {
                [[s[0], s[1], s[2]], [s[1], s[3], s[4]], [s[2], s[4], s[5]]]
            } else {
                [[s[0], s[1], 0.0], [s[1], s[2], 0.0], [0.0; 3]]
            };
            // viscous stress from the part of the populations that is out of equilibrium
            let scale = -(1.0 - 0.5 * w) / lattice.rho_u(r).0.to_f64();
            let t = s.map(|row| scale * (0..3).map(|d| row[d] * n[d]).sum::<f64>());
            let along = (0..3).map(|d| t[d] * n[d]).sum::<f64>();
            std::array::from_fn::<f64, 3, _>(|d| t[d] - along * n[d])
        };
        let of = |(r, n): &(Position, [f64; 3])| {
            let own = traction(*r, n);
            // one cell away from the wall, between the cells around that point
            let base: Position = std::array::from_fn(|d| r[d] + n[d].floor() as i32);
            let part: [f64; 3] = std::array::from_fn(|d| n[d] - n[d].floor());
            let mut inner = [0.0; 3];
            for k in 0..8 {
                let step = [k & 1, k >> 1 & 1, k >> 2];
                let weight = |d: usize| if step[d] == 1 { part[d] } else { 1.0 - part[d] };
                let weight = weight(0) * weight(1) * weight(2);
                if weight < 1e-12 {
                    continue;
                }
                let at = std::array::from_fn(|d| base[d] + step[d]);
                if !fluid(at) {
                    return own;
                }
                let t = traction(at, n);
                (0..3).for_each(|d| inner[d] += weight * t[d]);
            }
            std::array::from_fn(|d| own[d] + self.distance * (own[d] - inner[d]))
        };
        self.cells.iter().map(of).collect()
    }
}
