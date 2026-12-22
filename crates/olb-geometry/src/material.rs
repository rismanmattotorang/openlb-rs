// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2011, 2014 Mathias J. Krause, Simon Zimny
//! Material numbers and the operations that build them.
//!
//! Upstream: src/geometry/{blockGeometry,superGeometry,blockGeometryStatistics}.hh @ 11b5b76e

use crate::{CuboidDecomposition, Indicator, LatticeR, discrete_normal, normal::BoundaryType};

/// Material numbers of the global grid.
///
/// Phase 1 keeps one array per process. The distributed version arrives with `olb-comm`.
#[derive(Clone, Debug)]
pub struct SuperGeometry {
    grid: CuboidDecomposition,
    material: Vec<u16>,
}

/// Axis neighbours in the order of D2Q5 and D3Q7: `-x, -y, (-z), +x, +y, (+z)`.
fn axis_neighbours(dim: usize) -> Vec<LatticeR> {
    [-1, 1]
        .iter()
        .flat_map(|&s| (0..dim).map(move |d| std::array::from_fn(|k| if k == d { s } else { 0 })))
        .collect()
}

fn add(a: LatticeR, b: LatticeR) -> LatticeR {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

impl SuperGeometry {
    /// All cells outside (material 0).
    pub fn new(grid: CuboidDecomposition) -> Self {
        let material = vec![0; grid.cells()];
        Self { grid, material }
    }

    /// From a function of the cell position.
    pub fn from_fn(grid: CuboidDecomposition, f: impl FnMut(LatticeR) -> u16) -> Self {
        let material = grid.iter().map(f).collect();
        Self { grid, material }
    }

    /// The grid.
    pub fn grid(&self) -> &CuboidDecomposition {
        &self.grid
    }

    /// Material number; 0 outside the grid.
    pub fn get(&self, r: LatticeR) -> u16 {
        self.grid
            .wrap(r)
            .map_or(0, |r| self.material[self.grid.index(r)])
    }

    /// All material numbers in index order.
    pub fn materials(&self) -> &[u16] {
        &self.material
    }

    /// Number of cells with a material number.
    pub fn count(&self, m: u16) -> usize {
        self.material.iter().filter(|&&v| v == m).count()
    }

    fn set(&mut self, r: LatticeR, m: u16) {
        let i = self.grid.index(r);
        self.material[i] = m;
    }

    /// Visit cells in index order; `f` may return a new material number. Later cells see
    /// earlier changes, as upstream.
    fn update(&mut self, mut f: impl FnMut(&Self, LatticeR, u16) -> Option<u16>) -> usize {
        let mut changed = 0;
        for r in self.grid.iter() {
            if let Some(m) = f(self, r, self.get(r)) {
                self.set(r, m);
                changed += 1;
            }
        }
        changed
    }

    /// All neighbours with offsets in `{-1, 0, 1}`, without the cell itself.
    fn neighbours(&self) -> Vec<LatticeR> {
        let z = if self.grid.dim() == 3 { -1..=1 } else { 0..=0 };
        (-1..=1)
            .flat_map(|x| (-1..=1).map(move |y| (x, y)))
            .flat_map(|(x, y)| z.clone().map(move |z| [x, y, z]))
            .filter(|&c| c != [0; 3])
            .collect()
    }

    /// Rename every cell of material `from`.
    pub fn rename(&mut self, from: u16, to: u16) {
        self.update(|_, _, m| (m == from).then_some(to));
    }

    /// Rename the cells of material `from` inside a region.
    pub fn rename_in(&mut self, from: u16, to: u16, region: &dyn Indicator) {
        self.update(|g, r, m| (m == from && region.contains(g.grid.position(r))).then_some(to));
    }

    /// Rename the cells of material `from` that are surrounded by `from` within `width` cells.
    pub fn rename_interior(&mut self, from: u16, to: u16, width: i32) {
        let before = self.clone();
        let w = if self.grid.dim() == 3 { width } else { 0 };
        self.update(|_, r, m| {
            let interior = || {
                (-width..=width).all(|x| {
                    (-width..=width)
                        .all(|y| (-w..=w).all(|z| before.get(add(r, [x, y, z])) == from))
                })
            };
            (m == from && interior()).then_some(to)
        });
    }

    /// Rename the cells of material `from` in a region that form a flat opening towards
    /// `fluid`. Cells at the rim of the opening keep their material.
    pub fn rename_opening(&mut self, from: u16, to: u16, fluid: u16, region: &dyn Indicator) {
        self.rename_in(from, to, region);
        let n = self.average_normal(to);
        self.update(|g, r, m| {
            let at = |k: i32| g.get(add(r, n.map(|c| c * k)));
            let opening = || at(1) == fluid && at(2) == fluid && at(-1) == 0;
            (m == to && region.contains(g.grid.position(r)) && !opening()).then_some(from)
        });
    }

    /// Axis direction that best matches the direction from `material` into the fluid.
    fn average_normal(&self, material: u16) -> LatticeR {
        let mut sum = [0i64; 3];
        for r in self.grid.iter().filter(|&r| self.get(r) == material) {
            for d in 0..self.grid.dim() {
                let step = |s: i32| {
                    let mut q = r;
                    q[d] += s;
                    // upstream looks at cells of the grid only
                    (q[d] >= 0 && q[d] < self.grid.size()[d] as i32 && self.get(q) == 1) as i64
                };
                sum[d] += if step(1) == 1 { 1 } else { -step(-1) };
            }
        }
        // candidates in upstream order: the last of several equal ones wins
        let dim = self.grid.dim();
        let candidates = (0..dim)
            .map(|d| (d, -1))
            .chain((0..dim).rev().map(|d| (d, 1)));
        let (mut best, mut normal) = (0, [0; 3]);
        for (d, s) in candidates {
            if sum[d] * i64::from(s) >= best {
                best = sum[d] * i64::from(s);
                normal = std::array::from_fn(|k| if k == d { s } else { 0 });
            }
        }
        normal
    }

    /// Set boundary cells without fluid neighbour to 0. Returns the number of changed cells.
    pub fn clean(&mut self) -> usize {
        let around = self.neighbours();
        self.update(|g, r, m| (m > 1 && around.iter().all(|&c| g.get(add(r, c)) != 1)).then_some(0))
    }

    /// Turn boundary cells that are almost enclosed by fluid into fluid.
    pub fn inner_clean(&mut self) -> usize {
        let dim = self.grid.dim();
        let axes = axis_neighbours(dim);
        self.update(|g, r, m| {
            if m < 2 {
                return None;
            }
            let fluid: Vec<bool> = axes.iter().map(|&c| g.get(add(r, c)) == 1).collect();
            let count = fluid.iter().filter(|&&f| f).count();
            let opposite = (0..dim).any(|d| fluid[d] && fluid[d + dim]);
            // 2D: three of four; 3D: an opposite pair and one more
            let enclosed = if dim == 2 {
                count >= 3
            } else {
                opposite && count >= 3
            };
            enclosed.then_some(1)
        })
    }

    /// Fluid cells that touch the outside. A correct model has none.
    pub fn errors(&self) -> Vec<LatticeR> {
        let around = self.neighbours();
        self.grid
            .iter()
            .filter(|&r| self.get(r) == 1 && around.iter().any(|&c| self.get(add(r, c)) == 0))
            .collect()
    }

    /// Boundary type and outward normal of a cell.
    pub fn normal(&self, r: LatticeR) -> (BoundaryType, [i8; 3]) {
        discrete_normal(self.grid.dim(), |c| self.get(add(r, c)))
    }
}
