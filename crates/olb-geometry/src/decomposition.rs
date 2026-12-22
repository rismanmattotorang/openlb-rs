// SPDX-License-Identifier: GPL-3.0-or-later
//! Decomposition of the global grid into cuboids.

use crate::{LatticeR, Point};
use olb_core::units::Length;

/// A box of cells in the global grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cuboid {
    /// Global position of the first cell.
    pub origin: LatticeR,
    /// Cells per axis; 1 along z in two dimensions.
    pub size: [usize; 3],
}

impl Cuboid {
    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.size.iter().product()
    }
    /// Does the box contain a global position?
    pub fn contains(&self, r: LatticeR) -> bool {
        (0..3).all(|d| r[d] >= self.origin[d] && r[d] < self.origin[d] + self.size[d] as i32)
    }
}

/// Why a decomposition is impossible.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum DecompositionError {
    /// The grid has an empty axis, or too many cells for 32-bit positions.
    #[error("grid of {0:?} cells is not supported")]
    Size([usize; 3]),
    /// The cell size is not a positive number.
    #[error("cell size must be positive and finite")]
    CellSize,
    /// More blocks along an axis than cells.
    #[error(
        "cannot split {cells} cells of axis {axis} into {blocks} blocks of at least {min} cells"
    )]
    TooManyBlocks {
        /// Axis number.
        axis: usize,
        /// Cells along the axis.
        cells: usize,
        /// Requested blocks.
        blocks: usize,
        /// Smallest admissible block.
        min: usize,
    },
}

/// Smallest block edge when an axis is split. A halo of width 3 then never needs data from
/// beyond the direct neighbour.
pub const MIN_BLOCK: usize = 3;

/// The global grid and its blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct CuboidDecomposition {
    dim: usize,
    origin: Point,
    dx: Length,
    size: [usize; 3],
    periodic: [bool; 3],
    blocks: Vec<Cuboid>,
}

impl CuboidDecomposition {
    /// One block covering `size` cells.
    pub fn new(
        dim: usize,
        origin: Point,
        dx: Length,
        size: [usize; 3],
    ) -> Result<Self, DecompositionError> {
        let ok = (dim == 3 || (dim == 2 && size[2] == 1))
            && size.iter().all(|&n| n > 0 && n < (1 << 20))
            && size.iter().map(|&n| n as u64).product::<u64>() < (1 << 32);
        if !ok {
            return Err(DecompositionError::Size(size));
        }
        if !(dx.si().is_finite() && dx.si() > 0.0) {
            return Err(DecompositionError::CellSize);
        }
        let blocks = vec![Cuboid {
            origin: [0; 3],
            size,
        }];
        Ok(Self {
            dim,
            origin,
            dx,
            size,
            periodic: [false; 3],
            blocks,
        })
    }

    /// Cover the box `origin … origin + extent` with cells on both faces, as OpenLB does.
    ///
    /// Upstream: src/geometry/cuboidDecomposition.hh @ 11b5b76e
    pub fn covering(
        dim: usize,
        origin: Point,
        extent: Point,
        dx: Length,
    ) -> Result<Self, DecompositionError> {
        if !(dx.si().is_finite() && dx.si() > 0.0) {
            return Err(DecompositionError::CellSize);
        }
        let e = extent.si();
        let n = |d: usize| {
            if d < dim {
                (e[d] / dx.si() + 1.5) as usize
            } else {
                1
            }
        };
        Self::new(dim, origin, dx, [n(0), n(1), n(2)])
    }

    /// Set the periodic axes.
    pub fn with_periodicity(mut self, periodic: [bool; 3]) -> Self {
        self.periodic = periodic;
        self
    }

    /// Split every axis into the given number of nearly equal blocks.
    pub fn split(mut self, parts: [usize; 3]) -> Result<Self, DecompositionError> {
        let mut cuts: [Vec<(i32, usize)>; 3] = Default::default();
        for axis in 0..3 {
            let (cells, blocks) = (self.size[axis], parts[axis]);
            if blocks == 0 || (blocks > 1 && cells / blocks < MIN_BLOCK) {
                return Err(DecompositionError::TooManyBlocks {
                    axis,
                    cells,
                    blocks,
                    min: MIN_BLOCK,
                });
            }
            let mut start = 0;
            for b in 0..blocks {
                let len = cells / blocks + usize::from(b < cells % blocks);
                cuts[axis].push((start as i32, len));
                start += len;
            }
        }
        self.blocks.clear();
        for &(x, nx) in &cuts[0] {
            for &(y, ny) in &cuts[1] {
                for &(z, nz) in &cuts[2] {
                    self.blocks.push(Cuboid {
                        origin: [x, y, z],
                        size: [nx, ny, nz],
                    });
                }
            }
        }
        Ok(self)
    }

    /// Split into about `blocks` blocks, always halving the longest block edge.
    pub fn split_evenly(self, blocks: usize) -> Result<Self, DecompositionError> {
        let mut parts = [1usize; 3];
        while parts.iter().product::<usize>() < blocks {
            let edge = |d: usize| self.size[d] / parts[d];
            let Some(axis) = (0..self.dim)
                .filter(|&d| self.size[d] / (parts[d] * 2) >= MIN_BLOCK)
                .max_by_key(|&d| (edge(d), 2 - d))
            else {
                break;
            };
            parts[axis] *= 2;
        }
        self.split(parts)
    }

    /// Spatial dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Cells per axis of the global grid.
    pub fn size(&self) -> [usize; 3] {
        self.size
    }
    /// Total number of cells.
    pub fn cells(&self) -> usize {
        self.size.iter().product()
    }
    /// Cell size.
    pub fn dx(&self) -> Length {
        self.dx
    }
    /// Position of cell `(0, 0, 0)`.
    pub fn origin(&self) -> Point {
        self.origin
    }
    /// Periodic axes.
    pub fn periodic(&self) -> [bool; 3] {
        self.periodic
    }
    /// The blocks, ordered by position.
    pub fn blocks(&self) -> &[Cuboid] {
        &self.blocks
    }
    /// Physical position of a cell centre.
    pub fn position(&self, r: LatticeR) -> Point {
        let (o, dx) = (self.origin.si(), self.dx.si());
        Point::new(
            o[0] + f64::from(r[0]) * dx,
            o[1] + f64::from(r[1]) * dx,
            o[2] + f64::from(r[2]) * dx,
        )
    }
    /// Map a position into the grid through the periodic axes; `None` outside.
    pub fn wrap(&self, mut r: LatticeR) -> Option<LatticeR> {
        for d in 0..3 {
            let n = self.size[d] as i32;
            if r[d] < 0 || r[d] >= n {
                if !self.periodic[d] {
                    return None;
                }
                r[d] = r[d].rem_euclid(n);
            }
        }
        Some(r)
    }
    /// Index of a cell of the global grid; z runs fastest.
    pub fn index(&self, r: LatticeR) -> usize {
        (r[0] as usize * self.size[1] + r[1] as usize) * self.size[2] + r[2] as usize
    }
    /// All cells in index order.
    pub fn iter(&self) -> impl Iterator<Item = LatticeR> + use<> {
        let [nx, ny, nz] = self.size.map(|n| n as i32);
        (0..nx).flat_map(move |x| (0..ny).flat_map(move |y| (0..nz).map(move |z| [x, y, z])))
    }
}

impl From<&CuboidDecomposition> for olb_lattice::LatticeSpec {
    fn from(g: &CuboidDecomposition) -> Self {
        let block = |b: &Cuboid| olb_lattice::BlockSpec {
            origin: b.origin,
            size: b.size,
        };
        Self {
            size: g.size,
            periodic: g.periodic,
            blocks: g.blocks.iter().map(block).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(size: [usize; 3]) -> CuboidDecomposition {
        CuboidDecomposition::new(3, Point::default(), Length::new(1.0), size).unwrap()
    }

    #[test]
    fn blocks_partition_the_grid() {
        for parts in [[1, 1, 1], [2, 1, 3], [3, 2, 2]] {
            let g = grid([11, 9, 10]).split(parts).unwrap();
            for r in g.iter() {
                assert_eq!(g.blocks().iter().filter(|b| b.contains(r)).count(), 1);
            }
            assert_eq!(
                g.blocks().iter().map(Cuboid::cells).sum::<usize>(),
                g.cells()
            );
        }
        assert_eq!(
            grid([64, 32, 32]).split_evenly(8).unwrap().blocks().len(),
            8
        );
        assert!(grid([4, 4, 4]).split([2, 1, 1]).is_err());
    }

    #[test]
    fn wrapping_respects_periodicity() {
        let g = grid([4, 5, 6]).with_periodicity([true, false, false]);
        assert_eq!(g.wrap([-1, 0, 0]), Some([3, 0, 0]));
        assert_eq!(g.wrap([0, -1, 0]), None);
    }

    #[test]
    fn covering_places_cells_on_both_faces() {
        let g = CuboidDecomposition::covering(
            2,
            Point::default(),
            Point::new(2.0, 1.0, 0.0),
            Length::new(0.1),
        )
        .unwrap();
        assert_eq!(g.size(), [21, 11, 1]);
    }

    #[test]
    fn bad_input_is_an_error() {
        let make = |n, dx| CuboidDecomposition::new(3, Point::default(), Length::new(dx), n);
        assert!(make([0, 1, 1], 1.0).is_err());
        assert!(make([1 << 19, 1 << 19, 1 << 19], 1.0).is_err());
        assert!(make([4, 4, 4], f64::NAN).is_err());
    }
}
