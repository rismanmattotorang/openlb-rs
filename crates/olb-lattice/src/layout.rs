// SPDX-License-Identifier: GPL-3.0-or-later
//! Memory layout of a block and its place in the global grid.

/// Position and size of one block in the global grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    /// Global position of the first core cell.
    pub origin: [i32; 3],
    /// Core cells per axis.
    pub size: [usize; 3],
}

/// The global grid, its periodic axes and its blocks. Blocks must not
/// overlap. Cells outside all blocks do not exist: nothing is stored there and vacuum
/// streams in from them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatticeSpec {
    /// Cells per axis.
    pub size: [usize; 3],
    /// Periodic axes.
    pub periodic: [bool; 3],
    /// Blocks.
    pub blocks: Vec<BlockSpec>,
}

impl LatticeSpec {
    /// Map a position into the grid; `None` outside of a non-periodic axis.
    pub fn wrap(&self, mut r: [i32; 3]) -> Option<[i32; 3]> {
        for d in 0..3 {
            let n = self.size[d] as i32;
            if !(0..n).contains(&r[d]) {
                if !self.periodic[d] {
                    return None;
                }
                r[d] = r[d].rem_euclid(n);
            }
        }
        Some(r)
    }
    /// Index of a cell in the global grid; z runs fastest.
    pub fn index(&self, r: [i32; 3]) -> usize {
        (r[0] as usize * self.size[1] + r[1] as usize) * self.size[2] + r[2] as usize
    }
    /// Position of the cell with an index, the inverse of [`LatticeSpec::index`].
    pub fn position(&self, cell: usize) -> [i32; 3] {
        let [_, ny, nz] = self.size;
        [cell / nz / ny, cell / nz % ny, cell % nz].map(|v| v as i32)
    }
    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.size.iter().product()
    }
    /// All positions in index order.
    pub fn iter(&self) -> impl Iterator<Item = [i32; 3]> + use<> {
        let [nx, ny, nz] = self.size.map(|n| n as i32);
        (0..nx).flat_map(move |x| (0..ny).flat_map(move |y| (0..nz).map(move |z| [x, y, z])))
    }
}

/// A block with its halo; z runs fastest.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub spec: BlockSpec,
    pub pad: [usize; 3],
    pub padded: [usize; 3],
}

impl Layout {
    pub fn new(spec: BlockSpec, dim: usize, overlap: usize) -> Self {
        let pad = std::array::from_fn(|d| if d < dim { overlap } else { 0 });
        let padded = std::array::from_fn(|d| spec.size[d] + 2 * pad[d]);
        Self { spec, pad, padded }
    }
    pub fn cells(&self) -> usize {
        self.padded.iter().product()
    }
    /// Memory distance of a cell offset.
    pub fn distance(&self, c: [i32; 3]) -> isize {
        let [_, ny, nz] = self.padded.map(|n| n as isize);
        (c[0] as isize * ny + c[1] as isize) * nz + c[2] as isize
    }
    /// Memory index of a global position that lies in the padded block.
    pub fn index(&self, r: [i32; 3]) -> Option<usize> {
        let mut l = [0i32; 3];
        for d in 0..3 {
            l[d] = r[d] - self.spec.origin[d] + self.pad[d] as i32;
            if l[d] < 0 || l[d] >= self.padded[d] as i32 {
                return None;
            }
        }
        Some(self.distance(l) as usize)
    }
    /// Global position of a memory index: the inverse of [`index`](Self::index).
    pub fn position(&self, cell: usize) -> [i32; 3] {
        let [_, ny, nz] = self.padded;
        let l = [cell / nz / ny, cell / nz % ny, cell % nz];
        std::array::from_fn(|d| l[d] as i32 - self.pad[d] as i32 + self.spec.origin[d])
    }
    /// Is the global position in the core?
    pub fn is_core(&self, r: [i32; 3]) -> bool {
        (0..3).all(|d| {
            let l = r[d] - self.spec.origin[d];
            l >= 0 && l < self.spec.size[d] as i32
        })
    }
    fn range(&self, d: usize, halo: bool) -> std::ops::Range<i32> {
        let p = if halo { self.pad[d] as i32 } else { 0 };
        self.spec.origin[d] - p..self.spec.origin[d] + self.spec.size[d] as i32 + p
    }
    /// Global positions of all cells, optionally with the halo. Positions in the halo are not
    /// wrapped.
    pub fn positions(&self, halo: bool) -> impl Iterator<Item = [i32; 3]> + use<> {
        let (x, y, z) = (
            self.range(0, halo),
            self.range(1, halo),
            self.range(2, halo),
        );
        x.flat_map(move |a| {
            let z = z.clone();
            y.clone()
                .flat_map(move |b| z.clone().map(move |c| [a, b, c]))
        })
    }
}
