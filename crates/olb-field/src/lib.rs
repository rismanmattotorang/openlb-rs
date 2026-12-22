// SPDX-License-Identifier: GPL-3.0-or-later
// The propagation scheme follows OpenLB:
//   Copyright (C) 2021 Adrian Kummerlaender
//! Cyclic population columns.
//!
//! Propagation moves an index, not data: population `i` of every cell travels by the same
//! memory distance, so streaming a whole column is one addition modulo its length
//! (SPECS.md, decision D5). This is the portable fallback of section 5.2, without the
//! double virtual mapping that `olb-vmem` adds in Phase 2.
//!
//! Upstream: src/core/platform/cpu/sisd/column.h @ 11b5b76e
#![forbid(unsafe_code)]

/// One population of every cell of a block.
#[derive(Clone, Debug)]
pub struct CyclicColumn<T> {
    data: Vec<T>,
    /// Physical position of logical cell 0.
    start: usize,
}

impl<T: Copy> CyclicColumn<T> {
    /// A column of `len` copies of `value`.
    pub fn new(len: usize, value: T) -> Self {
        Self {
            data: vec![value; len],
            start: 0,
        }
    }
    /// Number of cells.
    pub fn len(&self) -> usize {
        self.data.len()
    }
    /// True for a column without cells.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    #[inline(always)]
    fn physical(&self, cell: usize) -> usize {
        debug_assert!(cell < self.data.len());
        let k = cell + self.start;
        if k >= self.data.len() {
            k - self.data.len()
        } else {
            k
        }
    }
    /// Value of a cell.
    #[inline(always)]
    pub fn get(&self, cell: usize) -> T {
        self.data[self.physical(cell)]
    }
    /// Overwrite the value of a cell.
    #[inline(always)]
    pub fn set(&mut self, cell: usize, v: T) {
        let k = self.physical(cell);
        self.data[k] = v;
    }
    /// Move every value by `distance` cells: afterwards cell `x` holds the former value of
    /// cell `x - distance`, modulo the length. Cost: O(1).
    pub fn rotate(&mut self, distance: isize) {
        let n = self.data.len() as isize;
        if n > 0 {
            self.start = (self.start as isize - distance).rem_euclid(n) as usize;
        }
    }
    /// Number of cells from `cell` on that are adjacent in memory.
    #[inline(always)]
    pub fn contiguous(&self, cell: usize) -> usize {
        self.data.len() - self.physical(cell)
    }
    /// Cells `cell .. cell + len` as one slice. `len` must not exceed
    /// [`contiguous`](Self::contiguous).
    #[inline(always)]
    pub fn row_mut(&mut self, cell: usize, len: usize) -> &mut [T] {
        let k = self.physical(cell);
        &mut self.data[k..k + len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Theorem 5: rotation equals explicit streaming.
    #[test]
    fn rotation_equals_explicit_streaming() {
        let n = 37usize;
        let mut column = CyclicColumn::new(n, 0);
        let mut explicit: Vec<usize> = (0..n).map(|v| v * v + 1).collect();
        for (i, &v) in explicit.iter().enumerate() {
            column.set(i, v);
        }
        for distance in [1isize, -1, 5, -12, 36, -36, 0] {
            column.rotate(distance);
            explicit = (0..n as isize)
                .map(|x| explicit[(x - distance).rem_euclid(n as isize) as usize])
                .collect();
            assert!((0..n).all(|i| column.get(i) == explicit[i]));
        }
    }

    #[test]
    fn rows_are_contiguous_except_at_the_seam() {
        let mut c = CyclicColumn::new(10, 0);
        (0..10).for_each(|i| c.set(i, i));
        c.rotate(3);
        assert_eq!(c.row_mut(3, 4), [0, 1, 2, 3]);
        assert_eq!(c.contiguous(1), 2);
        assert_eq!(c.row_mut(1, 2), [8, 9]);
    }
}
