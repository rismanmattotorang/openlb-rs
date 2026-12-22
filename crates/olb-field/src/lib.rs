// SPDX-License-Identifier: GPL-3.0-or-later
// The propagation scheme follows OpenLB:
//   Copyright (C) 2021 Adrian Kummerlaender
//! Cyclic population columns.
//!
//! Propagation moves an index, not data: population `i` of every cell travels by the same
//! memory distance, so streaming a whole column is one addition modulo its length
//! (SPECS.md, decision D5). The memory is a [`Ring`]: with a double mapping every row of
//! cells is one slice, without it a row ends at the seam of the ring.
//!
//! Upstream: src/core/platform/cpu/{sisd,simd}/column.h @ 11b5b76e
#![forbid(unsafe_code)]

use olb_vmem::{Item, Ring};

/// One population of every cell of a block.
#[derive(Clone, Debug)]
pub struct CyclicColumn<T: Item> {
    data: Ring<T>,
    /// Number of cells; the ring may be longer.
    cells: usize,
    /// Physical position of logical cell 0.
    start: usize,
}

impl<T: Item> CyclicColumn<T> {
    /// A column of `len` copies of `value`.
    pub fn new(len: usize, value: T) -> Self {
        Self::on(Ring::new(len, value), len, 0)
    }
    /// A column whose cell 0 lies at physical position `start`. Columns of equal length get
    /// different positions, so that the same cell of different populations does not fall
    /// into the same cache set.
    pub fn staggered(len: usize, value: T, start: usize) -> Self {
        Self::on(Ring::new(len, value), len, start)
    }
    fn on(data: Ring<T>, cells: usize, start: usize) -> Self {
        let start = start % data.len().max(1);
        Self { data, cells, start }
    }
    /// Number of cells.
    pub fn len(&self) -> usize {
        self.cells
    }
    /// True for a column without cells.
    pub fn is_empty(&self) -> bool {
        self.cells == 0
    }
    #[inline(always)]
    fn physical(&self, cell: usize) -> usize {
        debug_assert!(cell < self.cells);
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
        self.data.get(self.physical(cell))
    }
    /// Overwrite the value of a cell.
    #[inline(always)]
    pub fn set(&mut self, cell: usize, v: T) {
        let k = self.physical(cell);
        self.data.set(k, v);
    }
    /// Move every value by `distance` cells: afterwards cell `x` holds the former value of
    /// cell `x - distance`. Values that leave one end of the ring enter at the other; the
    /// halo exchange overwrites them. Cost: O(1).
    pub fn rotate(&mut self, distance: isize) {
        let n = self.data.len() as isize;
        if n > 0 {
            self.start = (self.start as isize - distance).rem_euclid(n) as usize;
        }
    }
    /// Number of cells from `cell` on that are adjacent in memory.
    #[inline(always)]
    pub fn contiguous(&self, cell: usize) -> usize {
        self.data
            .contiguous(self.physical(cell))
            .min(self.cells - cell)
    }
    /// Cells `cell .. cell + len` as one slice. `len` must not exceed
    /// [`contiguous`](Self::contiguous).
    #[inline(always)]
    pub fn row_mut(&mut self, cell: usize, len: usize) -> &mut [T] {
        let k = self.physical(cell);
        self.data.window_mut(k..k + len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A column on an ordinary allocation and, where the system has it, a double-mapped one.
    fn columns(n: usize) -> Vec<CyclicColumn<u64>> {
        let mut c = vec![CyclicColumn::on(Ring::heap(n, 0), n, 5)];
        c.extend(Ring::double_mapped(n, 0).map(|r| CyclicColumn::on(r, n, 5)));
        c
    }

    /// Theorem 5: rotation equals explicit streaming, for every value that stays inside.
    #[test]
    fn rotation_equals_explicit_streaming() {
        for n in [37usize, 700] {
            for mut column in columns(n) {
                let mut explicit: Vec<Option<u64>> = (0..n as u64).map(|v| Some(v * v)).collect();
                (0..n).for_each(|i| column.set(i, (i * i) as u64));
                for distance in [1isize, -1, 5, -12, 20, -20, 0, 9] {
                    column.rotate(distance);
                    let from = |x: usize| usize::try_from(x as isize - distance).ok();
                    explicit = (0..n)
                        .map(|x| from(x).and_then(|x| explicit.get(x).copied().flatten()))
                        .collect();
                    for (i, v) in explicit.iter().enumerate() {
                        assert!(v.is_none_or(|v| column.get(i) == v), "cell {i} of {n}");
                    }
                }
            }
        }
    }

    #[test]
    fn rows_are_contiguous_except_at_the_seam() {
        for mut c in columns(600) {
            (0..600).for_each(|i| c.set(i, i as u64));
            c.rotate(3);
            assert_eq!(c.row_mut(3, 4), [0, 1, 2, 3]);
            for cell in 3..600 {
                let len = c.contiguous(cell);
                assert!((1..=600 - cell).contains(&len));
                let expected: Vec<u64> = (cell as u64 - 3..).take(len).collect();
                assert_eq!(c.row_mut(cell, len), expected);
            }
            if c.data.is_double_mapped() {
                assert!((3..600).all(|cell| c.contiguous(cell) == 600 - cell));
            }
        }
    }
}
