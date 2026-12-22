// SPDX-License-Identifier: GPL-3.0-or-later
//! Which blocks exist, and which device computes them.

use crate::SuperGeometry;
use olb_lattice::{BlockSpec, LatticeSpec};

/// Distribution of weighted items over devices.
#[derive(Clone, Debug, PartialEq)]
pub struct Assignment {
    /// Device of every item.
    pub device: Vec<usize>,
    /// Time that every device needs: assigned weight divided by its speed.
    pub time: Vec<f64>,
}

impl Assignment {
    /// Longest processing time first: hand the heaviest remaining item to the device that
    /// finishes it first. On `m` equal devices the slowest one needs at most
    /// `4/3 − 1/(3m)` of the shortest possible time (Graham 1969; theorem 12 of the report).
    ///
    /// `speed` holds one positive number per device, for example measured cell updates per
    /// second. Without a device the result is empty.
    pub fn lpt(weight: &[u64], speed: &[f64]) -> Self {
        let mut out = Self {
            device: vec![0; weight.len()],
            time: vec![0.0; speed.len()],
        };
        let mut load = vec![0u64; speed.len()];
        let mut order: Vec<usize> = (0..weight.len()).collect();
        // stable: equal weights keep their order, so the result is reproducible
        order.sort_by_key(|&i| std::cmp::Reverse(weight[i]));
        for i in order {
            let end = |d: usize| (load[d] + weight[i]) as f64 / speed[d];
            let Some(best) = (0..speed.len()).min_by(|&a, &b| end(a).total_cmp(&end(b))) else {
                break;
            };
            load[best] += weight[i];
            out.device[i] = best;
        }
        for (d, t) in out.time.iter_mut().enumerate() {
            *t = load[d] as f64 / speed[d];
        }
        out
    }

    /// Time of the slowest device divided by the mean; 1 is perfect balance.
    pub fn imbalance(&self) -> f64 {
        let max = self.time.iter().copied().fold(0.0, f64::max);
        let mean = self.time.iter().sum::<f64>() / self.time.len().max(1) as f64;
        if mean > 0.0 { max / mean } else { 1.0 }
    }
}

impl SuperGeometry {
    /// The blocks that hold cells of the model. Blocks outside it are dropped, the others
    /// shrink to the smallest box around their cells with material ≠ 0.
    ///
    /// Upstream: CuboidDecomposition::shrink and removeEmpty in
    /// src/geometry/cuboidDecomposition.hh @ 11b5b76e
    pub fn sparse_blocks(&self) -> Vec<BlockSpec> {
        let shrunk = self.grid().blocks().iter().filter_map(|b| {
            let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
            for r in cells(b.origin, b.size).filter(|&r| self.get(r) != 0) {
                for d in 0..3 {
                    lo[d] = lo[d].min(r[d]);
                    hi[d] = hi[d].max(r[d]);
                }
            }
            (lo[0] <= hi[0]).then(|| BlockSpec {
                origin: lo,
                size: std::array::from_fn(|d| (hi[d] - lo[d] + 1) as usize),
            })
        });
        shrunk.collect()
    }

    /// A lattice of the blocks that hold cells, ordered by device: the threads of the CPU
    /// take neighbouring entries of the list, so that each gets about the same work.
    pub fn sparse_lattice(&self, devices: usize) -> (LatticeSpec, Assignment) {
        let blocks = self.sparse_blocks();
        let work = |b: &BlockSpec| {
            cells(b.origin, b.size)
                .filter(|&r| self.get(r) != 0)
                .count()
        };
        let weights: Vec<u64> = blocks.iter().map(|b| work(b) as u64).collect();
        let mut assignment = Assignment::lpt(&weights, &vec![1.0; devices.max(1)]);
        let mut order: Vec<usize> = (0..blocks.len()).collect();
        order.sort_by_key(|&i| assignment.device[i]);
        assignment.device = order.iter().map(|&i| assignment.device[i]).collect();
        let spec = LatticeSpec {
            size: self.grid().size(),
            periodic: self.grid().periodic(),
            blocks: order.iter().map(|&i| blocks[i]).collect(),
        };
        (spec, assignment)
    }
}

fn cells(origin: [i32; 3], size: [usize; 3]) -> impl Iterator<Item = [i32; 3]> {
    let axis = move |d: usize| origin[d]..origin[d] + size[d] as i32;
    axis(0).flat_map(move |x| axis(1).flat_map(move |y| axis(2).map(move |z| [x, y, z])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CuboidDecomposition, Point};
    use olb_core::units::Length;

    /// Shortest possible time on equal devices, by exhaustive search.
    fn optimum(weight: &[u64], load: &mut [u64], best: &mut u64) {
        let now = load.iter().copied().max().unwrap_or(0);
        if now >= *best {
            return;
        }
        let Some((&w, rest)) = weight.split_first() else {
            *best = now;
            return;
        };
        for d in 0..load.len() {
            // devices with equal load are interchangeable
            if load[..d].contains(&load[d]) {
                continue;
            }
            load[d] += w;
            optimum(rest, load, best);
            load[d] -= w;
        }
    }

    /// Check P10: Graham's bound holds, and is reached.
    #[test]
    fn graham_bound() {
        let mut state = 7u64;
        let mut random = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % n
        };
        for _ in 0..600 {
            let m = 2 + random(3) as usize;
            let weight: Vec<u64> = (0..3 + random(7)).map(|_| 1 + random(40)).collect();
            let mut best = u64::MAX;
            optimum(&weight, &mut vec![0; m], &mut best);
            let a = Assignment::lpt(&weight, &vec![1.0; m]);
            let worst = a.time.iter().copied().fold(0.0, f64::max);
            let bound = 4.0 / 3.0 - 1.0 / (3.0 * m as f64);
            assert!(worst <= bound * best as f64 + 1e-9, "{weight:?} on {m}");
            assert!(worst >= best as f64);
        }
        let a = Assignment::lpt(&[5, 5, 4, 4, 3, 3, 3], &[1.0; 3]);
        assert_eq!(a.time.iter().copied().fold(0.0, f64::max), 11.0); // the optimum is 9
    }

    #[test]
    fn a_faster_device_gets_more() {
        let a = Assignment::lpt(&[1; 30], &[2.0, 1.0]);
        assert_eq!(a.time, [10.0, 10.0]);
        assert_eq!(a.imbalance(), 1.0);
        assert_eq!(Assignment::lpt(&[1, 2], &[]).device, [0, 0]);
    }

    #[test]
    fn empty_space_has_no_blocks() {
        // an L: three of four quadrants
        let grid = CuboidDecomposition::new(2, Point::default(), Length::new(1.0), [20, 20, 1])
            .unwrap()
            .split([2, 2, 1])
            .unwrap();
        let inside = |r: [i32; 3]| r[0] < 8 || (r[1] < 7 && r[0] < 15);
        let g = SuperGeometry::from_fn(grid, |r| u16::from(inside(r)));
        let blocks = g.sparse_blocks();
        let sizes: Vec<_> = blocks.iter().map(|b| b.size).collect();
        assert_eq!(sizes, [[10, 10, 1], [8, 10, 1], [5, 7, 1]]);
        let held: usize = sizes.iter().map(|s| s[0] * s[1]).sum();
        assert!(held >= g.count(1));
        let (spec, a) = g.sparse_lattice(2);
        assert_eq!(a.device, [0, 1, 1]);
        assert_eq!(spec.blocks[0].size, [10, 10, 1]);
    }
}
