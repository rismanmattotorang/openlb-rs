// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2006, 2007 Jonas Latt
//! Lattice statistics of the last collision.

use olb_core::reduce::pairwise_sum;

/// Averages and extremes over all colliding cells, taken before the collision.
///
/// Upstream: src/core/{latticeStatistics.h,superLattice.hh} @ 11b5b76e
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Statistics {
    /// Average density.
    pub average_rho: f64,
    /// Average kinetic energy per unit mass, `u²/2`.
    pub average_energy: f64,
    /// Largest velocity magnitude.
    pub max_u: f64,
    /// Number of contributing cells.
    pub cells: usize,
}

impl Default for Statistics {
    fn default() -> Self {
        Self {
            average_rho: 1.0,
            average_energy: 0.0,
            max_u: 0.0,
            cells: 0,
        }
    }
}

/// Marks a cell that does not contribute.
pub(crate) const SKIP: f64 = f64::NEG_INFINITY;

impl Statistics {
    /// Combine per-block averages the way OpenLB does.
    pub(crate) fn upstream(blocks: impl Iterator<Item = Self>) -> Self {
        let (mut weight, mut rho, mut energy, mut max_u, mut cells) = (0.0, 0.0, 0.0, 0.0f64, 0);
        for b in blocks.filter(|b| b.cells > 0) {
            let w = b.cells as f64;
            weight += w;
            rho += b.average_rho * w;
            energy += b.average_energy * w;
            max_u = max_u.max(b.max_u);
            cells += b.cells;
        }
        if cells == 0 {
            return Self::default();
        }
        Self {
            average_rho: rho / weight,
            average_energy: energy / weight,
            max_u,
            cells,
        }
    }

    /// Sum one block in cell order.
    pub(crate) fn sequential(rho: &[f64], u_sqr: &[f64]) -> Self {
        let (mut sum_rho, mut sum_u, mut max, mut cells) = (0.0, 0.0, 0.0f64, 0usize);
        for (&r, &u) in rho.iter().zip(u_sqr) {
            if r != SKIP {
                sum_rho += r;
                sum_u += u;
                max = max.max(u);
                cells += 1;
            }
        }
        let n = cells.max(1) as f64;
        Self {
            average_rho: sum_rho / n,
            average_energy: sum_u * 0.5 / n,
            max_u: max.sqrt(),
            cells,
        }
    }

    /// Sum the global grid over a fixed tree. Inputs are in global cell order.
    pub(crate) fn deterministic(rho: &mut [f64], u_sqr: &mut [f64]) -> Self {
        let mut cells = 0;
        let mut max = 0.0f64;
        for (r, u) in rho.iter_mut().zip(u_sqr.iter_mut()) {
            if *r == SKIP {
                (*r, *u) = (0.0, 0.0);
            } else {
                cells += 1;
                max = max.max(*u);
            }
        }
        if cells == 0 {
            return Self::default();
        }
        let n = cells as f64;
        Self {
            average_rho: pairwise_sum(rho) / n,
            average_energy: pairwise_sum(u_sqr) * 0.5 / n,
            max_u: max.sqrt(),
            cells,
        }
    }
}
