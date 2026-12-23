// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2024 Adrian Kummerlaender
//! Finer grids in parts of the domain.
//!
//! The method is the one of M. Rohde, D. Kandhai, J. J. Derksen, H. E. A. van den Akker, Int.
//! J. Numer. Meth. Fluids 51 (2006), 439: a coarse cell is replaced by 4 or 8 fine ones, which
//! make two steps of half the length. Populations are handed over whole, so mass and momentum
//! are kept. One layer of coarse cells inside of the refined part belongs to both grids: it
//! collides on the coarse grid and passes populations on.

use crate::{CellDynamics, DynamicsId, LatticeError, Order, SuperLattice};
use olb_cell::{CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_dynamics::momenta::{Bulk, Momenta};
use std::sync::Arc;
use thiserror::Error;

/// Why a finer grid does not fit.
#[derive(Debug, Error)]
pub enum RefineError {
    /// The refined part leaves the grid or is too thin.
    #[error("the refined part from {0:?} to {1:?} leaves the grid or is thinner than 4 cells")]
    Part([i32; 3], [i32; 3]),
    /// A boundary condition where the grids meet.
    #[error(
        "the edge of the refined part meets a boundary condition at {0:?}; only fluid and bounce-back walls can be there"
    )]
    Boundary([i32; 3]),
    /// The part spans a periodic axis, but the fine grid is not periodic there.
    #[error("the part spans the periodic axis {0}, so the fine grid has to be periodic there too")]
    Periodic(usize),
    /// The fine grid has a wrong number of cells.
    #[error("the fine grid needs {0:?} cells")]
    Size([usize; 3]),
    /// The lattice refuses the change.
    #[error(transparent)]
    Lattice(#[from] LatticeError),
}

/// A cell that does not collide.
struct Still;

impl<R: Float, D: Descriptor> CellDynamics<R, D> for Still {
    fn collide(&self, _: &mut LocalCell<R, D>, _: &mut Params<R>) -> Option<CellStatistic<R>> {
        None
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        Momenta::<R, D>::rho_u(&Bulk, cell)
    }
}

/// A coarse cell on the rim of the refined part.
struct Rim {
    coarse: [i32; 3],
    /// The fine cell with the smallest coordinates in it.
    fine: [i32; 3],
    /// Towards the coarse grid.
    normal: [i32; 3],
}

/// Grids of rising resolution, each in a part of the one before.
pub struct Refined<R: Float, D: Descriptor> {
    levels: Vec<SuperLattice<R, D>>,
    rims: Vec<Vec<Rim>>,
    /// The refined part of every grid but the last, and the dynamics of its cells.
    parts: Vec<([i32; 3], [i32; 3], DynamicsId)>,
    passive: bool,
    /// Collect statistics on every grid in this step.
    count: bool,
}

/// Relaxation frequency on the next finer grid for the same viscosity.
pub fn finer_omega(omega: f64) -> f64 {
    1.0 / (2.0 * (1.0 / omega - 0.5) + 0.5)
}

impl<R: Float, D: Descriptor> Refined<R, D> {
    /// Start with the coarsest grid.
    pub fn new(coarse: SuperLattice<R, D>) -> Self {
        Self {
            levels: vec![coarse],
            rims: Vec::new(),
            parts: Vec::new(),
            passive: false,
            count: false,
        }
    }

    /// Like [`Refined::new`], but the shared layer does not collide, as in OpenLB. That layer
    /// then has neither viscosity nor body force, which shows in every flow along it (F39). For
    /// comparisons only.
    pub fn like_upstream(coarse: SuperLattice<R, D>) -> Self {
        Self {
            passive: true,
            ..Self::new(coarse)
        }
    }

    /// Replace the cells from `from` up to, but without, `to` of the finest grid so far by
    /// finer ones. The cell `r` of the new grid lies in the cell `from + r/2`. Both grids need
    /// their dynamics before; [`finer_omega`] gives the relaxation frequency. Velocities stay
    /// the same in lattice units, accelerations are halved.
    ///
    /// A side of the part that lies on the end of the grid is not coupled: walls there belong to
    /// both grids. An opening may lie on such a side only if the part contains all of it: where
    /// the grids meet there can be no boundary condition.
    ///
    /// Upstream: refinement::rohde in src/refinement/algorithm/rohde.h @ 11b5b76e
    pub fn refine(
        &mut self,
        mut fine: SuperLattice<R, D>,
        from: [i32; 3],
        to: [i32; 3],
    ) -> Result<(), RefineError> {
        let k = self.levels.len() - 1;
        let coarse = &mut self.levels[k];
        if coarse.communicator().size() > 1 || fine.communicator().size() > 1 {
            return Err(LatticeError::Processes.into());
        }
        let (size, periodic) = (coarse.spec().size, coarse.spec().periodic);
        let end = size.map(|n| n as i32);
        // is there a coarse grid beyond the lower and the upper side?
        let sides: [[bool; 2]; 3] = std::array::from_fn(|d| {
            let whole = from[d] == 0 && to[d] == end[d];
            let open = |at_end: bool| d < D::D && !whole && (periodic[d] || !at_end);
            [open(from[d] == 0), open(to[d] == end[d])]
        });
        let fits = (0..3).all(|d| {
            let inside = from[d] >= 0 && from[d] < to[d] && to[d] <= end[d];
            inside && (!sides[d].contains(&true) || to[d] - from[d] >= 4)
        });
        if !fits {
            return Err(RefineError::Part(from, to));
        }
        let want = std::array::from_fn(|d| {
            let n = (to[d] - from[d]) as usize;
            if d < D::D { 2 * n } else { n }
        });
        if fine.spec().size != want {
            return Err(RefineError::Size(want));
        }
        let open_end = |d: &usize| {
            let whole = from[*d] == 0 && to[*d] == end[*d];
            whole && periodic[*d] && !fine.spec().periodic[*d]
        };
        if let Some(axis) = (0..D::D).find(open_end) {
            return Err(RefineError::Periodic(axis));
        }
        let normal = |r: [i32; 3]| -> [i32; 3] {
            std::array::from_fn(|d| {
                let low = sides[d][0] && r[d] == from[d];
                let high = sides[d][1] && r[d] == to[d] - 1;
                i32::from(high) - i32::from(low)
            })
        };
        let inside = |r: [i32; 3]| (0..3).all(|d| (from[d]..to[d]).contains(&r[d]));

        let mut rim = Vec::new();
        for r in coarse.spec().iter() {
            let n = normal(r);
            let solid = coarse
                .dynamics_at(r)
                .is_none_or(|d| d == DynamicsId::BOUNCE_BACK);
            if inside(r) && n != [0; 3] && !solid {
                if coarse.dynamics_at(r) != Some(DynamicsId::BULK) {
                    return Err(RefineError::Boundary(r));
                }
                rim.push(Rim {
                    coarse: r,
                    fine: std::array::from_fn(|d| (r[d] - from[d]) * if d < D::D { 2 } else { 1 }),
                    normal: n,
                });
            }
        }
        let still = coarse.register(Arc::new(Still))?;
        let coarse_still = still;
        let solid: Vec<bool> = (coarse.spec().iter())
            .map(|r| coarse.dynamics_at(r) == Some(DynamicsId::BOUNCE_BACK))
            .collect();
        let spec = coarse.spec().clone();
        let passive = self.passive;
        coarse.set_dynamics(|r| {
            let still_here = inside(r) && (passive || normal(r) == [0; 3]);
            (still_here && !solid[spec.index(r)]).then_some(still)
        });

        let still = fine.register(Arc::new(Still))?;
        let mut shared = vec![false; fine.spec().cells()];
        let spec = fine.spec().clone();
        for c in &rim {
            for r in children::<D>(c.fine) {
                shared[spec.index(r)] = true;
            }
        }
        fine.set_dynamics(|r| shared[spec.index(r)].then_some(still));
        self.levels.push(fine);
        self.rims.push(rim);
        self.parts.push((from, to, coarse_still));
        Ok(())
    }

    /// Number of grids.
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// There is always one grid.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// A grid, the coarsest first.
    pub fn level(&self, k: usize) -> &SuperLattice<R, D> {
        &self.levels[k]
    }

    /// Change a grid, for example its forces. Do not call its `step`.
    pub fn level_mut(&mut self, k: usize) -> &mut SuperLattice<R, D> {
        &mut self.levels[k]
    }

    /// One step of the coarsest grid. `before` runs before every step of every grid.
    pub fn step(&mut self, mut before: impl FnMut(usize, &mut SuperLattice<R, D>)) {
        self.advance(0, &mut before);
    }

    /// Like [`Refined::step`], and every grid collects its statistics: the finer ones in the
    /// last of their steps.
    pub fn step_with_statistics(&mut self, mut before: impl FnMut(usize, &mut SuperLattice<R, D>)) {
        self.count = true;
        self.advance(0, &mut before);
        self.count = false;
    }

    /// Give the coarse cells below every finer grid the mean of the cells that replace them,
    /// so that the coarse grids can be read as a whole. Those cells take no part in a step.
    pub fn restrict(&mut self) {
        for k in (0..self.parts.len()).rev() {
            let (from, to, still) = self.parts[k];
            let (coarse, fine) = self.levels.split_at_mut(k + 1);
            let (coarse, fine) = (&mut coarse[k], &fine[0]);
            let flows = |l: &SuperLattice<R, D>, r| {
                l.dynamics_at(r)
                    .is_some_and(|d| d != DynamicsId::BOUNCE_BACK)
            };
            for r in coarse.spec().clone().iter() {
                let inside = (0..3).all(|d| (from[d]..to[d]).contains(&r[d]));
                if !inside || coarse.dynamics_at(r) != Some(still) {
                    continue;
                }
                let first =
                    std::array::from_fn(|d| (r[d] - from[d]) * if d < D::D { 2 } else { 1 });
                let mut sum = [R::zero(); olb_platform_simd::MAX_Q];
                let mut count = 0;
                for c in children::<D>(first).filter(|&c| flows(fine, c)) {
                    if let Some(child) = fine.populations(c) {
                        sum.iter_mut()
                            .zip(child.as_ref())
                            .for_each(|(s, f)| *s = *s + *f);
                        count += 1;
                    }
                }
                if count > 0 {
                    coarse.set_populations(r, &D::pops(|i| sum[i] / R::int(count)));
                }
            }
        }
    }

    fn advance(&mut self, k: usize, before: &mut impl FnMut(usize, &mut SuperLattice<R, D>)) {
        before(k, &mut self.levels[k]);
        if k + 1 == self.levels.len() {
            match self.count {
                true => self.levels[k].step_with_statistics(),
                false => self.levels[k].step(),
            }
            return;
        }
        let statistics = self.count || self.levels[k].needs_statistics();
        self.levels[k].collide(statistics);
        let (coarse, fine) = self.levels.split_at_mut(k + 1);
        for c in &self.rims[k] {
            // cells of the rim exist in both grids, see `refine`
            let Some(mother) = coarse[k].populations(c.coarse) else {
                continue;
            };
            for r in children::<D>(c.fine) {
                let Some(old) = fine[0].populations(r) else {
                    continue;
                };
                let new = D::pops(|i| {
                    let inward = i > 0 && dot(D::C[i], c.normal) <= 0;
                    if inward {
                        mother.as_ref()[i]
                    } else {
                        old.as_ref()[i]
                    }
                });
                fine[0].set_populations(r, &new);
            }
        }
        self.advance(k + 1, before);
        self.advance(k + 1, before);
        let (coarse, fine) = self.levels.split_at_mut(k + 1);
        coarse[k].stream(statistics);
        let count = R::int(1 << D::D);
        for c in &self.rims[k] {
            let Some(old) = coarse[k].populations(c.coarse) else {
                continue;
            };
            let mut sum = [R::zero(); olb_platform_simd::MAX_Q];
            for r in children::<D>(c.fine) {
                if let Some(child) = fine[0].populations(r) {
                    sum.iter_mut()
                        .zip(child.as_ref())
                        .for_each(|(s, f)| *s = *s + *f);
                }
            }
            let new = D::pops(|i| {
                if dot(D::C[i], c.normal) > 0 {
                    sum[i] / count
                } else {
                    old.as_ref()[i]
                }
            });
            coarse[k].set_populations(c.coarse, &new);
        }
    }

    /// Set the order of reductions and operators on all grids.
    pub fn set_order(&mut self, order: Order) {
        self.levels.iter_mut().for_each(|l| l.order = order);
    }
}

/// Product of a lattice direction and a normal.
fn dot(c: [i8; 3], n: [i32; 3]) -> i32 {
    (0..3).map(|d| i32::from(c[d]) * n[d]).sum()
}

/// The fine cells in a coarse one, the last axis fastest.
fn children<D: Descriptor>(first: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    (0..1i32 << D::D).map(move |n| {
        std::array::from_fn(|d| {
            let bit = if d < D::D { n >> (D::D - 1 - d) & 1 } else { 0 };
            first[d] + bit
        })
    })
}
