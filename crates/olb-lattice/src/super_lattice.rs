// SPDX-License-Identifier: GPL-3.0-or-later
//! The lattice as a whole.

use crate::block::{BOUNCE_BACK, BULK, Block, BulkKernel, CUSTOM, Kernel, NONE, Placed, Table};
use crate::layout::Layout;
use crate::statistics::SKIP;
use crate::{CellDynamics, LatticeSpec, Order, PostStreamOperator, Statistics};
use olb_cell::{LocalCell, Params};
use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_dynamics::Collision;
use olb_dynamics::equilibrium::second_order_all;
use olb_kernels::Kernels;
use olb_platform_simd::{Backend, SimdFloat};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::Arc;

/// Halo width. Post-stream operators may read this far.
const OVERLAP: usize = 2;

/// Names the dynamics of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DynamicsId(u16);

impl DynamicsId {
    /// No collision: populations pass through. Used outside the domain.
    pub const NONE: Self = Self(NONE);
    /// The collision operator of the lattice.
    pub const BULK: Self = Self(BULK);
    /// Full-way bounce-back.
    pub const BOUNCE_BACK: Self = Self(BOUNCE_BACK);
}

/// Why a lattice cannot be built.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum LatticeError {
    /// A block leaves the grid or overlaps another one.
    #[error("the blocks overlap or leave the grid")]
    Tiling,
    /// The grid does not fit the lattice dimension.
    #[error("a grid of {0:?} cells does not fit a {1}-dimensional lattice")]
    Dimension([usize; 3], usize),
    /// An operator reads beyond the halo.
    #[error("operator reads offset {0:?}, beyond the halo of {OVERLAP} cells")]
    Reach([i32; 3]),
    /// Too many distinct boundary dynamics.
    #[error("more than {} registered dynamics", u16::MAX - CUSTOM)]
    TooManyDynamics,
}

/// One value to copy into a halo before streaming: population, target and source.
#[derive(Clone, Copy)]
struct Pull {
    pop: u8,
    target: u32,
    block: u32,
    source: u32,
}

/// One whole cell to copy into a halo before an operator level.
#[derive(Clone, Copy)]
struct PullCell {
    target: usize,
    block: usize,
    source: usize,
}

#[derive(Default)]
struct Plan {
    /// Per block: values needed for streaming.
    stream: Vec<Vec<Pull>>,
    /// Per block: halo values that stream into the core from outside the domain.
    vacuum: Vec<Vec<(u8, u32)>>,
    /// Per operator level and block: cells read by the operators.
    levels: BTreeMap<u8, Vec<Vec<PullCell>>>,
}

/// A lattice of blocks with one bulk collision operator.
///
/// Upstream: src/core/superLattice.h @ 11b5b76e
pub struct SuperLattice<R: Float, D: NavierStokes> {
    spec: LatticeSpec,
    blocks: Vec<Block<R, D>>,
    /// Block of every global cell; `u32::MAX` where the grid holds none.
    owner: Vec<u32>,
    bulk: Box<dyn BulkKernel<R, D>>,
    table: Table<R, D>,
    plan: Option<Plan>,
    /// Collision parameters.
    pub params: Params<R>,
    /// Evaluation order of order-dependent operations.
    pub order: Order,
    /// Version of the bulk kernel and the instruction set that runs it.
    pub backend: Backend,
    statistics: Statistics,
    steps: u64,
}

impl<R: Float, D: NavierStokes> SuperLattice<R, D> {
    /// A lattice at rest. Its bulk cells will collide with `K`; no cell has dynamics yet.
    pub fn new<K>(_bulk: K, spec: LatticeSpec, params: Params<R>) -> Result<Self, LatticeError>
    where
        R: SimdFloat,
        K: Collision<R> + Kernels<D>,
    {
        if (D::D == 2 && spec.size[2] != 1) || spec.size.contains(&0) {
            return Err(LatticeError::Dimension(spec.size, D::D));
        }
        let mut owner = vec![u32::MAX; spec.cells()];
        let mut blocks = Vec::new();
        for (b, &s) in spec.blocks.iter().enumerate() {
            let layout = Layout::new(s, D::D, OVERLAP);
            for r in layout.positions(false) {
                let inside = (0..3).all(|d| r[d] >= 0 && r[d] < spec.size[d] as i32);
                if !inside || owner[spec.index(r)] != u32::MAX {
                    return Err(LatticeError::Tiling);
                }
                owner[spec.index(r)] = b as u32;
            }
            blocks.push(Block::new(layout));
        }
        Ok(Self {
            spec,
            blocks,
            owner,
            bulk: Box::new(Kernel::<K>(PhantomData)),
            table: Vec::new(),
            plan: None,
            params,
            order: Order::default(),
            backend: Backend::default(),
            statistics: Statistics::default(),
            steps: 0,
        })
    }

    /// The grid.
    pub fn spec(&self) -> &LatticeSpec {
        &self.spec
    }
    /// Number of completed steps.
    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// Statistics of the last step that collected them.
    pub fn statistics(&self) -> Statistics {
        self.statistics
    }

    /// Register dynamics for later use in [`set_dynamics`](Self::set_dynamics).
    pub fn register(
        &mut self,
        dynamics: Arc<dyn CellDynamics<R, D>>,
    ) -> Result<DynamicsId, LatticeError> {
        let id = u16::try_from(self.table.len() + usize::from(CUSTOM))
            .map_err(|_| LatticeError::TooManyDynamics)?;
        self.table.push(dynamics);
        Ok(DynamicsId(id))
    }

    /// Visit every cell of every block, halo included, that maps to a cell of the domain.
    fn for_all(&mut self, mut f: impl FnMut(&mut Block<R, D>, usize, [i32; 3])) {
        for b in &mut self.blocks {
            for r in b.layout.positions(true) {
                if let (Some(cell), Some(g)) = (b.layout.index(r), self.spec.wrap(r)) {
                    f(b, cell, g);
                }
            }
        }
    }

    /// Choose the dynamics of cells; `None` keeps the present choice.
    pub fn set_dynamics(&mut self, f: impl Fn([i32; 3]) -> Option<DynamicsId>) {
        self.plan = None;
        self.for_all(|b, cell, r| {
            if let Some(id) = f(r) {
                b.kind[cell] = id.0;
            }
        });
    }

    /// Run an operator on the given cells after every streaming step.
    pub fn add_operator(
        &mut self,
        op: Arc<dyn PostStreamOperator<R, D>>,
        cells: &[[i32; 3]],
    ) -> Result<(), LatticeError> {
        let far = |o: &[i32; 3]| o.iter().any(|c| c.unsigned_abs() as usize > OVERLAP);
        if let Some(o) = op.reads().into_iter().find(far) {
            return Err(LatticeError::Reach(o));
        }
        self.plan = None;
        for b in &mut self.blocks {
            let own = cells.iter().filter(|&&r| b.layout.is_core(r));
            let mut own: Vec<usize> = own.filter_map(|&r| b.layout.index(r)).collect();
            own.sort_unstable();
            if !own.is_empty() {
                b.operators.push(Placed {
                    op: op.clone(),
                    cells: own,
                });
                b.operators.sort_by_key(|o| (o.op.level(), o.op.rank()));
            }
        }
        Ok(())
    }

    /// Prescribe the velocity of boundary cells in lattice units.
    pub fn define_velocity(&mut self, f: impl Fn([i32; 3]) -> Option<[R; 3]>) {
        self.for_all(|b, cell, r| {
            if let Some(u) = f(r) {
                b.velocity.resize(b.kind.len(), [R::zero(); 3]);
                b.velocity[cell] = u;
            }
        });
    }

    /// Prescribe the density of boundary cells in lattice units.
    pub fn define_density(&mut self, f: impl Fn([i32; 3]) -> Option<R>) {
        self.for_all(|b, cell, r| {
            if let Some(rho) = f(r) {
                b.density.resize(b.kind.len(), R::one());
                b.density[cell] = rho;
            }
        });
    }

    /// Set the body force per unit mass in lattice units.
    pub fn define_force(&mut self, f: impl Fn([i32; 3]) -> [R; 3]) {
        self.for_all(|b, cell, r| {
            for (axis, v) in b.force.iter_mut().zip(f(r)).take(D::D) {
                axis.resize(b.kind.len(), R::zero());
                axis[cell] = v;
            }
        });
    }

    /// Set all populations to the equilibrium for the given density and velocity. Cells
    /// without dynamics keep zero populations.
    pub fn define_equilibrium(&mut self, f: impl Fn([i32; 3]) -> (R, [R; 3])) {
        self.for_all(|b, cell, r| {
            if b.kind[cell] != NONE {
                let (rho, u) = f(r);
                b.set_pops(cell, &second_order_all::<R, D>(rho, &u));
            }
        });
    }

    /// Apply the post-stream operators to the initial state. Call it once, after dynamics,
    /// boundary values and populations are defined.
    ///
    /// Upstream: BlockLattice::initialize in src/core/blockLattice.hh @ 11b5b76e
    pub fn initialize(&mut self) {
        let plan = match self.plan.take() {
            Some(p) => p,
            None => self.build_plan(),
        };
        self.post_stream(&plan);
        self.plan = Some(plan);
    }

    fn locate(&self, r: [i32; 3]) -> Option<(usize, usize)> {
        let g = self.spec.wrap(r)?;
        let b = self.owner[self.spec.index(g)] as usize;
        Some((b, self.blocks.get(b)?.layout.index(g)?))
    }

    /// Populations of a cell as deviations `f − t`; `None` outside the domain.
    pub fn populations(&self, r: [i32; 3]) -> Option<D::Pops<R>> {
        self.locate(r).map(|(b, c)| self.blocks[b].pops(c))
    }

    /// One population of a cell; `None` outside the domain.
    pub fn population(&self, r: [i32; 3], i: usize) -> Option<R> {
        self.locate(r)
            .map(|(b, c)| self.blocks[b].columns[i].get(c))
    }

    /// Overwrite the populations of a cell; no effect outside the domain.
    pub fn set_populations(&mut self, r: [i32; 3], pops: &D::Pops<R>) {
        if let Some((b, c)) = self.locate(r) {
            self.blocks[b].set_pops(c, pops);
        }
    }

    /// A cell with its prescribed fields; `None` outside the domain.
    pub fn cell(&self, r: [i32; 3]) -> Option<LocalCell<R, D>> {
        self.locate(r).map(|(b, c)| self.blocks[b].local(c))
    }

    /// Density and velocity in lattice units, as defined by the dynamics of the cell. Cells
    /// outside the domain are at rest with unit density.
    pub fn rho_u(&self, r: [i32; 3]) -> (R, [R; 3]) {
        match self.locate(r) {
            Some((b, c)) => self.blocks[b].rho_u(c, &*self.bulk, &self.table),
            None => (R::one(), [R::zero(); 3]),
        }
    }

    /// Non-equilibrium stress of a bulk cell in lattice units: `xx, xy, (xz), yy, (yz, zz)`.
    pub fn stress(&self, r: [i32; 3]) -> [R; 6] {
        match self.locate(r) {
            Some((b, c)) => self.bulk.stress(&self.blocks[b].local(c)),
            None => [R::zero(); 6],
        }
    }

    /// Restore the step counter and the statistics that the next step depends on.
    pub fn restore(&mut self, steps: u64, statistics: Statistics) {
        self.steps = steps;
        self.statistics = statistics;
    }

    fn build_plan(&mut self) -> Plan {
        let mut plan = Plan::default();
        for b in &mut self.blocks {
            b.schedule();
        }
        for b in &self.blocks {
            let (mut pulls, mut vacuum) = (Vec::new(), Vec::new());
            for r in b.layout.positions(true).filter(|&r| !b.layout.is_core(r)) {
                let Some(target) = b.layout.index(r) else {
                    continue;
                };
                let source = self.locate(r);
                for (i, c) in D::C.iter().enumerate() {
                    let to = std::array::from_fn(|d| r[d] + i32::from(c[d]));
                    if !b.layout.is_core(to) {
                        continue;
                    }
                    match source {
                        Some((block, cell)) => pulls.push(Pull {
                            pop: i as u8,
                            target: target as u32,
                            block: block as u32,
                            source: cell as u32,
                        }),
                        None => vacuum.push((i as u8, target as u32)),
                    }
                }
            }
            plan.stream.push(pulls);
            plan.vacuum.push(vacuum);
        }
        let levels: BTreeSet<u8> = self
            .blocks
            .iter()
            .flat_map(|b| b.operators.iter().map(|o| o.op.level()))
            .collect();
        for level in levels {
            let per_block = self.blocks.iter().map(|b| {
                let mut cells = BTreeMap::new();
                // only halo cells need a copy; they are found by their global position
                let core: BTreeSet<usize> = b
                    .layout
                    .positions(false)
                    .filter_map(|r| b.layout.index(r))
                    .collect();
                let mut wanted = BTreeSet::new();
                for o in b.operators.iter().filter(|o| o.op.level() == level) {
                    let reads: Vec<isize> =
                        o.op.reads().iter().map(|&c| b.layout.distance(c)).collect();
                    for &cell in &o.cells {
                        wanted.extend(reads.iter().map(|d| (cell as isize + d) as usize));
                    }
                }
                wanted.retain(|c| !core.contains(c));
                if !wanted.is_empty() {
                    for r in b.layout.positions(true) {
                        if let (Some(target), Some((block, source))) =
                            (b.layout.index(r), self.locate(r))
                            && wanted.contains(&target)
                        {
                            cells.insert(
                                target,
                                PullCell {
                                    target,
                                    block,
                                    source,
                                },
                            );
                        }
                    }
                }
                cells.into_values().collect()
            });
            plan.levels.insert(level, per_block.collect());
        }
        plan
    }

    /// Advance one step without collecting statistics, unless the model needs them.
    pub fn step(&mut self) {
        self.advance(self.bulk.needs_average_rho());
    }

    /// Advance one step and collect statistics.
    pub fn step_with_statistics(&mut self) {
        self.advance(true);
    }

    fn advance(&mut self, statistics: bool) {
        let plan = match self.plan.take() {
            Some(p) => p,
            None => self.build_plan(),
        };
        if self.bulk.needs_average_rho() {
            self.params.average_rho = R::from_f64(self.statistics.average_rho);
        }
        let (params, bulk, table) = (self.params, &*self.bulk, &self.table);
        let backend = self.backend;

        self.blocks
            .par_iter_mut()
            .for_each(|b| b.collide(backend, &params, bulk, table, statistics));

        let blocks = &self.blocks;
        let halos: Vec<Vec<R>> = plan
            .stream
            .par_iter()
            .map(|pulls| {
                let read = |p: &Pull| {
                    blocks[p.block as usize].columns[usize::from(p.pop)].get(p.source as usize)
                };
                pulls.iter().map(read).collect()
            })
            .collect();
        self.blocks.par_iter_mut().enumerate().for_each(|(k, b)| {
            for (p, &v) in plan.stream[k].iter().zip(&halos[k]) {
                b.columns[usize::from(p.pop)].set(p.target as usize, v);
            }
            for &(pop, cell) in &plan.vacuum[k] {
                b.columns[usize::from(pop)].set(cell as usize, R::zero());
            }
            b.stream();
        });

        self.post_stream(&plan);
        if statistics {
            self.statistics = self.reduce();
        }
        self.plan = Some(plan);
        self.steps += 1;
    }

    /// Run the operators level by level, with an exchange of whole cells before each level.
    fn post_stream(&mut self, plan: &Plan) {
        let (params, bulk, table, order) = (self.params, &*self.bulk, &self.table, self.order);
        for (&level, cells) in &plan.levels {
            let blocks = &self.blocks;
            let halos: Vec<Vec<D::Pops<R>>> = cells
                .par_iter()
                .map(|c| c.iter().map(|p| blocks[p.block].pops(p.source)).collect())
                .collect();
            self.blocks.par_iter_mut().enumerate().for_each(|(k, b)| {
                for (p, v) in cells[k].iter().zip(&halos[k]) {
                    b.set_pops(p.target, v);
                }
                b.apply_operators(level, order, &params, bulk, table);
            });
        }
    }

    fn reduce(&self) -> Statistics {
        match self.order {
            Order::Upstream => Statistics::upstream(self.blocks.iter().map(Block::statistics)),
            Order::Deterministic => {
                let mut rho = vec![SKIP; self.spec.cells()];
                let mut u_sqr = vec![0.0; self.spec.cells()];
                for b in &self.blocks {
                    for (k, r) in b.layout.positions(false).enumerate() {
                        let g = self.spec.index(r);
                        rho[g] = b.rho[k];
                        u_sqr[g] = b.u_sqr[k];
                    }
                }
                Statistics::deterministic(&mut rho, &mut u_sqr)
            }
        }
    }
}
