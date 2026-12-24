// SPDX-License-Identifier: GPL-3.0-or-later
//! The lattice as a whole.

use crate::block::{BOUNCE_BACK, BULK, Block, CUSTOM, NONE, Placed, Table};
use crate::layout::Layout;
use crate::statistics::SKIP;
use crate::{CellDynamics, LatticeSpec, Order, PostStreamOperator, Statistics};
use olb_cell::{LocalCell, Params};
use olb_comm::{Communicator, Solo};
use olb_core::Float;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_dynamics::Collision;
use olb_dynamics::equilibrium::second_order_all;
use olb_kernels::Kernels;
use olb_platform_simd::{Backend, BulkKernel, SimdFloat, vectorised};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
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
    /// Every block needs a process that exists.
    #[error("the blocks are not distributed over the processes")]
    Distribution,
    /// A model that sees the whole grid at once.
    #[error("this model works in one process only")]
    Processes,
    /// Too many distinct boundary dynamics.
    #[error("more than {} registered dynamics", u16::MAX - CUSTOM)]
    TooManyDynamics,
    /// A model does not exist for a lattice.
    #[error("{0} does not exist on {1}")]
    Unsupported(&'static str, &'static str),
}

/// Values of one population with equal distances from each other: a row of a face, for
/// example. In a halo, `target` counts its cells, and `source` those of a local block or the
/// places in the message of the process that holds the block. In a message, `source` alone
/// counts.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    pop: u8,
    block: u32,
    len: u32,
    target: u32,
    source: u32,
    /// Distances between two targets and between two sources, which wrap around.
    step: [u32; 2],
}

impl Run {
    /// Append one value to a list of runs, to the last one if it fits.
    fn push(list: &mut Vec<Self>, pop: u8, block: u32, [target, source]: [u32; 2]) {
        if let Some(r) = list.last_mut()
            && (r.pop, r.block) == (pop, block)
        {
            let step = [target.wrapping_sub(r.target), source.wrapping_sub(r.source)];
            if r.len == 1 {
                (r.step, r.len) = (step, 2);
                return;
            }
            if step == r.step.map(|s| s.wrapping_mul(r.len)) {
                r.len += 1;
                return;
            }
        }
        list.push(Self {
            pop,
            block,
            len: 1,
            target,
            source,
            step: [0; 2],
        });
    }
    fn places(&self, first: u32, step: u32) -> impl Iterator<Item = usize> + use<> {
        (0..self.len).map(move |k| first.wrapping_add(step.wrapping_mul(k)) as usize)
    }
    fn targets(&self) -> impl Iterator<Item = usize> + use<> {
        self.places(self.target, self.step[0])
    }
    fn sources(&self) -> impl Iterator<Item = usize> + use<> {
        self.places(self.source, self.step[1])
    }
}

/// One whole cell to copy into a halo. The source is as in [`Run`].
#[derive(Clone, Copy)]
struct PullCell {
    target: usize,
    block: usize,
    source: usize,
}

/// What goes from one process to another. Every process builds the lists of all others, in
/// the same order; so both ends of a message agree on it without a word.
struct Traffic<T> {
    /// Per peer: what to send.
    send: Vec<Vec<T>>,
    /// Per peer: how many items arrive.
    receive: Vec<usize>,
}

impl<T> Traffic<T> {
    fn new(size: usize) -> Self {
        Self {
            send: (0..size).map(|_| Vec::new()).collect(),
            receive: vec![0; size],
        }
    }
    /// Place of the next item from a peer in its message.
    fn arrive(&mut self, peer: usize) -> usize {
        self.receive[peer] += 1;
        self.receive[peer] - 1
    }
}

/// Copies of whole halo cells, per block.
struct CellPlan {
    pulls: Vec<Vec<PullCell>>,
    traffic: Traffic<(usize, usize)>,
}

struct Plan<R> {
    /// Per block: values needed for streaming.
    stream: Vec<Vec<Run>>,
    /// Per block: these values on their way. Kept, so that they are allocated once.
    halos: Vec<Vec<R>>,
    /// Values for other processes. Here `receive` counts values, not runs.
    traffic: Traffic<Run>,
    /// Per block: halo values that stream into the core from outside the domain.
    vacuum: Vec<Vec<(u8, u32)>>,
    /// Per operator level: cells read by the operators.
    levels: BTreeMap<u8, CellPlan>,
}

/// A lattice of blocks with one bulk collision operator.
///
/// Upstream: src/core/superLattice.h @ 11b5b76e
pub struct SuperLattice<R: Float, D: Descriptor> {
    spec: LatticeSpec,
    blocks: Vec<Block<R, D>>,
    /// Block of every global cell; `u32::MAX` where the grid holds none.
    owner: Vec<u32>,
    bulk: Box<dyn BulkKernel<R, D>>,
    table: Table<R, D>,
    comm: Arc<dyn Communicator>,
    /// Process that holds a block.
    rank_of: Vec<usize>,
    plan: Option<Plan<R>>,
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
    ///
    /// The kernels of `K` are compiled where this is called. Use
    /// [`with_kernel`](Self::with_kernel) for the models of
    /// [`BulkKernels`](olb_platform_simd::BulkKernels).
    pub fn new<K>(bulk: K, spec: LatticeSpec, params: Params<R>) -> Result<Self, LatticeError>
    where
        R: SimdFloat,
        K: Collision<R> + Kernels<D>,
    {
        Self::with_kernel(vectorised(bulk), spec, params)
    }

    /// Set all populations to the equilibrium for the given density and velocity. Cells
    /// without dynamics keep zero populations.
    pub fn define_equilibrium(&mut self, f: impl Fn([i32; 3]) -> (R, [R; 3])) {
        self.define_populations(|r| {
            let (rho, u) = f(r);
            second_order_all::<R, D>(rho, &u)
        });
    }
}

impl<R: Float, D: Descriptor> SuperLattice<R, D> {
    /// A lattice at rest whose bulk cells collide with `bulk`; no cell has dynamics yet.
    pub fn with_kernel(
        bulk: Box<dyn BulkKernel<R, D>>,
        spec: LatticeSpec,
        params: Params<R>,
    ) -> Result<Self, LatticeError> {
        let rank_of = vec![0; spec.blocks.len()];
        Self::distributed(bulk, spec, params, Arc::new(Solo), rank_of)
    }

    /// A lattice whose blocks belong to several processes. `rank_of` names the process of
    /// every block. All processes must make the same calls with the same arguments; each
    /// one stores only its own blocks. The flow does not depend on the distribution.
    pub fn distributed(
        bulk: Box<dyn BulkKernel<R, D>>,
        spec: LatticeSpec,
        params: Params<R>,
        comm: Arc<dyn Communicator>,
        rank_of: Vec<usize>,
    ) -> Result<Self, LatticeError> {
        if rank_of.len() != spec.blocks.len() || rank_of.iter().any(|&r| r >= comm.size()) {
            return Err(LatticeError::Distribution);
        }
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
            if rank_of[b] != comm.rank() {
                blocks.push(Block::remote(layout));
                continue;
            }
            let mut block = Block::new(layout);
            if bulk.local_omega() {
                block.omega = vec![params.omega; block.kind.len()];
            }
            blocks.push(block);
        }
        Ok(Self {
            spec,
            blocks,
            owner,
            bulk,
            table: Vec::new(),
            comm,
            rank_of,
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
        for b in self.blocks.iter_mut().filter(|b| b.is_local()) {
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

    /// Body force per unit mass on a cell; zero where none is defined.
    pub fn force_at(&self, r: [i32; 3]) -> [R; 3] {
        let zero = [R::zero(); 3];
        self.locate(r).map_or(zero, |(b, c)| {
            let force = &self.blocks[b].force;
            std::array::from_fn(|d| force[d].get(c).copied().unwrap_or(R::zero()))
        })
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

    /// Set all populations. Cells without dynamics keep zero populations.
    pub fn define_populations(&mut self, f: impl Fn([i32; 3]) -> D::Pops<R>) {
        self.for_all(|b, cell, r| {
            if b.kind[cell] != NONE {
                b.set_pops(cell, &f(r));
            }
        });
    }

    /// Relaxation frequency of a cell; `None` if the model uses the same one everywhere or
    /// outside the domain.
    pub fn omega(&self, r: [i32; 3]) -> Option<R> {
        self.locate(r)
            .and_then(|(b, c)| self.blocks[b].omega.get(c).copied())
    }

    /// Restore the relaxation frequency of a cell of a model that changes it.
    pub fn set_omega(&mut self, r: [i32; 3], omega: R) {
        if let Some((b, c)) = self.locate(r)
            && let Some(v) = self.blocks[b].omega.get_mut(c)
        {
            *v = omega;
        }
    }

    /// Does the model change the relaxation frequency from cell to cell?
    pub fn has_local_omega(&self) -> bool {
        self.bulk.local_omega()
    }

    /// Apply the post-stream operators to the initial state. Call it once, after dynamics,
    /// boundary values and populations are defined.
    ///
    /// Upstream: BlockLattice::initialize in src/core/blockLattice.hh @ 11b5b76e
    pub fn initialize(&mut self) {
        // operators that do not act on the initial state step aside
        let mut held = Vec::new();
        for b in &mut self.blocks {
            let (stay, wait) =
                (std::mem::take(&mut b.operators).into_iter()).partition(|o| o.op.at_start());
            b.operators = stay;
            held.push(wait);
        }
        let waiting = held.iter().any(|w: &Vec<_>| !w.is_empty());
        if waiting {
            self.plan = None;
        }
        let plan = match self.plan.take() {
            Some(p) => p,
            None => self.build_plan(),
        };
        self.post_stream(&plan);
        if !waiting {
            self.plan = Some(plan);
            return;
        }
        for (b, wait) in self.blocks.iter_mut().zip(held) {
            b.operators.extend(wait);
            b.operators.sort_by_key(|o| (o.op.level(), o.op.rank()));
        }
    }

    /// Block and cell of a position, wherever the block is stored.
    fn place(&self, r: [i32; 3]) -> Option<(usize, usize)> {
        let g = self.spec.wrap(r)?;
        let b = self.owner[self.spec.index(g)] as usize;
        Some((b, self.blocks.get(b)?.layout.index(g)?))
    }

    /// The same for cells of this process only.
    fn locate(&self, r: [i32; 3]) -> Option<(usize, usize)> {
        self.place(r).filter(|&(b, _)| self.blocks[b].is_local())
    }

    /// The same for functions that would otherwise answer with a value for a cell that they
    /// cannot see.
    fn locate_or_panic(&self, r: [i32; 3]) -> Option<(usize, usize)> {
        let place = self.place(r);
        let here = place.is_none_or(|(b, _)| self.blocks[b].is_local());
        assert!(
            here,
            "cell {r:?} belongs to another process; gather instead"
        );
        place
    }

    /// The processes that share the lattice.
    pub fn communicator(&self) -> &dyn Communicator {
        &*self.comm
    }

    /// Populations of a cell as deviations `f − t`; `None` outside the domain and, as for all
    /// other functions that read a cell, on processes that do not hold it.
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
    ///
    /// # Panics
    /// If another process holds the cell. See [`gather_rho_u`](Self::gather_rho_u).
    pub fn rho_u(&self, r: [i32; 3]) -> (R, [R; 3]) {
        match self.locate_or_panic(r) {
            Some((b, c)) => self.blocks[b].rho_u(c, &*self.bulk, &self.table),
            None => (R::one(), [R::zero(); 3]),
        }
    }

    /// Non-equilibrium stress of a bulk cell in lattice units: `xx, xy, (xz), yy, (yz, zz)`.
    ///
    /// # Panics
    /// If another process holds the cell.
    pub fn stress(&self, r: [i32; 3]) -> [R; 6] {
        match self.locate_or_panic(r) {
            Some((b, c)) => self.bulk.stress(&self.blocks[b].local(c)),
            None => [R::zero(); 6],
        }
    }

    /// Restore the step counter and the statistics that the next step depends on.
    pub fn restore(&mut self, steps: u64, statistics: Statistics) {
        self.steps = steps;
        self.statistics = statistics;
    }

    fn build_plan(&mut self) -> Plan<R> {
        let (me, size) = (self.comm.rank(), self.comm.size());
        let mut plan = Plan {
            halos: vec![Vec::new(); self.blocks.len()],
            stream: Vec::new(),
            traffic: Traffic::new(size),
            vacuum: Vec::new(),
            levels: BTreeMap::new(),
        };
        for b in self.blocks.iter_mut().filter(|b| b.is_local()) {
            b.schedule();
        }
        for (k, b) in self.blocks.iter().enumerate() {
            let (mut pulls, mut vacuum) = (Vec::new(), Vec::new());
            let halo = b.layout.positions(true).filter(|&r| !b.layout.is_core(r));
            let halo: Vec<_> = halo
                .filter_map(|r| Some((r, b.layout.index(r)?, self.place(r))))
                .collect();
            // one population after the other, so that rows of cells become runs
            for (i, c) in D::C.iter().enumerate() {
                for &(r, target, source) in &halo {
                    let to = std::array::from_fn(|d| r[d] + i32::from(c[d]));
                    if !b.layout.is_core(to) {
                        continue;
                    }
                    let (pop, target) = (i as u8, target as u32);
                    let Some((block, cell)) = source else {
                        vacuum.push((pop, target));
                        continue;
                    };
                    let (to, from) = (self.rank_of[k], self.rank_of[block]);
                    if to == me {
                        let source = if from == me {
                            cell
                        } else {
                            plan.traffic.arrive(from)
                        };
                        let places = [target, source as u32];
                        Run::push(&mut pulls, pop, block as u32, places);
                    } else if from == me {
                        let places = [0, cell as u32];
                        Run::push(&mut plan.traffic.send[to], pop, block as u32, places);
                    }
                }
            }
            plan.stream.push(pulls);
            plan.vacuum.push(vacuum);
        }
        let operators = self.blocks.iter().flat_map(|b| &b.operators);
        let levels: BTreeSet<u8> = operators.map(|o| o.op.level()).collect();
        for level in levels {
            let cells = self.plan_cells(|b| {
                let mut wanted = BTreeSet::new();
                for o in b.operators.iter().filter(|o| o.op.level() == level) {
                    let reads: Vec<isize> =
                        o.op.reads().iter().map(|&c| b.layout.distance(c)).collect();
                    for &cell in &o.cells {
                        wanted.extend(reads.iter().map(|d| (cell as isize + d) as usize));
                    }
                }
                Some(wanted)
            });
            plan.levels.insert(level, cells);
        }
        plan
    }

    /// How to fill halo cells: the wanted ones, or all if the choice is `None`.
    fn plan_cells(&self, wanted: impl Fn(&Block<R, D>) -> Option<BTreeSet<usize>>) -> CellPlan {
        let me = self.comm.rank();
        let mut plan = CellPlan {
            pulls: Vec::new(),
            traffic: Traffic::new(self.comm.size()),
        };
        for (k, b) in self.blocks.iter().enumerate() {
            let wanted = wanted(b);
            let mut pulls = Vec::new();
            let none = wanted.as_ref().is_some_and(BTreeSet::is_empty);
            // only halo cells need a copy; they are found by their global position
            let halo = b.layout.positions(true).filter(|&r| !b.layout.is_core(r));
            for r in halo.filter(|_| !none) {
                let Some(target) = b.layout.index(r) else {
                    continue;
                };
                if wanted.as_ref().is_some_and(|w| !w.contains(&target)) {
                    continue;
                }
                let Some((block, cell)) = self.place(r) else {
                    continue;
                };
                let (to, from) = (self.rank_of[k], self.rank_of[block]);
                if to == me {
                    let source = if from == me {
                        cell
                    } else {
                        plan.traffic.arrive(from)
                    };
                    pulls.push(PullCell {
                        target,
                        block,
                        source,
                    });
                } else if from == me {
                    plan.traffic.send[to].push((block, cell));
                }
            }
            plan.pulls.push(pulls);
        }
        plan
    }

    /// Exchange `width` numbers per item with the other processes. The result holds one list
    /// per process.
    fn swap<T>(
        &self,
        traffic: &Traffic<T>,
        width: usize,
        read: impl Fn(&T, &mut Vec<u8>),
    ) -> Vec<Vec<R>> {
        let size = self.comm.size();
        if size == 1 {
            return vec![Vec::new()];
        }
        let filled = traffic.send.iter().enumerate();
        let send = filled.filter(|(_, items)| !items.is_empty());
        let send = send.map(|(peer, items)| {
            // about as much goes to a neighbour as comes from there
            let expected = traffic.receive[peer].max(items.len());
            let mut bytes = Vec::with_capacity(expected * width * R::BYTES);
            items.iter().for_each(|i| read(i, &mut bytes));
            (peer, bytes)
        });
        let from: Vec<(usize, usize)> = (traffic.receive.iter().enumerate())
            .filter(|&(_, &n)| n > 0)
            .map(|(peer, n)| (peer, n * width * R::BYTES))
            .collect();
        let got = self.comm.exchange(send.collect(), &from);
        let mut out = vec![Vec::new(); size];
        for (&(peer, _), bytes) in from.iter().zip(got) {
            out[peer] = numbers(&bytes);
        }
        out
    }

    /// Advance one step without collecting statistics, unless the model needs them.
    pub fn step(&mut self) {
        self.advance(self.bulk.needs_average_rho());
    }

    /// Does the next step need the average density of this one?
    pub(crate) fn needs_statistics(&self) -> bool {
        self.bulk.needs_average_rho()
    }

    /// Dynamics of a cell; `None` where there are none, outside the domain, and for cells of
    /// other processes.
    pub fn dynamics_at(&self, r: [i32; 3]) -> Option<DynamicsId> {
        let (b, c) = self.locate(r)?;
        let kind = self.blocks[b].kind[c];
        (kind != NONE).then_some(DynamicsId(kind))
    }

    /// Advance one step and collect statistics.
    pub fn step_with_statistics(&mut self) {
        self.advance(true);
    }

    fn advance(&mut self, statistics: bool) {
        self.collide(statistics);
        self.stream(statistics);
    }

    /// First half of a step.
    pub(crate) fn collide(&mut self, statistics: bool) {
        if self.plan.is_none() {
            self.plan = Some(self.build_plan());
        }
        if self.bulk.needs_average_rho() {
            self.params.average_rho = R::from_f64(self.statistics.average_rho);
        }
        let (params, bulk, table) = (self.params, &*self.bulk, &self.table);
        let backend = self.backend;

        self.blocks
            .par_iter_mut()
            .filter(|b| b.is_local())
            .for_each(|b| b.collide(backend, &params, bulk, table, statistics));
    }

    /// Second half of a step: exchange, streaming and the operators after it.
    pub(crate) fn stream(&mut self, statistics: bool) {
        let mut plan = match self.plan.take() {
            Some(p) => p,
            None => self.build_plan(),
        };
        let incoming = self.swap(&plan.traffic, 1, |run, out| {
            let column = &self.blocks[run.block as usize].columns[usize::from(run.pop)];
            // a slice of known length: pushing number by number would check it every time
            let start = out.len();
            out.resize(start + run.len as usize * R::BYTES, 0);
            let places = out[start..].chunks_exact_mut(R::BYTES);
            for (place, cell) in places.zip(run.sources()) {
                column.get(cell).put_le(place);
            }
        });
        let (blocks, rank_of) = (&self.blocks, &self.rank_of);
        let filled = plan.stream.par_iter().zip(&mut plan.halos);
        filled.for_each(|(runs, halo)| {
            halo.clear();
            for run in runs {
                let block = run.block as usize;
                if blocks[block].is_local() {
                    let column = &blocks[block].columns[usize::from(run.pop)];
                    halo.extend(run.sources().map(|k| column.get(k)));
                } else {
                    let message = &incoming[rank_of[block]];
                    halo.extend(run.sources().map(|k| message[k]));
                }
            }
        });
        let halos = &plan.halos;
        let blocks = self.blocks.par_iter_mut().enumerate();
        blocks.filter(|(_, b)| b.is_local()).for_each(|(k, b)| {
            let mut values = halos[k].iter();
            for run in &plan.stream[k] {
                let column = &mut b.columns[usize::from(run.pop)];
                for (cell, &v) in run.targets().zip(&mut values) {
                    column.set(cell, v);
                }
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
    fn post_stream(&mut self, plan: &Plan<R>) {
        for (&level, cells) in &plan.levels {
            let incoming = self.swap(&cells.traffic, D::Q, |&(block, cell), out| {
                let pops = self.blocks[block].pops(cell);
                pops.as_ref().iter().for_each(|v| v.write_le(out));
            });
            let (blocks, rank_of) = (&self.blocks, &self.rank_of);
            let read = |p: &PullCell| {
                if blocks[p.block].is_local() {
                    blocks[p.block].pops(p.source)
                } else {
                    let message = &incoming[rank_of[p.block]];
                    D::pops(|i| message[p.source * D::Q + i])
                }
            };
            let halos: Vec<Vec<D::Pops<R>>> = (cells.pulls.par_iter())
                .map(|c| c.iter().map(read).collect())
                .collect();
            let (params, bulk, table, order) = (self.params, &*self.bulk, &self.table, self.order);
            let blocks = self.blocks.par_iter_mut().enumerate();
            blocks.filter(|(_, b)| b.is_local()).for_each(|(k, b)| {
                for (p, v) in cells.pulls[k].iter().zip(&halos[k]) {
                    b.set_pops(p.target, v);
                }
                b.apply_operators(level, order, &params, bulk, table);
            });
        }
    }

    /// Copy the prescribed fields of core cells into the halos that show them.
    fn exchange_fields(&mut self) {
        let plan = self.plan_cells(|_| None);
        let own = |block: usize, cell: usize| {
            let l = self.blocks[block].local(cell);
            let [[a, b, c], [d, e, f]] = [l.force, l.velocity];
            [a, b, c, d, e, f]
        };
        let incoming = self.swap(&plan.traffic, 6, |&(block, cell), out| {
            own(block, cell).iter().for_each(|v| v.write_le(out));
        });
        let read = |p: &PullCell| -> [R; 6] {
            if self.blocks[p.block].is_local() {
                own(p.block, p.source)
            } else {
                let message = &incoming[self.rank_of[p.block]];
                std::array::from_fn(|i| message[6 * p.source + i])
            }
        };
        let halos: Vec<Vec<[R; 6]>> = (plan.pulls.iter())
            .map(|c| c.iter().map(read).collect())
            .collect();
        for ((b, pulls), values) in self.blocks.iter_mut().zip(&plan.pulls).zip(halos) {
            for (p, v) in pulls.iter().zip(values) {
                for (axis, f) in b.force.iter_mut().zip(v) {
                    if let Some(t) = axis.get_mut(p.target) {
                        *t = f;
                    }
                }
                if let Some(t) = b.velocity.get_mut(p.target) {
                    *t = [v[3], v[4], v[5]];
                }
            }
        }
    }

    /// Collect `width` numbers per cell on process 0, in global cell order; `rest` where no
    /// cell is stored. The other processes get `None`.
    fn gather(
        &self,
        rest: &[R],
        read: impl Fn(&Block<R, D>, usize, &mut Vec<u8>),
    ) -> Option<Vec<R>> {
        let (me, width) = (self.comm.rank(), rest.len());
        let bytes = |rank: usize| {
            let mut out = Vec::new();
            for (b, _) in (self.blocks.iter().zip(&self.rank_of)).filter(|(_, r)| **r == rank) {
                for cell in b.layout.positions(false).filter_map(|r| b.layout.index(r)) {
                    read(b, cell, &mut out);
                }
            }
            out
        };
        if me != 0 {
            self.comm.exchange(vec![(0, bytes(me))], &[]);
            return None;
        }
        let cells = |rank: usize| -> usize {
            let blocks = self.spec.blocks.iter().zip(&self.rank_of);
            let own = blocks.filter(|(_, r)| **r == rank);
            own.map(|(b, _)| b.size.iter().product::<usize>()).sum()
        };
        let from: Vec<(usize, usize)> = (1..self.comm.size())
            .map(|p| (p, cells(p) * width * R::BYTES))
            .collect();
        let mut parts = vec![bytes(0)];
        parts.extend(self.comm.exchange(Vec::new(), &from));
        let mut parts: Vec<_> = (parts.iter())
            .map(|p| numbers::<R>(p).into_iter())
            .collect();
        let mut all: Vec<R> = Vec::with_capacity(self.spec.cells() * width);
        (0..self.spec.cells()).for_each(|_| all.extend(rest));
        for (b, &rank) in self.blocks.iter().zip(&self.rank_of) {
            for r in b.layout.positions(false) {
                let at = self.spec.index(r) * width;
                for (v, new) in all[at..at + width].iter_mut().zip(&mut parts[rank]) {
                    *v = new;
                }
            }
        }
        Some(all)
    }

    /// The populations of all cells on process 0, in global cell order; zero where no cell is
    /// stored. All processes must call it; the others get `None`.
    pub fn gather_populations(&self) -> Option<Vec<R>> {
        self.gather(&vec![R::zero(); D::Q], |b, cell, out| {
            let pops = b.pops(cell);
            pops.as_ref().iter().for_each(|v| v.write_le(out));
        })
    }

    /// The relaxation frequency of all cells on process 0, like
    /// [`gather_populations`](Self::gather_populations); zero where no cell is stored.
    pub fn gather_omega(&self) -> Option<Vec<R>> {
        self.gather(&[R::zero()], |b, cell, out| {
            b.omega
                .get(cell)
                .copied()
                .unwrap_or(R::zero())
                .write_le(out);
        })
    }

    /// Numbers that belong to cells anywhere in the grid, on every process: `width` for each
    /// position in the list. The process that holds a cell appends them; they are zero where
    /// no cell is stored. All processes must call this with the same list.
    pub fn share(
        &self,
        cells: &[[i32; 3]],
        width: usize,
        mut values: impl FnMut(usize, &mut Vec<R>),
    ) -> Vec<R> {
        let (me, size) = (self.comm.rank(), self.comm.size());
        // everybody knows who holds what; a cell that is not stored belongs to all
        let holder = |&r: &[i32; 3]| self.place(r).map(|(b, _)| self.rank_of[b]);
        let holders: Vec<Option<usize>> = cells.iter().map(holder).collect();
        let mut count = vec![0; size];
        (holders.iter().flatten()).for_each(|&p| count[p] += width);
        let mut own = Vec::with_capacity(count[me]);
        for (k, _) in holders.iter().enumerate().filter(|(_, p)| **p == Some(me)) {
            values(k, &mut own);
        }
        let others = || (0..size).filter(|&p| p != me && count[p] > 0);
        let mut bytes = Vec::new();
        let to = (0..size).filter(|&p| p != me && count[me] > 0);
        if size > 1 {
            own.iter().for_each(|v| v.write_le(&mut bytes));
        }
        let send = to.map(|p| (p, bytes.clone())).collect();
        let from: Vec<_> = others().map(|p| (p, count[p] * R::BYTES)).collect();
        let got = self.comm.exchange(send, &from);
        let mut parts: Vec<_> = (0..size).map(|_| Vec::new().into_iter()).collect();
        parts[me] = own.into_iter();
        for (p, bytes) in others().zip(got) {
            parts[p] = numbers::<R>(&bytes).into_iter();
        }
        let mut all = Vec::with_capacity(cells.len() * width);
        for p in holders {
            let end = all.len() + width;
            if let Some(p) = p {
                all.extend(parts[p].by_ref().take(width));
            }
            all.resize(end, R::zero());
        }
        all
    }

    /// Density and velocity of all cells on process 0, like
    /// [`gather_populations`](Self::gather_populations).
    pub fn gather_rho_u(&self) -> Option<Vec<(R, [R; 3])>> {
        let zero = R::zero();
        let all = self.gather(&[R::one(), zero, zero, zero], |b, cell, out| {
            let (rho, u) = b.rho_u(cell, &*self.bulk, &self.table);
            [rho, u[0], u[1], u[2]].iter().for_each(|v| v.write_le(out));
        })?;
        let (cells, _) = all.as_chunks::<4>();
        Some(
            cells
                .iter()
                .map(|&[rho, x, y, z]| (rho, [x, y, z]))
                .collect(),
        )
    }

    /// The whole lattice, for measurements. All processes must call it; process 0 gets the
    /// view, the others `None`.
    pub fn view(&self) -> Option<View<'_, R, D>> {
        if self.comm.size() == 1 {
            return Some(View {
                lattice: self,
                gathered: None,
            });
        }
        let omega = self.has_local_omega().then(|| self.gather_omega());
        let moments = self.gather_rho_u()?;
        Some(View {
            lattice: self,
            gathered: Some((moments, omega.flatten().unwrap_or_default())),
        })
    }

    /// Statistics of all blocks. Process 0 sees every cell, so the result does not depend on
    /// the distribution.
    fn reduce(&self) -> Statistics {
        let (me, size) = (self.comm.rank(), self.comm.size());
        if size == 1 {
            return self.reduce_on(&|b| (&self.blocks[b].rho, &self.blocks[b].u_sqr));
        }
        let own = |rank: usize| (0..self.blocks.len()).filter(move |&b| self.rank_of[b] == rank);
        let result = if me == 0 {
            let len = |b: usize| self.spec.blocks[b].size.iter().product::<usize>();
            let from: Vec<(usize, usize)> = (1..size)
                .map(|p| (p, own(p).map(len).sum::<usize>() * 16))
                .collect();
            let got = self.comm.exchange(Vec::new(), &from);
            let mut remote = BTreeMap::new();
            for (&(p, _), bytes) in from.iter().zip(&got) {
                let mut v = numbers::<f64>(bytes).into_iter();
                for b in own(p) {
                    let rho: Vec<f64> = v.by_ref().take(len(b)).collect();
                    let u_sqr: Vec<f64> = v.by_ref().take(len(b)).collect();
                    remote.insert(b, (rho, u_sqr));
                }
            }
            let s = self.reduce_on(&|b| match remote.get(&b) {
                Some((rho, u_sqr)) => (rho, u_sqr),
                None => (&self.blocks[b].rho, &self.blocks[b].u_sqr),
            });
            let mut bytes = Vec::new();
            for v in [s.average_rho, s.average_energy, s.max_u, s.cells as f64] {
                bytes.extend(v.to_le_bytes());
            }
            let send = (1..size).map(|p| (p, bytes.clone())).collect();
            self.comm.exchange(send, &[]);
            Some(s)
        } else {
            let mut bytes = Vec::new();
            for b in own(me) {
                let b = &self.blocks[b];
                (b.rho.iter().chain(&b.u_sqr)).for_each(|v| bytes.extend(v.to_le_bytes()));
            }
            self.comm.exchange(vec![(0, bytes)], &[]);
            let got = self.comm.exchange(Vec::new(), &[(0, 32)]);
            match numbers::<f64>(&got.concat())[..] {
                [average_rho, average_energy, max_u, cells] => Some(Statistics {
                    average_rho,
                    average_energy,
                    max_u,
                    cells: cells as usize,
                }),
                _ => None,
            }
        };
        result.unwrap_or_default()
    }

    fn reduce_on<'a>(&self, of: &dyn Fn(usize) -> (&'a Vec<f64>, &'a Vec<f64>)) -> Statistics {
        match self.order {
            Order::Upstream => Statistics::upstream((0..self.blocks.len()).map(|b| {
                let (rho, u_sqr) = of(b);
                Statistics::sequential(rho, u_sqr)
            })),
            Order::Deterministic => {
                let mut rho = vec![SKIP; self.spec.cells()];
                let mut u_sqr = vec![0.0; self.spec.cells()];
                for (k, b) in self.blocks.iter().enumerate() {
                    let (own_rho, own_u) = of(k);
                    for (k, r) in b.layout.positions(false).enumerate() {
                        let g = self.spec.index(r);
                        rho[g] = own_rho[k];
                        u_sqr[g] = own_u[k];
                    }
                }
                Statistics::deterministic(&mut rho, &mut u_sqr)
            }
        }
    }
}

/// The numbers in a message.
fn numbers<R: Float>(bytes: &[u8]) -> Vec<R> {
    // the pieces have the right length, so every one is a number
    let number = |b| R::read_le(b).unwrap_or(R::zero());
    bytes.chunks_exact(R::BYTES).map(number).collect()
}

/// Density and velocity of a whole lattice, wherever its blocks are.
pub struct View<'a, R: Float, D: Descriptor> {
    lattice: &'a SuperLattice<R, D>,
    /// Copies of the moments and of the relaxation frequencies, if there are other processes.
    #[expect(clippy::type_complexity)]
    gathered: Option<(Vec<(R, [R; 3])>, Vec<R>)>,
}

impl<R: Float, D: Descriptor> View<'_, R, D> {
    fn index(&self, r: [i32; 3]) -> Option<usize> {
        let spec = self.lattice.spec();
        spec.wrap(r).map(|r| spec.index(r))
    }
    /// Density and velocity like [`SuperLattice::rho_u`].
    pub fn rho_u(&self, r: [i32; 3]) -> (R, [R; 3]) {
        let Some((moments, _)) = &self.gathered else {
            return self.lattice.rho_u(r);
        };
        let rest = (R::one(), [R::zero(); 3]);
        self.index(r).map_or(rest, |k| moments[k])
    }
    /// Relaxation frequency like [`SuperLattice::omega`].
    pub fn omega(&self, r: [i32; 3]) -> Option<R> {
        let Some((_, omega)) = &self.gathered else {
            return self.lattice.omega(r);
        };
        self.index(r).and_then(|k| omega.get(k).copied())
    }
    /// Number of completed steps.
    pub fn steps(&self) -> u64 {
        self.lattice.steps()
    }
}

/// A cell of one of two coupled lattices.
pub struct Coupled<'a, R: Float, D: Descriptor> {
    block: &'a mut Block<R, D>,
    bulk: &'a dyn BulkKernel<R, D>,
    table: &'a Table<R, D>,
    cell: usize,
}

impl<R: Float, D: Descriptor> Coupled<'_, R, D> {
    /// Density and velocity as defined by the dynamics of the cell.
    pub fn rho_u(&self) -> (R, [R; 3]) {
        self.block.rho_u(self.cell, self.bulk, self.table)
    }
    /// Populations of the cell.
    pub fn populations(&self) -> D::Pops<R> {
        self.block.pops(self.cell)
    }
    /// Change the body force.
    pub fn set_force(&mut self, force: [R; 3]) {
        for (axis, v) in self.block.force.iter_mut().zip(force).take(D::D) {
            axis[self.cell] = v;
        }
    }
    /// Everything that the collision of the cell reads.
    pub fn local(&self) -> LocalCell<R, D> {
        self.block.local(self.cell)
    }
    /// Change the prescribed density, or the porosity for a model that has one.
    pub fn set_density(&mut self, rho: R) {
        self.block.density[self.cell] = rho;
    }
    /// Change the prescribed velocity.
    pub fn set_velocity(&mut self, u: [R; 3]) {
        self.block.velocity[self.cell] = u;
    }
}

/// One number for every cell of a lattice, halos included. It belongs to the lattice that
/// made it and to all others with the same grid and distribution.
pub struct ScalarField<R> {
    plan: CellPlan,
    layouts: Vec<Layout>,
    values: Vec<Vec<R>>,
}

/// The numbers of a field around a cell.
#[derive(Clone, Copy)]
pub struct Around<'a, R> {
    values: &'a [R],
    layout: &'a Layout,
    cell: usize,
}

impl<R: Copy> Around<'_, R> {
    /// The number of the cell itself.
    pub fn own(&self) -> R {
        self.values[self.cell]
    }
    /// The number at an offset of at most the width of the halo.
    pub fn at(&self, offset: [i8; 3]) -> R {
        let d = self.layout.distance(offset.map(i32::from));
        self.values[(self.cell as isize + d) as usize]
    }
}

impl<R: Float> ScalarField<R> {
    fn around<const N: usize>(fields: [&Self; N], block: usize, cell: usize) -> [Around<'_, R>; N] {
        fields.map(|f| Around {
            values: &f.values[block],
            layout: &f.layouts[block],
            cell,
        })
    }

    /// The number of a cell that is stored here.
    pub fn get(&self, r: [i32; 3]) -> Option<R> {
        let mut blocks = self.layouts.iter().zip(&self.values);
        let (layout, values) = blocks.find(|(l, _)| l.is_core(r))?;
        values.get(layout.index(r)?).copied()
    }
}

impl<R: Float, D: Descriptor> SuperLattice<R, D> {
    /// A field of zeros. Cells outside the grid keep the zero for ever.
    pub fn scalar_field(&self) -> ScalarField<R> {
        let size = |b: &Block<R, D>| vec![R::zero(); b.kind.len()];
        ScalarField {
            plan: self.plan_cells(|_| None),
            layouts: self.blocks.iter().map(|b| b.layout).collect(),
            values: self.blocks.iter().map(size).collect(),
        }
    }

    fn same_grid(&self, field: &ScalarField<R>) -> Result<(), LatticeError> {
        let fits = |(b, f): (&Block<R, D>, &Layout)| b.layout.spec == f.spec;
        let count = self.blocks.len() == field.layouts.len();
        let stored = |(b, v): (&Block<R, D>, &Vec<R>)| b.kind.len() == v.len();
        if count
            && self.blocks.iter().zip(&field.layouts).all(fits)
            && self.blocks.iter().zip(&field.values).all(stored)
        {
            Ok(())
        } else {
            Err(LatticeError::Tiling)
        }
    }

    /// Compute a field from every cell and from other fields around it, then fill the halos.
    /// It covers solid cells and cells without dynamics too.
    pub fn measure<const N: usize>(
        &self,
        out: &mut ScalarField<R>,
        reads: [&ScalarField<R>; N],
        f: impl Fn(&Site<'_, R, D>, [Around<'_, R>; N]) -> R + Sync,
    ) -> Result<(), LatticeError> {
        self.same_grid(out)?;
        reads.iter().try_for_each(|r| self.same_grid(r))?;
        let blocks = self.blocks.par_iter().zip(&mut out.values).enumerate();
        blocks
            .filter(|(_, (b, _))| b.is_local())
            .for_each(|(k, (block, values))| {
                for r in block.layout.positions(false) {
                    let Some(cell) = block.layout.index(r) else {
                        continue;
                    };
                    let site = Site {
                        lattice: self,
                        block,
                        cell,
                        position: r,
                    };
                    values[cell] = f(&site, ScalarField::around(reads, k, cell));
                }
            });
        let (plan, values) = (&out.plan, &out.values);
        let incoming = self.swap(&plan.traffic, 1, |&(block, cell), bytes| {
            values[block][cell].write_le(bytes);
        });
        let read = |p: &PullCell| {
            if self.blocks[p.block].is_local() {
                values[p.block][p.source]
            } else {
                incoming[self.rank_of[p.block]][p.source]
            }
        };
        let halos: Vec<Vec<R>> = (plan.pulls.iter())
            .map(|c| c.iter().map(read).collect())
            .collect();
        for ((values, pulls), halo) in out.values.iter_mut().zip(&plan.pulls).zip(halos) {
            for (p, v) in pulls.iter().zip(halo) {
                values[p.target] = v;
            }
        }
        Ok(())
    }

    /// Change every cell with dynamics, with a view of fields around it.
    pub fn update<const N: usize>(
        &mut self,
        reads: [&ScalarField<R>; N],
        f: impl Fn(&mut Coupled<'_, R, D>, [Around<'_, R>; N]) + Sync,
    ) -> Result<(), LatticeError> {
        reads.iter().try_for_each(|r| self.same_grid(r))?;
        let (bulk, table) = (&*self.bulk, &self.table);
        let blocks = self.blocks.par_iter_mut().enumerate();
        blocks.filter(|(_, b)| b.is_local()).for_each(|(k, block)| {
            block.prepare_fields();
            for r in block.layout.positions(false) {
                let Some(cell) = block.layout.index(r) else {
                    continue;
                };
                if block.kind[cell] != NONE {
                    let around = ScalarField::around(reads, k, cell);
                    let mut one = Coupled {
                        block: &mut *block,
                        bulk,
                        table,
                        cell,
                    };
                    f(&mut one, around);
                }
            }
        });
        // only operators look at the fields of a halo
        if self.blocks.iter().any(|b| !b.operators.is_empty()) {
            self.exchange_fields();
        }
        Ok(())
    }
}

impl<R: Float, D: Descriptor> SuperLattice<R, D> {
    /// Change single cells, one after the other. The function gets the number of the cell in
    /// the list too. Cells that are not held here or do not have the bulk dynamics are left
    /// out. The fields of halos stay as they are; so this is not for cells next to operators.
    pub fn change(
        &mut self,
        cells: impl IntoIterator<Item = [i32; 3]>,
        mut f: impl FnMut(&mut Coupled<'_, R, D>, usize),
    ) {
        for b in self.blocks.iter_mut().filter(|b| b.is_local()) {
            b.prepare_fields();
            b.density.resize(b.kind.len(), R::one());
        }
        for (k, r) in cells.into_iter().enumerate() {
            let Some((b, cell)) = self.locate(r) else {
                continue;
            };
            let block = &mut self.blocks[b];
            if block.kind[cell] == DynamicsId::BULK.0 {
                let mut one = Coupled {
                    block,
                    bulk: &*self.bulk,
                    table: &self.table,
                    cell,
                };
                f(&mut one, k);
            }
        }
    }
}

/// A cell that is only read.
pub struct Site<'a, R: Float, D: Descriptor> {
    lattice: &'a SuperLattice<R, D>,
    block: &'a Block<R, D>,
    cell: usize,
    position: [i32; 3],
}

impl<R: Float, D: Descriptor> Site<'_, R, D> {
    /// Populations of the cell.
    pub fn populations(&self) -> D::Pops<R> {
        self.block.pops(self.cell)
    }
    /// Density and velocity as defined by the dynamics of the cell.
    pub fn rho_u(&self) -> (R, [R; 3]) {
        let l = self.lattice;
        self.block.rho_u(self.cell, &*l.bulk, &l.table)
    }
    /// Its dynamics. `None` for a cell that has none.
    pub fn dynamics(&self) -> Option<DynamicsId> {
        let kind = self.block.kind[self.cell];
        (kind != NONE).then_some(DynamicsId(kind))
    }
    /// Does a fluid flow here? Solid cells and cells without dynamics say no.
    pub fn is_fluid(&self) -> bool {
        !matches!(self.block.kind[self.cell], NONE | BOUNCE_BACK)
    }
    /// Its place in the global grid.
    pub fn position(&self) -> [i32; 3] {
        self.position
    }
}

/// Let two lattices on the same grid read and change each other, cell by cell. Run it after
/// both have made their step.
///
/// Upstream: src/core/superLatticeCoupling.h @ 11b5b76e
pub fn couple<R: Float, A: Descriptor, B: Descriptor>(
    a: &mut SuperLattice<R, A>,
    b: &mut SuperLattice<R, B>,
    f: impl Fn(&mut Coupled<'_, R, A>, &mut Coupled<'_, R, B>) + Sync,
) -> Result<(), LatticeError> {
    if a.spec != b.spec {
        return Err(LatticeError::Tiling);
    }
    if a.rank_of != b.rank_of {
        return Err(LatticeError::Distribution);
    }
    let (bulk_a, table_a, bulk_b, table_b) = (&*a.bulk, &a.table, &*b.bulk, &b.table);
    let pairs = a.blocks.par_iter_mut().zip(&mut b.blocks);
    pairs.filter(|(x, _)| x.is_local()).for_each(|(x, y)| {
        x.prepare_fields();
        y.prepare_fields();
        // equal specifications give equal layouts
        for r in x.layout.positions(false).collect::<Vec<_>>() {
            let Some(cell) = x.layout.index(r) else {
                continue;
            };
            if x.kind[cell] == NONE && y.kind[cell] == NONE {
                continue;
            }
            f(
                &mut Coupled {
                    block: x,
                    bulk: bulk_a,
                    table: table_a,
                    cell,
                },
                &mut Coupled {
                    block: y,
                    bulk: bulk_b,
                    table: table_b,
                    cell,
                },
            );
        }
    });
    // only operators look at the fields of a halo
    if a.blocks.iter().any(|b| !b.operators.is_empty()) {
        a.exchange_fields();
    }
    if b.blocks.iter().any(|b| !b.operators.is_empty()) {
        b.exchange_fields();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs hold every value once and in order, whatever the distances are.
    #[test]
    fn runs_keep_every_value() {
        let mut values = Vec::new();
        for (pop, block) in [(1, 0), (1, 2), (3, 2)] {
            values.extend((0..5).map(|k| (pop, block, [10 + 7 * k, 40 + k])));
            // backwards, and then without order
            values.extend((0..4).map(|k| (pop, block, [90 - k, 20 + 3 * k])));
            values.extend([[3, 9], [4, 1], [60, 2], [5, 5]].map(|p| (pop, block, p)));
        }
        let mut runs = Vec::new();
        for &(pop, block, places) in &values {
            Run::push(&mut runs, pop, block, places);
        }
        let back: Vec<_> = (runs.iter())
            .flat_map(|r| {
                let places = r.targets().zip(r.sources());
                places.map(|(t, s)| (r.pop, r.block, [t as u32, s as u32]))
            })
            .collect();
        assert_eq!(back, values);
        assert!(runs.len() < values.len() / 2);
    }
}
