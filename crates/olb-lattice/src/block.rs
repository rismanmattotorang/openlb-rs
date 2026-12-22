// SPDX-License-Identifier: GPL-3.0-or-later
//! One block of the lattice: storage, collision, streaming and local operators.

use crate::layout::Layout;
use crate::statistics::SKIP;
use crate::{CellDynamics, Neighbourhood, Order, PostStreamOperator, Statistics};
use olb_cell::{LocalCell, Params};
use olb_core::Float;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_dynamics::{Bulk, Collision};
use olb_field::CyclicColumn;
use olb_kernels::Kernels;
use olb_platform_simd::{Backend, MAX_Q, Rows, SimdFloat};
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) const NONE: u16 = 0;
pub(crate) const BULK: u16 = 1;
pub(crate) const BOUNCE_BACK: u16 = 2;
/// First index of the registered dynamics.
pub(crate) const CUSTOM: u16 = 3;

/// Offset between the starts of two columns in bytes. Without it the 19 or 27 streams of a
/// collision would compete for the eight ways of the same cache set.
const STAGGER: usize = 3 * 64;

pub(crate) type Table<R, D> = Vec<Arc<dyn CellDynamics<R, D>>>;

/// The bulk collision behind one virtual call per row of cells. Everything else in the
/// lattice is compiled once per scalar type and velocity set, not once per collision model.
pub(crate) trait BulkKernel<R: Float, D: Descriptor>: Send + Sync {
    fn needs_average_rho(&self) -> bool;
    fn collide(&self, backend: Backend, rows: Rows<'_, '_, R>, params: &Params<R>);
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]);
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6];
}

pub(crate) struct Kernel<K>(pub PhantomData<K>);

impl<R, D, K> BulkKernel<R, D> for Kernel<K>
where
    R: SimdFloat,
    D: NavierStokes,
    K: Collision<R> + Kernels<D>,
{
    fn needs_average_rho(&self) -> bool {
        K::AVERAGE_RHO
    }
    fn collide(&self, backend: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        R::collide::<K, D>(backend, rows, params);
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        K::rho_u::<D, _, _>(Bulk, cell)
    }
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6] {
        K::stress::<D, _, _>(Bulk, cell)
    }
}

/// An operator and the cells it runs on, in memory order.
pub(crate) struct Placed<R: Float, D: Descriptor> {
    pub op: Arc<dyn PostStreamOperator<R, D>>,
    pub cells: Vec<usize>,
}

pub(crate) struct Block<R: Float, D: Descriptor> {
    pub layout: Layout,
    pub columns: Vec<CyclicColumn<R>>,
    pub kind: Vec<u16>,
    /// Prescribed fields; empty until first used.
    pub density: Vec<R>,
    pub velocity: Vec<[R; 3]>,
    pub force: [Vec<R>; 3],
    pub operators: Vec<Placed<R, D>>,
    /// Consecutive bulk cells as (first memory index, length, first core index).
    runs: Vec<(usize, usize, usize)>,
    /// Consecutive bounce-back cells as (first memory index, length).
    walls: Vec<(usize, usize)>,
    /// Remaining active cells as (memory index, core index, kind).
    others: Vec<(usize, usize, u16)>,
    pub rho: Vec<f64>,
    pub u_sqr: Vec<f64>,
}

fn field<T: Copy>(v: &[T], cell: usize, default: T) -> T {
    v.get(cell).copied().unwrap_or(default)
}

/// Full-way bounce-back: exchange opposite populations of consecutive cells. All velocity
/// sets list the two halves in the same order.
fn bounce_back<R: Float, D: Descriptor>(
    columns: &mut [CyclicColumn<R>],
    (first, len): (usize, usize),
) {
    let (head, tail) = columns.split_at_mut(1 + D::Q / 2);
    for (a, b) in head[1..].iter_mut().zip(tail) {
        for cell in first..first + len {
            let v = a.get(cell);
            a.set(cell, b.get(cell));
            b.set(cell, v);
        }
    }
}

impl<R: Float, D: NavierStokes> Block<R, D> {
    pub fn new(layout: Layout) -> Self {
        let n = layout.cells();
        Self {
            layout,
            // neighbouring populations start a few cache lines apart
            columns: (0..D::Q)
                .map(|i| CyclicColumn::staggered(n, R::zero(), i * STAGGER / R::BYTES))
                .collect(),
            kind: vec![NONE; n],
            density: Vec::new(),
            velocity: Vec::new(),
            force: [const { Vec::new() }; 3],
            operators: Vec::new(),
            runs: Vec::new(),
            walls: Vec::new(),
            others: Vec::new(),
            rho: Vec::new(),
            u_sqr: Vec::new(),
        }
    }

    /// Group the core cells by the code path that collides them.
    pub fn schedule(&mut self) {
        self.runs.clear();
        self.walls.clear();
        self.others.clear();
        for (core, r) in self.layout.positions(false).enumerate() {
            let Some(cell) = self.layout.index(r) else {
                continue;
            };
            match self.kind[cell] {
                NONE => {}
                // rows are separated by the halo, so adjacent in memory means same row
                BULK => match self.runs.last_mut() {
                    Some((first, len, _)) if *first + *len == cell => *len += 1,
                    _ => self.runs.push((cell, 1, core)),
                },
                BOUNCE_BACK => match self.walls.last_mut() {
                    Some((first, len)) if *first + *len == cell => *len += 1,
                    _ => self.walls.push((cell, 1)),
                },
                kind => self.others.push((cell, core, kind)),
            }
        }
    }

    #[inline(always)]
    pub fn pops(&self, cell: usize) -> D::Pops<R> {
        D::pops(|i| self.columns[i].get(cell))
    }

    pub fn set_pops(&mut self, cell: usize, pops: &D::Pops<R>) {
        for (c, &v) in self.columns.iter_mut().zip(pops.as_ref()) {
            c.set(cell, v);
        }
    }

    pub fn local(&self, cell: usize) -> LocalCell<R, D> {
        LocalCell {
            pops: self.pops(cell),
            density: field(&self.density, cell, R::one()),
            velocity: field(&self.velocity, cell, [R::zero(); 3]),
            force: std::array::from_fn(|d| field(&self.force[d], cell, R::zero())),
        }
    }

    pub fn rho_u(
        &self,
        cell: usize,
        bulk: &dyn BulkKernel<R, D>,
        table: &Table<R, D>,
    ) -> (R, [R; 3]) {
        let local = self.local(cell);
        match self.kind[cell] {
            NONE | BOUNCE_BACK => (R::one(), [R::zero(); 3]),
            BULK => bulk.rho_u(&local),
            k => table[usize::from(k - CUSTOM)].rho_u(&local),
        }
    }

    pub fn collide(
        &mut self,
        backend: Backend,
        params: &Params<R>,
        bulk: &dyn BulkKernel<R, D>,
        table: &Table<R, D>,
        statistics: bool,
    ) {
        if statistics {
            let n = self.layout.spec.size.iter().product();
            self.rho.clear();
            self.rho.resize(n, SKIP);
            self.u_sqr.clear();
            self.u_sqr.resize(n, 0.0);
        }
        let mut walls = &self.walls[..];
        for &(first, len, core) in &self.runs {
            let mut done = 0;
            while done < len {
                // without double mapping each column has its own seam; stop at the first one
                let cell = first + done;
                let n = self
                    .columns
                    .iter()
                    .fold(len - done, |n, c| n.min(c.contiguous(cell)));
                let mut columns = self.columns.iter_mut();
                let mut rows: [&mut [R]; MAX_Q] = std::array::from_fn(|_| {
                    let row = columns.next().map(|c| c.row_mut(cell, n));
                    row.unwrap_or_default()
                });
                let at = core + done..core + done + n;
                let statistic = if statistics {
                    [&mut self.rho[at.clone()], &mut self.u_sqr[at]]
                } else {
                    [&mut [][..], &mut [][..]]
                };
                let rows = Rows {
                    pops: &mut rows[..D::Q],
                    force: std::array::from_fn(|d| {
                        self.force[d].get(cell..cell + n).unwrap_or(&[])
                    }),
                    statistic,
                };
                bulk.collide(backend, rows, params);
                done += n;
            }
            // walls next to the row are still in the cache
            while walls.first().is_some_and(|w| w.0 <= first + len) {
                bounce_back::<R, D>(&mut self.columns, walls[0]);
                walls = &walls[1..];
            }
        }
        for &wall in walls {
            bounce_back::<R, D>(&mut self.columns, wall);
        }
        for k in 0..self.others.len() {
            let (cell, core, kind) = self.others[k];
            let mut local = self.local(cell);
            let stat = table[usize::from(kind - CUSTOM)].collide(&mut local, &mut { *params });
            self.set_pops(cell, &local.pops);
            if let (true, Some(s)) = (statistics, stat) {
                self.rho[core] = s.rho.to_f64();
                self.u_sqr[core] = s.u_sqr.to_f64();
            }
        }
    }

    pub fn stream(&mut self) {
        for (i, c) in self.columns.iter_mut().enumerate() {
            c.rotate(self.layout.distance(D::C[i].map(i32::from)));
        }
    }

    pub fn apply_operators(
        &mut self,
        level: u8,
        order: Order,
        p: &Params<R>,
        bulk: &dyn BulkKernel<R, D>,
        table: &Table<R, D>,
    ) {
        let operators = std::mem::take(&mut self.operators);
        let mut pending = Vec::new();
        for placed in operators.iter().filter(|o| o.op.level() == level) {
            for &cell in &placed.cells {
                let pops = placed.op.apply(
                    &View {
                        block: self,
                        bulk,
                        table,
                        cell,
                    },
                    p,
                );
                match order {
                    Order::Upstream => self.set_pops(cell, &pops),
                    Order::Deterministic => pending.push((cell, pops)),
                }
            }
        }
        for (cell, pops) in pending {
            self.set_pops(cell, &pops);
        }
        self.operators = operators;
    }

    pub fn statistics(&self) -> Statistics {
        Statistics::sequential(&self.rho, &self.u_sqr)
    }
}

struct View<'a, R: Float, D: Descriptor> {
    block: &'a Block<R, D>,
    bulk: &'a dyn BulkKernel<R, D>,
    table: &'a Table<R, D>,
    cell: usize,
}

impl<R: Float, D: Descriptor> View<'_, R, D> {
    fn at(&self, offset: [i32; 3]) -> usize {
        // operators run on core cells and reach at most the halo width
        (self.cell as isize + self.block.layout.distance(offset)) as usize
    }
}

impl<R: Float, D: NavierStokes> Neighbourhood<R, D> for View<'_, R, D> {
    fn cell(&self, offset: [i32; 3]) -> LocalCell<R, D> {
        self.block.local(self.at(offset))
    }
    fn population(&self, offset: [i32; 3], i: usize) -> R {
        self.block.columns[i].get(self.at(offset))
    }
    fn position(&self) -> [i32; 3] {
        self.block.layout.position(self.cell)
    }
    fn rho_u(&self, offset: [i32; 3]) -> (R, [R; 3]) {
        self.block.rho_u(self.at(offset), self.bulk, self.table)
    }
}
