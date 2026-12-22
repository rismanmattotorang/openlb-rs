// SPDX-License-Identifier: GPL-3.0-or-later
//! One block of the lattice: storage, collision, streaming and local operators.

use crate::layout::Layout;
use crate::statistics::SKIP;
use crate::{CellDynamics, Neighbourhood, Order, PostStreamOperator, Statistics};
use olb_cell::{LocalCell, Params};
use olb_core::Float;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_dynamics::{Bulk, Collision, bounce_back};
use olb_field::CyclicColumn;
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) const NONE: u16 = 0;
pub(crate) const BULK: u16 = 1;
pub(crate) const BOUNCE_BACK: u16 = 2;
/// First index of the registered dynamics.
pub(crate) const CUSTOM: u16 = 3;

pub(crate) type Table<R, D> = Vec<Arc<dyn CellDynamics<R, D>>>;

/// The bulk collision behind one virtual call per row of cells. Everything else in the
/// lattice is compiled once per scalar type and velocity set, not once per collision model.
pub(crate) trait BulkKernel<R: Float, D: Descriptor>: Send + Sync {
    fn needs_average_rho(&self) -> bool;
    /// Collide a row. `force` is empty if no force was defined.
    fn collide(
        &self,
        rows: &mut [&mut [R]],
        force: &[[R; 3]],
        params: &Params<R>,
        rho: &mut [f64],
        u_sqr: &mut [f64],
    );
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]);
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6];
}

pub(crate) struct Kernel<K>(pub PhantomData<K>);

impl<R: Float, D: NavierStokes, K: Collision<R>> BulkKernel<R, D> for Kernel<K> {
    fn needs_average_rho(&self) -> bool {
        K::AVERAGE_RHO
    }
    fn collide(
        &self,
        rows: &mut [&mut [R]],
        force: &[[R; 3]],
        params: &Params<R>,
        rho: &mut [f64],
        u_sqr: &mut [f64],
    ) {
        for (k, (rho, u_sqr)) in rho.iter_mut().zip(u_sqr).enumerate() {
            let mut cell = LocalCell::<R, D>::new(D::pops(|i| rows[i][k]));
            if K::FORCED {
                cell.force = field(force, k, [R::zero(); 3]);
            }
            let stat = K::collide::<D, _, _>(Bulk, &mut cell, &mut { *params });
            for (row, &v) in rows.iter_mut().zip(cell.pops.as_ref()) {
                row[k] = v;
            }
            *rho = stat.rho.to_f64();
            *u_sqr = stat.u_sqr.to_f64();
        }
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
    pub force: Vec<[R; 3]>,
    pub operators: Vec<Placed<R, D>>,
    /// Consecutive bulk cells as (first memory index, length, first core index).
    runs: Vec<(usize, usize, usize)>,
    /// Remaining active cells as (memory index, core index, kind).
    others: Vec<(usize, usize, u16)>,
    pub rho: Vec<f64>,
    pub u_sqr: Vec<f64>,
}

fn field<T: Copy>(v: &[T], cell: usize, default: T) -> T {
    v.get(cell).copied().unwrap_or(default)
}

impl<R: Float, D: NavierStokes> Block<R, D> {
    pub fn new(layout: Layout) -> Self {
        let n = layout.cells();
        Self {
            layout,
            columns: vec![CyclicColumn::new(n, R::zero()); D::Q],
            kind: vec![NONE; n],
            density: Vec::new(),
            velocity: Vec::new(),
            force: Vec::new(),
            operators: Vec::new(),
            runs: Vec::new(),
            others: Vec::new(),
            rho: Vec::new(),
            u_sqr: Vec::new(),
        }
    }

    /// Group the core cells by the code path that collides them.
    pub fn schedule(&mut self) {
        self.runs.clear();
        self.others.clear();
        let nz = self.layout.spec.size[2] as i32;
        for (core, r) in self.layout.positions(false).enumerate() {
            let Some(cell) = self.layout.index(r) else {
                continue;
            };
            match self.kind[cell] {
                NONE => {}
                BULK => match self.runs.last_mut() {
                    Some((first, len, _))
                        if *first + *len == cell && r[2] - self.layout.spec.origin[2] < nz =>
                    {
                        *len += 1;
                    }
                    _ => self.runs.push((cell, 1, core)),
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
            force: field(&self.force, cell, [R::zero(); 3]),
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
        let runs = std::mem::take(&mut self.runs);
        let mut buffer = (Vec::new(), Vec::new());
        for &(first, len, core) in &runs {
            self.collide_run(first, len, params, bulk, &mut buffer);
            if statistics {
                self.rho[core..core + len].copy_from_slice(&buffer.0);
                self.u_sqr[core..core + len].copy_from_slice(&buffer.1);
            }
        }
        self.runs = runs;
        for k in 0..self.others.len() {
            let (cell, core, kind) = self.others[k];
            let mut local = self.local(cell);
            let stat = if kind == BOUNCE_BACK {
                bounce_back::<R, D, _>(&mut local);
                None
            } else {
                table[usize::from(kind - CUSTOM)].collide(&mut local, &mut { *params })
            };
            self.set_pops(cell, &local.pops);
            if let (true, Some(s)) = (statistics, stat) {
                self.rho[core] = s.rho.to_f64();
                self.u_sqr[core] = s.u_sqr.to_f64();
            }
        }
    }

    /// Collide consecutive bulk cells and return their density and squared velocity.
    fn collide_run(
        &mut self,
        first: usize,
        len: usize,
        params: &Params<R>,
        bulk: &dyn BulkKernel<R, D>,
        (rho, u_sqr): &mut (Vec<f64>, Vec<f64>),
    ) {
        rho.clear();
        rho.resize(len, 0.0);
        u_sqr.clear();
        u_sqr.resize(len, 0.0);
        let mut done = 0;
        while done < len {
            // each column has its own seam; stop at the first one
            let cell = first + done;
            let n = self
                .columns
                .iter()
                .fold(len - done, |n, c| n.min(c.contiguous(cell)));
            let mut rows: Vec<&mut [R]> = self
                .columns
                .iter_mut()
                .map(|c| c.row_mut(cell, n))
                .collect();
            let force = self.force.get(cell..cell + n).unwrap_or(&[]);
            bulk.collide(
                &mut rows,
                force,
                params,
                &mut rho[done..done + n],
                &mut u_sqr[done..done + n],
            );
            done += n;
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
    fn rho_u(&self, offset: [i32; 3]) -> (R, [R; 3]) {
        self.block.rho_u(self.at(offset), self.bulk, self.table)
    }
}
