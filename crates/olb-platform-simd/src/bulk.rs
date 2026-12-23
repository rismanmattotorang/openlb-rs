// SPDX-License-Identifier: GPL-3.0-or-later
//! The bulk collision behind one virtual call per row of cells.
//!
//! This is the seam between the lattice and a device: a lattice knows its collision only as a
//! [`BulkKernel`]. The kernels of all models are compiled here, once, and not in every crate
//! that runs a lattice.

use crate::{Backend, Rows, SimdFloat};
use olb_cell::{Cell, CellStatistic, LocalCell, Params};
use olb_core::Float;
use olb_descriptor::{D2Q9, D3Q15, D3Q19, D3Q27, Descriptor, NavierStokes};
use olb_dynamics::advection_diffusion::Transport;
use olb_dynamics::porous::{homogenised, homogenised_rho_u};
use olb_dynamics::two_phase;
use olb_dynamics::{
    Bgk, Bulk, Collision, ConstRhoBgk, ForcedTrt, Guo, Momenta, Rheology, Rlb, SmagorinskyBgk, Trt,
};
use olb_kernels::Kernels;
use std::marker::PhantomData;

/// Collision and moments of the bulk cells of a lattice.
pub trait BulkKernel<R: Float, D: Descriptor>: Send + Sync {
    /// Does the collision read the average density of the previous step?
    fn needs_average_rho(&self) -> bool {
        false
    }
    /// Does every cell have a relaxation frequency of its own?
    fn local_omega(&self) -> bool {
        false
    }
    /// Collide every cell of `rows`.
    fn collide(&self, backend: Backend, rows: Rows<'_, '_, R>, params: &Params<R>);
    /// Density and velocity as the model defines them.
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]);
    /// Non-equilibrium stress as the model defines it.
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6];
}

/// A model with generated kernels.
struct Vectorised<K>(PhantomData<K>);

impl<R, D, K> BulkKernel<R, D> for Vectorised<K>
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

/// The kernel of a collision operator that is chosen at compile time.
pub fn vectorised<K, R, D>(_: K) -> Box<dyn BulkKernel<R, D>>
where
    R: SimdFloat,
    D: NavierStokes,
    K: Collision<R> + Kernels<D>,
{
    Box::new(Vectorised::<K>(PhantomData))
}

/// The collision models of the case file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    /// Single relaxation time.
    Bgk,
    /// BGK that keeps the average density at one.
    ConstRhoBgk,
    /// Two relaxation times.
    Trt,
    /// Regularised BGK.
    Rlb,
    /// BGK with the Smagorinsky eddy viscosity.
    SmagorinskyBgk,
}

/// Lattices whose kernels are compiled into this crate.
pub trait BulkKernels<R: Float>: NavierStokes {
    /// The kernel of a model, with or without a body force. `None` if the model has no
    /// version with a force.
    fn kernel(model: Model, forced: bool) -> Option<Box<dyn BulkKernel<R, Self>>>;
}

macro_rules! compiled {
    ($($d:ty),*; $r:ty) => { $(
        // Not generic, so the code is generated here and nowhere else.
        impl BulkKernels<$r> for $d {
            fn kernel(model: Model, forced: bool) -> Option<Box<dyn BulkKernel<$r, Self>>> {
                Some(match (model, forced) {
                    (Model::Bgk, false) => vectorised(Bgk),
                    (Model::Bgk, true) => vectorised(Guo::<Bgk>::default()),
                    (Model::Trt, false) => vectorised(Trt),
                    // not upstream's operator, see finding F11
                    (Model::Trt, true) => vectorised(ForcedTrt),
                    (Model::SmagorinskyBgk, false) => vectorised(SmagorinskyBgk),
                    (Model::SmagorinskyBgk, true) => vectorised(Guo::<SmagorinskyBgk>::default()),
                    (Model::ConstRhoBgk, false) => vectorised(ConstRhoBgk),
                    (Model::Rlb, false) => vectorised(Rlb),
                    (Model::ConstRhoBgk | Model::Rlb, true) => return None,
                })
            }
        }
    )* };
}
compiled!(D2Q9, D3Q15, D3Q19, D3Q27; f64);
compiled!(D2Q9, D3Q15, D3Q19, D3Q27; f32);

/// Collide the cells of a row one after the other: the simplest way to write a kernel. The
/// function gets a cell and its relaxation frequency, if it has one of its own.
pub fn one_by_one<R: Float, D: Descriptor>(
    rows: Rows<'_, '_, R>,
    f: impl Fn(&mut LocalCell<R, D>, &mut R) -> CellStatistic<R>,
) {
    let n = rows.pops.first().map_or(0, |r| r.len());
    let [rho, u_sqr] = rows.statistic;
    let mut unused = R::zero();
    for k in 0..n {
        let mut cell = LocalCell::<R, D>::new(D::pops(|i| rows.pops[i][k]));
        cell.force = rows.force.map(|f| f.get(k).copied().unwrap_or(R::zero()));
        cell.density = rows.density.get(k).copied().unwrap_or(R::one());
        cell.velocity = rows.velocity.get(k).copied().unwrap_or([R::zero(); 3]);
        let stat = f(&mut cell, rows.omega.get_mut(k).unwrap_or(&mut unused));
        for (row, &v) in rows.pops.iter_mut().zip(cell.pops.as_ref()) {
            row[k] = v;
        }
        if !rho.is_empty() {
            rho[k] = stat.rho.to_f64();
            u_sqr[k] = stat.u_sqr.to_f64();
        }
    }
}

/// BGK for a generalised Newtonian fluid.
#[derive(Clone, Copy, Debug)]
pub struct GeneralisedNewtonian<R> {
    /// Viscosity as a function of the shear rate.
    pub rheology: Rheology<R>,
    /// Does a body force act?
    pub forced: bool,
}

impl<R: Float, D: NavierStokes> BulkKernel<R, D> for GeneralisedNewtonian<R> {
    fn local_omega(&self) -> bool {
        true
    }
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        one_by_one::<R, D>(rows, |cell, omega| {
            self.rheology
                .collide::<D, _>(cell, omega, self.forced, params)
        });
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        if self.forced {
            Guo::<Bgk>::rho_u::<D, _, _>(Bulk, cell)
        } else {
            Bulk.rho_u(cell)
        }
    }
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6] {
        if self.forced {
            Guo::<Bgk>::stress::<D, _, _>(Bulk, cell)
        } else {
            Bgk::stress::<D, _, _>(Bulk, cell)
        }
    }
}

/// Transport of a scalar with the velocity that is prescribed on every cell.
impl<R: Float, D: Descriptor> BulkKernel<R, D> for Transport {
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        // one loop per model, so that the choice is not made again for every cell
        match self {
            Self::Bgk => one_by_one::<R, D>(rows, |c, _| Self::Bgk.collide(c, params)),
            Self::Trt => one_by_one::<R, D>(rows, |c, _| Self::Trt.collide(c, params)),
            Self::UpstreamTrt => {
                one_by_one::<R, D>(rows, |c, _| Self::UpstreamTrt.collide(c, params))
            }
            Self::Rlb => one_by_one::<R, D>(rows, |c, _| Self::Rlb.collide(c, params)),
        }
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        (Momenta::<R, D>::rho(&Bulk, cell), cell.velocity())
    }
    /// A scalar has no stress.
    fn stress(&self, _: &LocalCell<R, D>) -> [R; 6] {
        [R::zero(); 6]
    }
}

/// Collision of the pseudopotential model. A coupling sets the velocity and the force of
/// every cell after each step.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShanChenBgk;

impl<R: Float, D: NavierStokes> BulkKernel<R, D> for ShanChenBgk {
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        one_by_one::<R, D>(rows, |c, _| two_phase::shan_chen(c, params.omega));
    }
    /// The velocity is that of the mass flow, with half of the force.
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        Guo::<Bgk>::rho_u::<D, _, _>(Bulk, cell)
    }
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6] {
        Guo::<Bgk>::stress::<D, _, _>(Bulk, cell)
    }
}

/// Collision of the order parameter of the free-energy model. Every cell carries the velocity
/// of the flow, and in the first component of its force the chemical potential.
#[derive(Clone, Copy, Debug)]
pub struct OrderParameter<R> {
    /// Mobility over `1/ω − 1/2`.
    pub mobility: R,
}

impl<R: Float, D: NavierStokes> BulkKernel<R, D> for OrderParameter<R> {
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        one_by_one::<R, D>(rows, |c, _| {
            two_phase::order_parameter(c, params.omega, self.mobility, c.force[0])
        });
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        (Momenta::<R, D>::rho(&Bulk, cell), cell.velocity())
    }
    /// A scalar has no stress.
    fn stress(&self, _: &LocalCell<R, D>) -> [R; 6] {
        [R::zero(); 6]
    }
}

/// BGK with porous and moving solids. The density of a cell is its porosity, the velocity that
/// of the solid in it. Cells where neither was set are fluid.
#[derive(Clone, Copy, Debug, Default)]
pub struct Homogenised;

impl<R: Float, D: NavierStokes> BulkKernel<R, D> for Homogenised {
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        one_by_one::<R, D>(rows, |c, _| {
            let porosity = c.density;
            homogenised(c, params.omega, porosity)
        });
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        homogenised_rho_u(cell, cell.density)
    }
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6] {
        Bgk::stress::<D, _, _>(Bulk, cell)
    }
}
