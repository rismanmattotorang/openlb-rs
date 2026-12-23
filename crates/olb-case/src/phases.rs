// SPDX-License-Identifier: GPL-3.0-or-later
//! Two fluids in a case.

use crate::fluid::Scheme;
use crate::model::{Method, Model};
use crate::preflight::{FLUID, Setup};
use crate::{Case, CaseError, invalid};
use olb_cell::Params;
use olb_core::Float;
use olb_core::units::Acceleration;
use olb_couplings::{FreeEnergy, FreeEnergySettings};
use olb_lattice::{Order, OrderParameter, SuperLattice};

/// The two fluids at the end of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidsReport {
    /// Share of the second fluid in all fluid cells at the start.
    pub share_at_start: f64,
    /// The same at the end.
    pub share: f64,
}

/// The second lattice of a case with two fluids, and what binds it to the flow.
pub(crate) struct Phases<R: Float, D: Scheme<R>> {
    pub order: SuperLattice<R, D>,
    coupling: FreeEnergy<R>,
    pub settings: FreeEnergySettings,
    share_at_start: f64,
}

impl Case {
    pub(crate) fn validate_fluids(&self) -> Result<(), CaseError> {
        let Some(f) = &self.fluids else {
            return Ok(());
        };
        let dim = self.dim();
        let numbers = [f.tension, f.width, f.mobility];
        let boxes = f.boxes.iter().all(|b| {
            b.from.len() == dim
                && b.to.len() == dim
                && (b.from.iter().zip(&b.to)).all(|(a, b)| a.is_finite() && a < b)
        });
        let drops = (f.drop.iter()).all(|d| {
            d.center.iter().all(|x| x.is_finite()) && d.radius.is_finite() && d.radius > 0.0
        });
        let sound = numbers.iter().all(|x| x.is_finite() && *x > 0.0)
            && (0.0..=180.0).contains(&f.angle)
            && boxes
            && drops;
        if !sound {
            return invalid(format!(
                "fluids: a tension, a width and a mobility above zero, an angle from 0 to 180, drops with a radius and boxes with {dim} coordinates each, from below to"
            ));
        }
        if f.width < 1.0 {
            return invalid("fluids: an interface needs a width of one cell or more");
        }
        let other = self.rheology.is_some()
            || self.heat.is_some()
            || self.liquid.is_some()
            || self.refine.is_some()
            || self.particles.is_some()
            || self.vessel.is_some()
            || !self.body.is_empty()
            || !self.opening.is_empty()
            || self.obstacle.iter().any(|o| o.curved());
        let plain =
            self.numerics.collision == Model::Bgk && self.domain.walls == Method::BounceBack;
        if other || !plain || self.force.is_some() {
            return invalid(
                "fluids: with the collision model bgk and walls that bounce back only, and not with openings, curved obstacles, a vessel, a force, rheology, heat, a liquid, particles, bodies or a finer grid",
            );
        }
        Ok(())
    }

    /// Distance from the nearest surface of the second fluid in cells, negative inside.
    fn to_second(&self, s: &Setup, r: [i32; 3]) -> f64 {
        let f = self.fluids.as_ref().expect("a case with two fluids");
        let g = s.geometry.grid();
        let (dx, origin) = (g.dx().si(), g.origin().si());
        let dim = self.dim();
        let x: [f64; 3] = std::array::from_fn(|d| match d < dim {
            true => origin[d] + dx * f64::from(r[d]),
            false => 0.0,
        });
        let drops = f.drop.iter().map(|drop| {
            let away: f64 = (0..dim).map(|d| (x[d] - drop.center[d]).powi(2)).sum();
            away.sqrt() - drop.radius
        });
        let boxes = f.boxes.iter().map(|b| {
            let out = (0..dim).map(|d| (b.from[d] - x[d]).max(x[d] - b.to[d]));
            let (mut inside, mut outside) = (f64::NEG_INFINITY, 0.0);
            for e in out {
                inside = inside.max(e);
                outside += e.max(0.0).powi(2);
            }
            if inside > 0.0 { outside.sqrt() } else { inside }
        });
        drops.chain(boxes).fold(f64::INFINITY, f64::min) / dx
    }

    fn free_energy(&self, s: &Setup) -> Result<FreeEnergySettings, CaseError> {
        let f = self.fluids.as_ref().expect("a case with two fluids");
        let c = &s.converter;
        // a force per length, or per length and metre of depth in two dimensions
        let unit = c.conversion_force().si() / c.dx().si();
        let tension = f.tension / unit;
        let kappa = 3.0 * tension / f.width;
        if kappa > 0.05 {
            return invalid(format!(
                "fluids: the tension is {tension:.3} in lattice units, which is too much for the model; use a shorter time step (a lower lattice velocity or relaxation time)"
            ));
        }
        let a = self.physics.acceleration;
        let a = a.map(|a| c.lattice_acceleration(Acceleration::new(a)));
        Ok(FreeEnergySettings {
            alpha: f.width,
            kappa1: kappa,
            kappa2: kappa,
            angle: f.angle.to_radians(),
            external: [a; 2],
        })
    }

    /// The order parameter on a lattice of its own. The flow must have its dynamics and its
    /// populations.
    pub(crate) fn phases<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        flow: &mut SuperLattice<R, D>,
        resumed: bool,
    ) -> Result<Option<Phases<R, D>>, CaseError> {
        let Some(f) = &self.fluids else {
            return Ok(None);
        };
        if resumed || s.processes.size() > 1 {
            return invalid(
                "a case with two fluids runs in one process, and can neither resume nor start from a prediction",
            );
        }
        let settings = self.free_energy(s)?;
        let kernel = Box::new(OrderParameter {
            mobility: R::from_f64(f.mobility),
        });
        let mut order: SuperLattice<R, D> = s.spread(kernel, Params::new(R::one()))?;
        order.order = Order::Deterministic;
        order.set_dynamics(|r| flow.dynamics_at(r));
        let g = &s.geometry;
        order.define_equilibrium(|r| {
            let phi = match g.get(r) == FLUID {
                true => (self.to_second(s, r) / (2.0 * f.width)).tanh(),
                false => 1.0,
            };
            (R::from_f64(phi), [R::zero(); 3])
        });
        order.initialize();
        let mut coupling = FreeEnergy::new(flow, settings)?;
        coupling.apply(flow, &mut order)?;
        let mut phases = Phases {
            order,
            coupling,
            settings,
            share_at_start: 0.0,
        };
        phases.share_at_start = self.second_share(s, &phases);
        Ok(Some(phases))
    }

    /// Share of the second fluid in a cell: 0 in the first fluid, 1 in the second.
    pub(crate) fn second<R: Float, D: Scheme<R>>(p: &Phases<R, D>, r: [i32; 3]) -> f64 {
        (0.5 - 0.5 * p.order.rho_u(r).0.to_f64()).clamp(0.0, 1.0)
    }

    /// What a cell with a density would show as its density if it held one fluid only: the
    /// pressure of the model, which differs from that of the density where the fluids meet.
    pub(crate) fn density_of_pressure<R: Float, D: Scheme<R>>(
        p: &Phases<R, D>,
        r: [i32; 3],
        rho: f64,
    ) -> f64 {
        let phi = p.order.rho_u(r).0.to_f64();
        1.0 + 3.0 * (p.settings.pressure(rho, phi) - p.settings.pressure(1.0, 1.0))
    }

    fn second_share<R: Float, D: Scheme<R>>(&self, s: &Setup, p: &Phases<R, D>) -> f64 {
        let g = &s.geometry;
        let cells = || g.grid().iter().filter(|&r| g.get(r) == FLUID);
        // the order parameter itself, which the model conserves
        let sum: f64 = cells()
            .map(|r| 0.5 - 0.5 * p.order.rho_u(r).0.to_f64())
            .sum();
        sum / cells().count().max(1) as f64
    }

    pub(crate) fn step_phases<R: Float, D: Scheme<R>>(
        &self,
        flow: &mut SuperLattice<R, D>,
        p: &mut Phases<R, D>,
    ) -> Result<(), CaseError> {
        p.order.step();
        Ok(p.coupling.apply(flow, &mut p.order)?)
    }

    pub(crate) fn fluids_report<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        p: &Phases<R, D>,
    ) -> FluidsReport {
        FluidsReport {
            share_at_start: p.share_at_start,
            share: self.second_share(s, p),
        }
    }
}
