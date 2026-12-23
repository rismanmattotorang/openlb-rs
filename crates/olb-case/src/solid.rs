// SPDX-License-Identifier: GPL-3.0-or-later
//! Rigid bodies in a case.

use crate::model::Model;
use crate::preflight::Setup;
use crate::{Case, CaseError, invalid};
use olb_core::Float;
use olb_core::units::{Acceleration, Velocity};
use olb_couplings::{Ball, Bodies, Body, Brick, Disc};
use olb_descriptor::NavierStokes;
use olb_lattice::SuperLattice;
use std::fmt::Write as _;
use std::path::Path;

/// A body at the end of a run, in SI units. In two dimensions force and torque are per metre
/// of depth.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyReport {
    /// Centre of mass, m.
    pub position: [f64; 3],
    /// Velocity, m/s.
    pub velocity: [f64; 3],
    /// Angular velocity, rad/s.
    pub spin: [f64; 3],
    /// Force of the fluid during the last step, N.
    pub force: [f64; 3],
    /// Torque of the fluid about the centre of mass during the last step, N m.
    pub torque: [f64; 3],
}

/// The bodies of a running case and their paths.
pub(crate) struct Solids {
    pub bodies: Bodies,
    table: String,
}

impl Case {
    pub(crate) fn validate_bodies(&self) -> Result<(), CaseError> {
        if self.body.is_empty() {
            return Ok(());
        }
        if self.body.len() > 1000 {
            return invalid("body: at most 1000");
        }
        for (k, b) in self.body.iter().enumerate() {
            let shape = match (b.radius, b.size) {
                (Some(r), None) => r.is_finite() && r > 0.0,
                (None, Some(s)) => (0..self.dim()).all(|d| s[d].is_finite() && s[d] > 0.0),
                _ => false,
            };
            if !shape || !b.center.iter().all(|x| x.is_finite()) {
                return invalid(format!("body {k}: a center, and either a radius or a size"));
            }
            let driven = b.velocity.is_some() || b.spin.is_some();
            let numbers = b.velocity.iter().chain(&b.spin).flatten();
            let sound = numbers.chain(&b.density).all(|x| x.is_finite())
                && b.density.is_none_or(|d| d > 0.0)
                && b.density.is_some() != driven;
            if !sound {
                return invalid(format!(
                    "body {k}: either a density, for a free body, or a velocity or a spin, for a driven one"
                ));
            }
        }
        let other = self.rheology.is_some()
            || self.heat.is_some()
            || self.liquid.is_some()
            || self.refine.is_some()
            || self.particles.is_some();
        if other || self.numerics.collision != Model::Bgk || self.forced() {
            return invalid(
                "body: with the collision model bgk only, and not with an acceleration, rheology, heat, a liquid, particles or a finer grid",
            );
        }
        Ok(())
    }

    pub(crate) fn has_bodies(&self) -> bool {
        !self.body.is_empty()
    }

    pub(crate) fn solids(&self, s: &Setup, resumed: bool) -> Result<Option<Solids>, CaseError> {
        if self.body.is_empty() {
            return Ok(None);
        }
        if resumed {
            return invalid("a case with bodies can neither resume nor start from a prediction");
        }
        let c = &s.converter;
        let (dx, dt, flat) = (c.dx().si(), c.dt().si(), self.dim() == 2);
        let all = self.body.iter().map(|b| {
            let at = self.cell_position(s, b.center);
            let velocity = b.velocity.unwrap_or_default();
            let velocity = velocity.map(|u| c.lattice_velocity(Velocity::new(u)));
            let spin = b.spin.unwrap_or_default().map(|w| w * dt);
            let density = b.density.map(|d| d / self.physics.density);
            macro_rules! body {
                ($shape:expr) => {
                    match density {
                        Some(density) => Body::new($shape, density, at),
                        None => Body::driven($shape, at, velocity, spin),
                    }
                };
            }
            match (b.radius, b.size) {
                (Some(r), _) if flat => body!(Disc(r / dx)),
                (Some(r), _) => body!(Ball(r / dx)),
                (_, Some(size)) => body!(Brick(size.map(|e| 0.5 * e / dx))),
                _ => unreachable!("checked by validate_bodies"),
            }
        });
        let mut bodies = Bodies::new(all.collect());
        bodies.gravity =
            (self.physics.gravity).map(|g| c.lattice_acceleration(Acceleration::new(g)));
        let table = "time,body,x,y,z,u,v,w,spin_x,spin_y,spin_z\n".to_string();
        Ok(Some(Solids { bodies, table }))
    }

    pub(crate) fn body_reports(&self, s: &Setup, solids: &Solids) -> Vec<BodyReport> {
        let c = &s.converter;
        let g = s.geometry.grid();
        let (dx, dt, origin) = (c.dx().si(), c.dt().si(), g.origin().si());
        // per metre of depth in two dimensions
        let force = c.conversion_force().si() / dx.powi(3 - self.dim() as i32);
        let of = |b: &Body| BodyReport {
            position: std::array::from_fn(|d| match d < self.dim() {
                true => origin[d] + dx * b.position[d],
                false => 0.0,
            }),
            velocity: b.velocity.map(|u| c.phys_velocity(u).si()),
            spin: b.spin.map(|w| w / dt),
            force: b.force.map(|f| f * force),
            torque: b.torque.map(|t| t * force * dx),
        };
        solids.bodies.bodies.iter().map(of).collect()
    }

    /// One line per body for the table of paths.
    pub(crate) fn note_bodies<R: Float, D: NavierStokes>(
        &self,
        s: &Setup,
        solids: &mut Solids,
        flow: &SuperLattice<R, D>,
    ) {
        let time = flow.steps() as f64 * s.converter.dt().si();
        for (k, b) in self.body_reports(s, solids).iter().enumerate() {
            let [x, y, z] = b.position;
            let [u, v, w] = b.velocity;
            let [a, e, i] = b.spin;
            let _ = writeln!(
                solids.table,
                "{time},{k},{x},{y},{z},{u},{v},{w},{a},{e},{i}"
            );
        }
    }

    pub(crate) fn write_bodies(&self, solids: &Solids, path: &Path) -> Result<(), CaseError> {
        Ok(std::fs::write(path, &solids.table)?)
    }
}
