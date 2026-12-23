// SPDX-License-Identifier: GPL-3.0-or-later
//! A liquid with a free surface in a case: where it is at the start.

use crate::model::{Liquid, Method};
use crate::preflight::{FLUID, Setup};
use crate::{Case, CaseError, invalid};
use olb_core::Float;
use olb_core::units::Acceleration;
use olb_couplings::{FreeSurface, SurfaceSettings};
use olb_descriptor::NavierStokes;
use olb_lattice::SuperLattice;

/// The liquid at the start, per cell of the lattice.
pub(crate) struct Pool {
    /// Part of each cell that is liquid.
    pub fill: Vec<f64>,
    /// Liquid above the centre of each cell, in cells.
    pub depth: Vec<f64>,
}

impl Case {
    /// The axis against which the liquid is pushed, and whether that is its positive end.
    fn down(&self) -> Option<(usize, bool)> {
        let a = self.physics.acceleration;
        let mut axes = (0..self.dim()).filter(|&d| a[d] != 0.0);
        match (axes.next(), axes.next()) {
            (Some(d), None) => Some((d, a[d] > 0.0)),
            _ => None,
        }
    }

    pub(crate) fn validate_liquid(&self) -> Result<(), CaseError> {
        let Some(l) = &self.liquid else {
            return Ok(());
        };
        let dim = self.dim();
        let Some((down, _)) = self.down() else {
            return invalid("liquid: physics.acceleration must point along one axis");
        };
        if self.is_periodic_axis(down) {
            return invalid("liquid: the axis of the acceleration cannot be periodic");
        }
        if !self.opening.is_empty() || self.vessel.is_some() || self.heat.is_some() {
            return invalid("liquid: openings, vessels and heat are not possible with a liquid");
        }
        if self.domain.walls != Method::BounceBack || self.obstacle.iter().any(|o| o.curved()) {
            return invalid("liquid: walls and obstacles have to bounce back");
        }
        if l.level.is_none() && l.boxes.is_empty() {
            return invalid("liquid: give a level or a box");
        }
        if l.level.is_some_and(|h| !(h.is_finite() && h > 0.0)) {
            return invalid("liquid.level: a positive height");
        }
        if let Some([amplitude, length]) = l.wave {
            let sound = amplitude.is_finite() && length.is_finite() && length > 0.0;
            if !sound || l.level.is_none() || dim < 2 {
                return invalid("liquid.wave: amplitude and wavelength of a wave on the level");
            }
        }
        if !(l.tension.is_finite() && l.tension >= 0.0) {
            return invalid("liquid.tension: not negative");
        }
        for (k, b) in l.boxes.iter().enumerate() {
            let sound = b.from.len() == dim
                && b.to.len() == dim
                && b.from
                    .iter()
                    .zip(&b.to)
                    .all(|(a, b)| a.is_finite() && a < b);
            if !sound {
                return invalid(format!(
                    "liquid.box {k}: {dim} coordinates each, from below to"
                ));
            }
        }
        Ok(())
    }

    fn is_periodic_axis(&self, axis: usize) -> bool {
        self.domain.periodic.iter().any(|&a| a as usize == axis)
    }

    /// Part of the cell at `r` that the liquid of the case takes at the start.
    fn part(&self, l: &Liquid, s: &Setup, r: [i32; 3]) -> f64 {
        let (dim, grid) = (self.dim(), s.geometry.grid());
        let (dx, origin) = (grid.dx().si(), grid.origin().si());
        let centre: [f64; 3] = std::array::from_fn(|d| origin[d] + f64::from(r[d]) * dx);
        // share of the cell between two planes across an axis
        let between = |d: usize, from: f64, to: f64| {
            let (low, high) = (centre[d] - 0.5 * dx, centre[d] + 0.5 * dx);
            ((to.min(high) - from.max(low)) / dx).clamp(0.0, 1.0)
        };
        let mut part: f64 = 0.0;
        if let (Some(level), Some((down, positive))) = (l.level, self.down()) {
            let across = (0..dim).find(|&d| d != down).unwrap_or(0);
            let wave = l.wave.map_or(0.0, |[amplitude, length]| {
                amplitude * (std::f64::consts::TAU * centre[across] / length).cos()
            });
            let end = self.domain.size[down];
            part = match positive {
                true => between(down, end - level - wave, f64::INFINITY),
                false => between(down, f64::NEG_INFINITY, level + wave),
            };
        }
        for b in &l.boxes {
            let inside = (0..dim).map(|d| between(d, b.from[d], b.to[d]));
            part = part.max(inside.product());
        }
        part
    }

    /// The liquid at the start, if the case has one.
    pub(crate) fn pool<R: Float, D: NavierStokes>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
    ) -> Option<Pool> {
        let (l, (down, positive)) = (self.liquid.as_ref()?, self.down()?);
        let spec = lattice.spec();
        let wet = |r: [i32; 3]| s.geometry.get(r) == FLUID;
        let fill: Vec<f64> = (spec.iter())
            .map(|r| if wet(r) { self.part(l, s, r) } else { 0.0 })
            .collect();
        // from the cell at the far end of the acceleration towards the one it pushes to
        let mut depth = vec![0.0; fill.len()];
        let n = spec.size[down] as i32;
        for (c, r) in spec.iter().enumerate() {
            let first = if positive { 0 } else { n - 1 };
            if r[down] != first {
                continue;
            }
            let mut above = 0.0;
            for k in 0..n {
                let mut q = r;
                q[down] = if positive { k } else { n - 1 - k };
                let cell = if k == 0 { c } else { spec.index(q) };
                depth[cell] = (above + fill[cell] - 0.5).max(0.0);
                above += fill[cell];
            }
        }
        Some(Pool { fill, depth })
    }

    /// Density of a liquid at rest under the acceleration, in lattice units.
    pub(crate) fn weight(&self, s: &Setup) -> f64 {
        let a = self.physics.acceleration.iter().map(|a| a.abs()).sum();
        3.0 * s.converter.lattice_acceleration(Acceleration::new(a))
    }

    /// The free surface of the case on a lattice that has its dynamics, forces and populations.
    pub(crate) fn surface<R: Float, D: NavierStokes>(
        &self,
        s: &Setup,
        lattice: &mut SuperLattice<R, D>,
    ) -> Result<Option<FreeSurface<R>>, CaseError> {
        let (Some(l), Some(pool)) = (&self.liquid, self.pool(s, lattice)) else {
            return Ok(None);
        };
        let (dx, dt) = (s.geometry.grid().dx().si(), s.converter.dt().si());
        let settings = SurfaceSettings {
            tension: l.tension * dt * dt / (self.physics.density * dx.powi(3)),
            ..SurfaceSettings::default()
        };
        let spec = lattice.spec().clone();
        let surface = FreeSurface::new(lattice, settings, |r| pool.fill[spec.index(r)])?;
        // what the surface changed has to reach the edges of the blocks
        lattice.initialize();
        Ok(Some(surface))
    }
}
