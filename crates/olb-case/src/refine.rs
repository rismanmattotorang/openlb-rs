// SPDX-License-Identifier: GPL-3.0-or-later
//! A case with a finer grid in a box.

use crate::fluid::Scheme;
use crate::model::Lattice;
use crate::observe::Observer;
use crate::preflight::{FLUID, Setup};
use crate::runner::{Options, Progress, Report};
use crate::{Case, CaseError, invalid};
use olb_core::Float;
use olb_core::units::{Time, Velocity};
use olb_functors::{MomentumExchange, coefficients};
use olb_lattice::{Refined, SuperLattice};
use std::time::Instant;

impl Case {
    pub(crate) fn validate_refine(&self) -> Result<(), CaseError> {
        let Some(part) = &self.refine else {
            return Ok(());
        };
        let dim = self.dim();
        let sound = part.from.len() == dim
            && part.to.len() == dim
            && (part.from.iter().zip(&part.to)).all(|(a, b)| a.is_finite() && a < b);
        if !sound {
            return invalid(format!("refine: {dim} coordinates each, from below to"));
        }
        let other = self.heat.is_some()
            || self.liquid.is_some()
            || self.rheology.is_some()
            || self.vessel.is_some()
            || self.reference.is_some()
            || self.reattachment.is_some();
        if other || self.run.series || self.lattice == Lattice::D3Q27 {
            return invalid(
                "refine: not with heat, a liquid, rheology, a vessel, a reference, a series or D3Q27",
            );
        }
        Ok(())
    }

    /// The cells of the grid that the finer grid replaces: from the first up to, but without,
    /// the last. The box of the case is moved to the nearest faces of cells.
    fn finer_part(&self, s: &Setup) -> Result<([i32; 3], [i32; 3]), CaseError> {
        let (Some(part), g) = (&self.refine, s.geometry.grid()) else {
            return invalid("refine: no box");
        };
        let (dx, origin, size) = (g.dx().si(), g.origin().si(), g.size());
        let face = |x: f64, d: usize| ((x - origin[d]) / dx + 0.5).round() as i32;
        let dim = self.dim();
        let from: [i32; 3] =
            std::array::from_fn(|d| if d < dim { face(part.from[d], d) } else { 0 });
        let to: [i32; 3] = std::array::from_fn(|d| if d < dim { face(part.to[d], d) } else { 1 });
        let fits =
            (0..dim).all(|d| from[d] >= 2 && to[d] <= size[d] as i32 - 2 && to[d] - from[d] >= 6);
        if !fits {
            return invalid(
                "refine: the box needs six cells along every axis and two cells to every end of the domain",
            );
        }
        // where the grids meet there can be nothing but fluid
        let depth = |r: [i32; 3]| {
            (0..dim)
                .map(|d| (r[d] - from[d]).min(to[d] - 1 - r[d]))
                .min()
        };
        let seam = |r: &[i32; 3]| depth(*r).is_some_and(|k| (-1..2).contains(&k));
        if g.iter().filter(seam).any(|r| s.geometry.get(r) != FLUID) {
            return invalid(
                "refine: an obstacle or a wall is closer than two cells to a side of the box",
            );
        }
        Ok((from, to))
    }

    pub(crate) fn simulate_refined<R: Float, D: Scheme<R>>(
        &self,
        o: &Options,
        observer: &mut dyn Observer,
    ) -> Result<Report, CaseError> {
        if o.resume.is_some() || o.start.is_some() || o.processes.size() > 1 {
            return invalid(
                "a case with a finer grid runs in one process, and can neither resume nor start from a prediction",
            );
        }
        let s = self.setup_on(o.blocks, o.processes.clone())?;
        let (from, to) = self.finer_part(&s)?;
        let g = s.geometry.grid();
        let (dx, origin) = (g.dx().si(), g.origin().si());
        let corner =
            |r: [i32; 3]| std::array::from_fn(|d| origin[d] + (f64::from(r[d]) - 0.5) * dx);
        let mut inner = self.clone();
        inner.numerics.resolution *= 2;
        // the same viscosity with half the spacing and half the time step
        inner.numerics.relaxation_time = (self.numerics.relaxation_time).map(|tau| 2.0 * tau - 0.5);
        inner.opening.clear();
        inner.run.start_up = Default::default();
        inner.refine = None;
        inner.window = Some([corner(from), corner(to)]);
        let fine = inner.setup_on(o.blocks, o.processes.clone())?;
        if let Some(f) = &self.force {
            let material = self.material_of(f.obstacle);
            let inside = |r: [i32; 3]| (0..3).all(|d| (from[d]..to[d]).contains(&r[d]));
            if g.iter()
                .any(|r| s.geometry.get(r) == material && !inside(r))
            {
                return invalid("refine: the obstacle whose force is measured must lie in the box");
            }
        }
        let mut grids = Refined::new(self.build::<R, D>(&s)?);
        grids.refine(inner.build::<R, D>(&fine)?, from, to)?;
        let (every, last_change) = self.ramp(&s.converter);
        self.set_inflow(&s, grids.level_mut(0), 0);
        // on the finer grid, in its own units
        let body = self.force.as_ref().map(|f| {
            let dx = fine.converter.dx().si();
            let area = f.area / dx.powi(self.dim() as i32 - 1);
            let velocity = fine.converter.lattice_velocity(Velocity::new(f.velocity));
            let links =
                MomentumExchange::new::<D>(&fine.geometry, inner.material_of(f.obstacle), FLUID);
            (links, velocity, area)
        });
        let measure = |l: &SuperLattice<R, D>| {
            body.as_ref().map(|(links, u, a)| {
                let [drag, lift, _] = coefficients(links.force(l), *u, *a);
                [drag, lift]
            })
        };
        let steps = self.steps(&s.converter);
        let interval = (s.converter.lattice_time(Time::new(self.run.interval))).max(1) as u64;
        let (mut history, mut energy) = (Vec::new(), 0.0);
        let (mut residual, mut converged, mut stopped) = (f64::INFINITY, false, false);
        let start = Instant::now();
        while grids.level(0).steps() < steps && !converged {
            if observer.stop() {
                stopped = true;
                break;
            }
            let now = grids.level(0).steps();
            if now > 0 && now <= last_change && now.is_multiple_of(every) {
                self.set_inflow(&s, grids.level_mut(0), now);
            }
            if now >= last_change {
                history.extend(measure(grids.level(1)));
            }
            let report = (now + 1).is_multiple_of(interval) || now + 1 == steps;
            if !report {
                grids.step(|_, _| {});
                continue;
            }
            grids.step_with_statistics(|_, _| {});
            let (t, inner) = (grids.level(0).statistics(), grids.level(1).statistics());
            let sound =
                |t: &olb_lattice::Statistics| (t.average_rho - 1.0).abs() < 1.0 && t.max_u < 1.0;
            if !(sound(&t) && sound(&inner)) {
                return Err(CaseError::Diverged { step: now + 1 });
            }
            if (now + 1).is_multiple_of(interval) {
                let change = (t.average_energy - energy).abs();
                residual = change / t.average_energy.max(f64::MIN_POSITIVE);
                energy = t.average_energy;
                if t.average_energy == 0.0 {
                    residual = f64::INFINITY;
                }
                converged =
                    now + 1 > last_change && self.run.residual.is_some_and(|e| residual < e);
            }
            observer.progress(&Progress {
                step: now + 1,
                steps,
                average_rho: t.average_rho,
                max_u: t.max_u.max(inner.max_u),
                residual,
                force: measure(grids.level(1)),
            });
            if observer.wants_frame() {
                grids.restrict();
                if let Some(flow) = grids.level(0).view() {
                    observer.frame(self.frame(
                        &s,
                        &flow,
                        &Default::default(),
                        observer.frame_cells(),
                    ));
                }
            }
        }
        let elapsed = start.elapsed();
        grids.restrict();
        let done = grids.level(0).steps();
        let (flow, detail) = (grids.level(0).view(), grids.level(1).view());
        if let Some(flow) = &flow
            && observer.frame_cells() > 0
        {
            observer.frame(self.frame(&s, flow, &Default::default(), observer.frame_cells()));
        }
        let mut files = Vec::new();
        if let (Some(dir), Some(flow), Some(detail)) = (&o.output, &flow, &detail) {
            std::fs::create_dir_all(dir)?;
            let whole = dir.join(format!("{}.vti", self.name));
            let part = dir.join(format!("{}_fine.vti", self.name));
            self.write_image(&s, flow, None, &Default::default(), &whole)?;
            inner.write_image(&fine, detail, None, &Default::default(), &part)?;
            files.extend([whole, part]);
        }
        let cells = grids.level(0).statistics().cells + 2 * grids.level(1).statistics().cells;
        Ok(Report {
            steps: done,
            converged,
            stopped,
            residual,
            viscosity_at_bound: None,
            start: None,
            error: None,
            force: measure(grids.level(1))
                .map(|now| self.force(&s.converter, now, &history, last_change)),
            reattachment: None,
            particles: None,
            bodies: Vec::new(),
            fluids: None,
            wall_shear: None,
            wall_shear_beside: None,
            elapsed,
            mlups: cells as f64 * done as f64 / elapsed.as_secs_f64().max(1e-9) / 1e6,
            files,
        })
    }
}
