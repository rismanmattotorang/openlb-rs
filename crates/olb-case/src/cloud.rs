// SPDX-License-Identifier: GPL-3.0-or-later
//! Small particles in a case.

use crate::preflight::{FIRST_OPENING, FLUID, Setup};
use crate::{Case, CaseError, invalid};
use olb_core::Float;
use olb_core::units::{Acceleration, Time};
use olb_descriptor::Descriptor;
use olb_lattice::SuperLattice;
use olb_particles::{Drag, Particle, Particles, Place, State};
use std::io::Write;
use std::path::Path;

/// What became of the particles of a case.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleReport {
    /// How many started.
    pub count: usize,
    /// Still on their way.
    pub moving: usize,
    /// On walls and obstacles.
    pub deposited: usize,
    /// Gone through every opening, in the order of the case.
    pub escaped: Vec<usize>,
}

/// The particles of a running case.
pub(crate) struct Swarm {
    cloud: Option<Particles>,
    release: u64,
}

/// A point of the sequence of Halton in the unit cube: evenly spread, and the same in every
/// run.
fn halton(k: usize) -> [f64; 3] {
    [2, 3, 5].map(|base| {
        let (mut k, mut part, mut x) = (k + 1, 1.0, 0.0);
        while k > 0 {
            part /= base as f64;
            x += part * (k % base) as f64;
            k /= base;
        }
        x
    })
}

impl Case {
    pub(crate) fn validate_cloud(&self) -> Result<(), CaseError> {
        let Some(p) = &self.particles else {
            return Ok(());
        };
        let dim = self.dim();
        let numbers = [p.radius, p.density, self.physics.density];
        let sound = p.from.len() == dim
            && p.to.len() == dim
            && (p.from.iter().zip(&p.to)).all(|(a, b)| a.is_finite() && a <= b)
            && numbers.iter().all(|x| x.is_finite() && *x > 0.0)
            && p.release.is_finite()
            && p.release >= 0.0;
        if !sound {
            return invalid(format!(
                "particles: a radius and a density above zero, and a box with {dim} coordinates each, from below to"
            ));
        }
        if p.count == 0 || p.count > 10_000_000 {
            return invalid("particles: from 1 to 10 million");
        }
        if self.rheology.is_some() || self.liquid.is_some() || self.refine.is_some() {
            return invalid("particles: not with rheology, a liquid or a finer grid");
        }
        Ok(())
    }

    /// Position in cells.
    pub(crate) fn cell_position(&self, s: &Setup, x: [f64; 3]) -> [f64; 3] {
        let g = s.geometry.grid();
        let (dx, origin) = (g.dx().si(), g.origin().si());
        std::array::from_fn(|d| {
            if d < self.dim() {
                (x[d] - origin[d]) / dx
            } else {
                0.0
            }
        })
    }

    /// What is at a place, for a sphere with a radius, all in cells. A wall that bounces back
    /// lies half a cell before its cells, as for the fluid; the other walls of the domain lie on
    /// their cells. Obstacles and vessels count from half a cell before their cells.
    fn place(&self, s: &Setup, p: [f64; 3], radius: f64) -> Place {
        let g = &s.geometry;
        let size = g.grid().size();
        let periodic = g.grid().periodic();
        // a wall of the domain that lies on its cells
        let on_cells = |d: usize, upper: bool| {
            let open = |o: &crate::model::Opening| o.face.axis() == d && o.face.upper() == upper;
            d < self.dim()
                && !periodic[d]
                && self.overhang(d)[usize::from(upper)] == 0.0
                && !self.opening.iter().any(open)
        };
        let at = |p: [f64; 3]| -> Option<u16> {
            let r: [i32; 3] = std::array::from_fn(|d| {
                let (r, last) = (p[d].round() as i32, size[d] as i32 - 1);
                if r == 0 && p[d] >= 0.0 && on_cells(d, false) {
                    1
                } else if r == last && p[d] <= f64::from(last) && on_cells(d, true) {
                    last - 1
                } else {
                    r
                }
            });
            let inside = (0..3).all(|d| periodic[d] || (0..size[d] as i32).contains(&r[d]));
            inside.then(|| g.get(r))
        };
        let of = |m: Option<u16>| match m {
            Some(FLUID) => Place::Fluid,
            Some(m)
                if m >= FIRST_OPENING && ((m - FIRST_OPENING) as usize) < self.opening.len() =>
            {
                Place::Opening(u32::from(m - FIRST_OPENING))
            }
            _ => Place::Wall,
        };
        let here = of(at(p));
        if here != Place::Fluid {
            return here;
        }
        let touches = (0..self.dim())
            .flat_map(|d| [-radius, radius].map(|e| (d, e)))
            .any(|(d, e)| {
                let mut q = p;
                q[d] += e;
                of(at(q)) == Place::Wall
            });
        if touches { Place::Wall } else { Place::Fluid }
    }

    pub(crate) fn swarm(&self, s: &Setup, resumed: bool) -> Result<Option<Swarm>, CaseError> {
        let Some(p) = &self.particles else {
            return Ok(None);
        };
        if resumed || s.processes.size() > 1 {
            return invalid(
                "a case with particles runs in one process, and can neither resume nor start from a prediction",
            );
        }
        let release = s.converter.lattice_time(Time::new(p.release)) as u64;
        Ok(Some(Swarm {
            cloud: None,
            release,
        }))
    }

    /// The particles at their start: at rest in the fluid around them.
    fn release<R: Float, D: Descriptor>(&self, s: &Setup, flow: &SuperLattice<R, D>) -> Particles {
        let p = self.particles.as_ref().expect("a case with particles");
        let c = &s.converter;
        let dx = c.dx().si();
        let radius = p.radius / dx;
        let mut all = Vec::with_capacity(p.count);
        // points in walls are left out; a box without fluid gives no particles
        for k in 0..p.count.saturating_mul(64) {
            if all.len() == p.count {
                break;
            }
            let h = halton(k);
            let x = std::array::from_fn(|d| match d < self.dim() {
                true => p.from[d] + h[d] * (p.to[d] - p.from[d]),
                false => 0.0,
            });
            let at = self.cell_position(s, x);
            if self.place(s, at, radius) == Place::Fluid {
                let near = at.map(|x| x.round() as i32);
                let u = flow.rho_u(near).1.map(|u| u.to_f64());
                all.push(Particle::new(
                    at,
                    u,
                    radius,
                    p.density / self.physics.density,
                ));
            }
        }
        let viscosity = c.viscosity().si() / c.conversion_viscosity().si();
        let mut cloud = Particles::new(all, viscosity);
        cloud.gravity =
            (self.physics.gravity).map(|g| c.lattice_acceleration(Acceleration::new(g)));
        if p.stokes {
            cloud.drag = Drag::Stokes;
        }
        cloud
    }

    /// After a step of the flow.
    pub(crate) fn move_particles<R: Float, D: Descriptor>(
        &self,
        s: &Setup,
        swarm: &mut Swarm,
        flow: &SuperLattice<R, D>,
    ) {
        if swarm.cloud.is_none() && flow.steps() > swarm.release {
            swarm.cloud = Some(self.release(s, flow));
            return;
        }
        let Some(cloud) = &mut swarm.cloud else {
            return;
        };
        cloud.step(flow, |p, radius| self.place(s, p, radius));
        let grid = s.geometry.grid();
        let (size, periodic) = (grid.size(), grid.periodic());
        for p in &mut cloud.particles {
            for d in (0..self.dim()).filter(|&d| periodic[d]) {
                let n = size[d] as f64;
                p.position[d] = (p.position[d] + 0.5).rem_euclid(n) - 0.5;
            }
        }
    }

    pub(crate) fn particle_report(&self, swarm: &Swarm) -> ParticleReport {
        let empty = Vec::new();
        let all = swarm.cloud.as_ref().map_or(&empty, |c| &c.particles);
        let mut escaped = vec![0; self.opening.len()];
        for p in all {
            if let State::Escaped(k) = p.state {
                escaped[k as usize] += 1;
            }
        }
        let deposited = |p: &&Particle| matches!(p.state, State::Deposited(_));
        ParticleReport {
            count: all.len(),
            moving: all.iter().filter(|p| p.state == State::Moving).count(),
            deposited: all.iter().filter(deposited).count(),
            escaped,
        }
    }

    /// Positions in m, velocities in m/s and what became of every particle.
    pub(crate) fn write_particles(
        &self,
        s: &Setup,
        swarm: &Swarm,
        path: &Path,
    ) -> Result<(), CaseError> {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(file, "x,y,z,u,v,w,state,step_or_opening")?;
        let g = s.geometry.grid();
        let (dx, origin) = (g.dx().si(), g.origin().si());
        for p in swarm.cloud.iter().flat_map(|c| &c.particles) {
            let x: [f64; 3] = std::array::from_fn(|d| origin[d] + dx * p.position[d]);
            let u = p.velocity.map(|u| s.converter.phys_velocity(u).si());
            let (state, more) = match p.state {
                State::Moving => ("moving", String::new()),
                State::Deposited(step) => ("deposited", step.to_string()),
                State::Escaped(k) => ("escaped", k.to_string()),
            };
            writeln!(
                file,
                "{},{},{},{},{},{},{state},{more}",
                x[0], x[1], x[2], u[0], u[1], u[2]
            )?;
        }
        Ok(())
    }
}
