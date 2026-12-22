// SPDX-License-Identifier: GPL-3.0-or-later
//! The time loop.

use crate::model::{Lattice, Method, Model, Precision, Profile, Reference};
use crate::preflight::{FIRST_OPENING, FLUID, Setup, WALL};
use crate::{Case, CaseError};
use olb_boundary::{set_boundary, set_bulk};
use olb_cell::Params;
use olb_core::Float;
use olb_core::units::{Acceleration, Pressure, Velocity};
use olb_descriptor::{D2Q9, D3Q19, D3Q27, NavierStokes};
use olb_dynamics::{Bgk, ConstRhoBgk, ForcedTrt, Guo, Rlb, SmagorinskyBgk, Trt};
use olb_functors::{ErrorNorms, GHIA_RE100, poiseuille_plane};
use olb_io::{Context, Field, VtiWriter};
use olb_lattice::{LatticeSpec, Order, SuperLattice};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// How to run a case. None of these settings changes the numerical result.
#[derive(Clone, Debug)]
pub struct Options {
    /// Number of blocks; one per thread is a good choice.
    pub blocks: usize,
    /// Directory for `<name>.vti` and `<name>.ckpt`.
    pub output: Option<PathBuf>,
    /// Checkpoint to continue from.
    pub resume: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            blocks: 1,
            output: None,
            resume: None,
        }
    }
}

/// State of a running simulation.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    /// Completed steps.
    pub step: u64,
    /// Steps until the end of the run.
    pub steps: u64,
    /// Average density in lattice units.
    pub average_rho: f64,
    /// Largest velocity in lattice units.
    pub max_u: f64,
    /// Relative change of the kinetic energy over the last interval.
    pub residual: f64,
}

/// Result of a run.
#[derive(Clone, Debug)]
pub struct Report {
    /// Completed steps, including those before a restart.
    pub steps: u64,
    /// Did the residual reach the requested value?
    pub converged: bool,
    /// Relative change of the kinetic energy over the last interval.
    pub residual: f64,
    /// Relative error against the reference of the case.
    pub error: Option<ErrorNorms>,
    /// Wall-clock time of the time loop.
    pub elapsed: Duration,
    /// Million updates of non-solid cells per second.
    pub mlups: f64,
    /// Written files.
    pub files: Vec<PathBuf>,
}

impl Case {
    /// Run the case. `progress` is called once per interval.
    // Not generic over the callback: otherwise every caller would compile all kernels again.
    pub fn run(&self, o: &Options, p: &mut dyn FnMut(&Progress)) -> Result<Report, CaseError> {
        match self.precision {
            Precision::F64 => self.with_lattice::<f64>(o, p),
            Precision::F32 => self.with_lattice::<f32>(o, p),
        }
    }

    fn with_lattice<R: Float>(
        &self,
        o: &Options,
        p: &mut dyn FnMut(&Progress),
    ) -> Result<Report, CaseError> {
        match self.lattice {
            Lattice::D2Q9 => self.simulate::<R, D2Q9>(o, p),
            Lattice::D3Q19 => self.simulate::<R, D3Q19>(o, p),
            Lattice::D3Q27 => self.simulate::<R, D3Q27>(o, p),
        }
    }

    /// An empty lattice with the collision model of the case.
    fn lattice<R: Float, D: NavierStokes>(
        &self,
        spec: LatticeSpec,
        params: Params<R>,
    ) -> Result<SuperLattice<R, D>, CaseError> {
        Ok(match (self.numerics.collision, self.forced()) {
            (Model::Bgk, false) => SuperLattice::new(Bgk, spec, params),
            (Model::Bgk, true) => SuperLattice::new(Guo::<Bgk>::default(), spec, params),
            (Model::Trt, false) => SuperLattice::new(Trt, spec, params),
            (Model::Trt, true) => SuperLattice::new(ForcedTrt, spec, params),
            (Model::SmagorinskyBgk, false) => SuperLattice::new(SmagorinskyBgk, spec, params),
            (Model::SmagorinskyBgk, true) => {
                SuperLattice::new(Guo::<SmagorinskyBgk>::default(), spec, params)
            }
            // the check refuses forces for these two
            (Model::ConstRhoBgk, _) => SuperLattice::new(ConstRhoBgk, spec, params),
            (Model::Rlb, _) => SuperLattice::new(Rlb, spec, params),
        }?)
    }

    /// Position between two opposite walls: 0 and 1 are where the velocity vanishes.
    fn between_walls(&self, s: &Setup, r: [i32; 3], axis: usize) -> f64 {
        let last = (s.geometry.grid().size()[axis] - 1) as f64;
        // bounce-back puts the wall half a cell into the fluid
        let inset = if self.domain.walls == Method::BounceBack {
            0.5
        } else {
            0.0
        };
        (f64::from(r[axis]) - inset) / (last - 2.0 * inset)
    }

    fn build<R: Float, D: NavierStokes>(&self, s: &Setup) -> Result<SuperLattice<R, D>, CaseError> {
        let (c, g) = (&s.converter, &s.geometry);
        let mut params = Params::new(R::from_f64(c.omega()));
        params.smagorinsky = R::from_f64(self.numerics.smagorinsky);
        params.magic = R::from_f64(self.numerics.magic);
        let mut lattice = self.lattice::<R, D>(g.grid().into(), params)?;
        lattice.order = Order::Deterministic;
        set_bulk(&mut lattice, g, FLUID);
        set_boundary::<Bgk, _, _>(&mut lattice, g, WALL, self.walls())?;
        for (k, o) in self.opening.iter().enumerate() {
            let material = FIRST_OPENING + k as u16;
            if let Some(v) = o.velocity {
                set_boundary::<Bgk, _, _>(&mut lattice, g, material, o.boundary())?;
                lattice.define_velocity(|r| {
                    let shape = match o.profile {
                        Profile::Uniform => 1.0,
                        Profile::Parabolic => (0..self.dim())
                            .filter(|&a| a != o.face.axis() && !g.grid().periodic()[a])
                            .map(|a| self.between_walls(s, r, a))
                            .map(|x| 4.0 * x * (1.0 - x))
                            .product(),
                    };
                    let u = |d: usize| R::from_f64(c.lattice_velocity(Velocity::new(v[d] * shape)));
                    (g.get(r) == material).then(|| [u(0), u(1), u(2)])
                });
            } else if let Some(p) = o.pressure {
                set_boundary::<Bgk, _, _>(&mut lattice, g, material, o.boundary())?;
                let rho = R::from_f64(c.density_from_pressure(Pressure::new(p)));
                lattice.define_density(|r| (g.get(r) == material).then_some(rho));
            }
        }
        if self.forced() {
            let a = self.physics.acceleration;
            let f = a.map(|a| R::from_f64(c.lattice_acceleration(Acceleration::new(a))));
            lattice.define_force(|_| f);
        }
        lattice.define_equilibrium(|_| (R::one(), [R::zero(); 3]));
        lattice.initialize();
        Ok(lattice)
    }

    fn simulate<R: Float, D: NavierStokes>(
        &self,
        o: &Options,
        progress: &mut dyn FnMut(&Progress),
    ) -> Result<Report, CaseError> {
        let s = self.setup(o.blocks)?;
        let mut lattice = self.build::<R, D>(&s)?;
        let mut context = Context {
            fingerprint: self.fingerprint(),
            interval_energy: 0.0,
        };
        if let Some(path) = &o.resume {
            let file = BufReader::new(File::open(path)?);
            context = olb_io::load(&mut lattice, context.fingerprint, file)?;
        }
        let steps = self.steps(&s.converter);
        let interval = s
            .converter
            .lattice_time(olb_core::units::Time::new(self.run.interval))
            .max(1) as u64;
        let (first, start) = (lattice.steps(), Instant::now());
        let (mut residual, mut converged) = (f64::INFINITY, false);
        while lattice.steps() < steps && !converged {
            if (lattice.steps() + 1) % interval != 0 && lattice.steps() + 1 != steps {
                lattice.step();
                continue;
            }
            lattice.step_with_statistics();
            let t = lattice.statistics();
            // a NaN fails the first test; the second catches growth before it overflows
            let sound = (t.average_rho - 1.0).abs() < 1.0 && t.max_u < 1.0;
            if !sound {
                return Err(CaseError::Diverged {
                    step: lattice.steps(),
                });
            }
            // The last interval of a run may be incomplete; its change says nothing.
            if lattice.steps().is_multiple_of(interval) {
                let change = (t.average_energy - context.interval_energy).abs();
                residual = change / t.average_energy.max(f64::MIN_POSITIVE);
                context.interval_energy = t.average_energy;
                converged = self.run.residual.is_some_and(|e| residual < e);
            }
            progress(&Progress {
                step: lattice.steps(),
                steps,
                average_rho: t.average_rho,
                max_u: t.max_u,
                residual,
            });
        }
        let elapsed = start.elapsed();
        let updates = lattice.statistics().cells as f64 * (lattice.steps() - first) as f64;
        let mut files = Vec::new();
        if let Some(dir) = &o.output {
            std::fs::create_dir_all(dir)?;
            let vti = dir.join(format!("{}.vti", self.name));
            self.write_image(&s, &lattice, &vti)?;
            let checkpoint = dir.join(format!("{}.ckpt", self.name));
            olb_io::save(
                &lattice,
                &context,
                BufWriter::new(File::create(&checkpoint)?),
            )?;
            files.extend([vti, checkpoint]);
        }
        Ok(Report {
            steps: lattice.steps(),
            converged,
            residual,
            error: self.error(&s, &lattice),
            elapsed,
            mlups: updates / elapsed.as_secs_f64().max(1e-9) / 1e6,
            files,
        })
    }

    fn write_image<R: Float, D: NavierStokes>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
        path: &std::path::Path,
    ) -> Result<(), CaseError> {
        let (g, c) = (s.geometry.grid(), &s.converter);
        let (mut velocity, mut pressure) = (Vec::new(), Vec::new());
        for r in g.iter() {
            let (rho, u) = lattice.rho_u(r);
            velocity.push(u.map(|u| c.phys_velocity(u.to_f64()).si() as f32));
            pressure.push(c.pressure_from_density(rho.to_f64()).si() as f32);
        }
        let writer = VtiWriter {
            size: g.size(),
            origin: g.origin().0,
            spacing: g.dx(),
        };
        let fields = [
            Field::Vector("velocity", velocity),
            Field::Scalar("pressure", pressure),
            Field::Material(s.geometry.materials().to_vec()),
        ];
        writer.write(BufWriter::new(File::create(path)?), &fields)?;
        Ok(())
    }

    fn error<R: Float, D: NavierStokes>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
    ) -> Option<ErrorNorms> {
        let (g, c) = (&s.geometry, &s.converter);
        let velocity = |r| lattice.rho_u(r).1.map(|u| c.phys_velocity(u.to_f64()).si());
        let size = g.grid().size();
        match self.reference? {
            Reference::Poiseuille => {
                let inset = if self.domain.walls == Method::BounceBack {
                    1.0
                } else {
                    0.0
                };
                let height = g.grid().dx() * ((size[1] - 1) as f64 - inset);
                let exact = |y: f64| match self.inflow() {
                    Some(peak) => peak.si() * 4.0 * y * (1.0 - y),
                    None => {
                        let a = Acceleration::new(self.physics.acceleration[0]);
                        poiseuille_plane(height * y, height, a, c.viscosity()).si()
                    }
                };
                ErrorNorms::relative(g.grid().iter().filter(|&r| g.get(r) == FLUID).map(|r| {
                    let u = velocity(r);
                    ([u[0], u[1]], [exact(self.between_walls(s, r, 1)), 0.0])
                }))
            }
            Reference::GhiaRe100 => {
                let (nx, ny) = (size[0], size[1]);
                let lid = c.char_velocity().si();
                // u on the vertical centre line; for even sizes between two columns
                let column = |y: i32| {
                    let at = |x: usize| velocity([x as i32, y, 0])[0];
                    0.5 * (at((nx - 1) / 2) + at(nx / 2)) / lid
                };
                let interior = GHIA_RE100.iter().filter(|(y, _)| *y > 0.0 && *y < 1.0);
                ErrorNorms::relative(interior.map(|&(y, u)| {
                    let p = y * (ny - 1) as f64;
                    let k = (p as usize).min(ny - 2);
                    let w = p - k as f64;
                    (
                        [(1.0 - w) * column(k as i32) + w * column(k as i32 + 1)],
                        [u],
                    )
                }))
            }
        }
    }
}
