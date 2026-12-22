// SPDX-License-Identifier: GPL-3.0-or-later
//! The time loop.

use crate::fluid::{Scheme, Thermal};
use crate::model::{Lattice, Method, Model, Obstacle, Optimiser, Precision, Profile, Reference};
use crate::observe::{Frame, Listener, Observer};
use crate::preflight::{FIRST_OPENING, FLUID, Setup, WALL};
use crate::{Case, CaseError, invalid};
use olb_boundary::{Bouzidi, set_boundary, set_bulk};
use olb_cell::Params;
use olb_core::units::{Acceleration, Length, Pressure, Time, Velocity};
use olb_core::{Float, UnitConverter};
use olb_descriptor::{D2Q9, D3Q19, D3Q27, Descriptor};
use olb_dynamics::Bgk;
use olb_functors::{
    Channel, ErrorNorms, GHIA_RE100, MomentumExchange, Oscillation, coefficients, poiseuille_plane,
};
use olb_io::{Context, Field, VtiWriter, ZarrSeries};
use olb_lattice::{BulkKernel, GeneralisedNewtonian, LatticeSpec, Order, SuperLattice};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// How to run a case. None of these settings changes the flow. After a restart, the
/// oscillation of a force is evaluated from the restart on.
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
    /// Relative change over the last interval: of the kinetic energy or, where that is more,
    /// of the temperature.
    pub residual: f64,
    /// Drag and lift coefficient of the measured obstacle.
    pub force: Option<[f64; 2]>,
}

/// Force on an obstacle over a run.
#[derive(Clone, Copy, Debug)]
pub struct Force {
    /// Drag coefficient (along x) at the end.
    pub drag: f64,
    /// Lift coefficient (along y) at the end.
    pub lift: f64,
    /// Largest drag coefficient over the last periods of the lift.
    pub max_drag: Option<f64>,
    /// The last periods of the lift, with the frequency as Strouhal number
    /// `f · length / velocity`, where the length is `force.length` of the case. `None` if
    /// the lift does not oscillate regularly.
    pub oscillation: Option<Oscillation>,
    /// Step after which the oscillation was observed: the end of the start-up, or a restart.
    pub since: u64,
}

/// Result of a run.
#[derive(Clone, Debug)]
pub struct Report {
    /// Completed steps, including those before a restart.
    pub steps: u64,
    /// Did the residual reach the requested value?
    pub converged: bool,
    /// Did the observer end the run?
    pub stopped: bool,
    /// Relative change over the last interval: of the kinetic energy or, where that is more,
    /// of the temperature.
    pub residual: f64,
    /// Share of the fluid cells whose viscosity is held at a bound that keeps the computation
    /// stable. The plug of a yield-stress fluid belongs there; flowing cells do not. `None`
    /// for a constant viscosity.
    pub viscosity_at_bound: Option<f64>,
    /// Relative error against the reference of the case.
    pub error: Option<ErrorNorms>,
    /// Force on the measured obstacle.
    pub force: Option<Force>,
    /// Distance between a step and the point where the flow returns to the floor, in step
    /// heights.
    pub reattachment: Option<f64>,
    /// Wall-clock time of the time loop.
    pub elapsed: Duration,
    /// Million updates of non-solid cells per second.
    pub mlups: f64,
    /// Written files.
    pub files: Vec<PathBuf>,
}

/// Fields over time.
struct Series {
    dir: PathBuf,
    velocity: ZarrSeries,
    pressure: ZarrSeries,
    temperature: Option<ZarrSeries>,
    time: ZarrSeries,
}

/// Temperature of all cells in lattice units, where the walls span at most one unit.
fn lattice_temperature<R: Float, H: Descriptor>(s: &Setup, t: &Thermal<R, H>) -> Vec<f64> {
    let cells = s.geometry.grid().iter();
    cells.map(|r| t.lattice.rho_u(r).0.to_f64()).collect()
}

/// Temperature of all cells in K.
fn temperature<R: Float, H: Descriptor>(s: &Setup, t: &Thermal<R, H>) -> Vec<f32> {
    let cells = s.geometry.grid().iter();
    // insulated walls store no temperature; the neutral one hides them
    let at = |r| t.scale.kelvin(t.lattice.rho_u(r).0.to_f64()) as f32;
    cells.map(at).collect()
}

impl Case {
    /// Run the case. `progress` is called once per interval.
    pub fn run(&self, o: &Options, p: &mut dyn FnMut(&Progress)) -> Result<Report, CaseError> {
        self.observe(o, &mut Listener(p))
    }

    /// Run the case with an observer, who may look at the flow and end the run.
    // Not generic over the observer: otherwise every caller would compile all kernels again.
    pub fn observe(&self, o: &Options, p: &mut dyn Observer) -> Result<Report, CaseError> {
        match self.precision {
            Precision::F64 => self.with_lattice::<f64>(o, p),
            Precision::F32 => self.with_lattice::<f32>(o, p),
        }
    }

    fn with_lattice<R: Float>(&self, o: &Options, p: &mut dyn Observer) -> Result<Report, CaseError>
    where
        D2Q9: Scheme<R>,
        D3Q19: Scheme<R>,
        D3Q27: Scheme<R>,
    {
        match self.lattice {
            Lattice::D2Q9 => self.simulate::<R, D2Q9>(o, p),
            Lattice::D3Q19 => self.simulate::<R, D3Q19>(o, p),
            Lattice::D3Q27 => self.simulate::<R, D3Q27>(o, p),
        }
    }

    /// An empty lattice with the collision model of the case.
    fn lattice<R: Float, D: Scheme<R>>(
        &self,
        c: &UnitConverter,
        spec: LatticeSpec,
        params: Params<R>,
    ) -> Result<SuperLattice<R, D>, CaseError> {
        let forced = self.forced();
        let kernel: Box<dyn BulkKernel<R, D>> = match self.law(c) {
            Some(rheology) => Box::new(GeneralisedNewtonian { rheology, forced }),
            None => {
                let model = match self.numerics.collision {
                    Model::Bgk => olb_lattice::Model::Bgk,
                    Model::Trt => olb_lattice::Model::Trt,
                    Model::SmagorinskyBgk => olb_lattice::Model::SmagorinskyBgk,
                    Model::ConstRhoBgk => olb_lattice::Model::ConstRhoBgk,
                    Model::Rlb => olb_lattice::Model::Rlb,
                };
                match D::kernel(model, forced) {
                    Some(k) => k,
                    None => return invalid("this collision model has no forced variant"),
                }
            }
        };
        Ok(SuperLattice::with_kernel(kernel, spec, params)?)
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

    fn build<R: Float, D: Scheme<R>>(&self, s: &Setup) -> Result<SuperLattice<R, D>, CaseError> {
        let (c, g) = (&s.converter, &s.geometry);
        let mut params = Params::new(R::from_f64(c.omega()));
        params.smagorinsky = R::from_f64(self.numerics.smagorinsky);
        params.magic = R::from_f64(self.numerics.magic);
        let mut lattice = self.lattice::<R, D>(c, s.lattice.clone(), params)?;
        lattice.order = Order::Deterministic;
        lattice.backend.fast = self.numerics.optimiser == Optimiser::Fast;
        set_bulk(&mut lattice, g, FLUID);
        set_boundary::<Bgk, _, _>(&mut lattice, g, WALL, self.walls())?;
        for (k, o) in self.obstacle.iter().enumerate() {
            let material = self.material_of(k);
            if !o.curved() && material != WALL {
                set_boundary::<Bgk, _, _>(&mut lattice, g, material, self.walls())?;
            }
        }
        for b in &s.bodies {
            let (walls, _) = Bouzidi::new::<D>(g, b.material, FLUID, &*b.surface);
            walls.install(&mut lattice)?;
        }
        for (k, o) in self.opening.iter().enumerate() {
            let material = FIRST_OPENING + k as u16;
            set_boundary::<Bgk, _, _>(&mut lattice, g, material, o.boundary())?;
            if let Some(p) = o.pressure {
                let rho = R::from_f64(c.density_from_pressure(Pressure::new(p)));
                lattice.define_density(|r| (g.get(r) == material).then_some(rho));
            }
        }
        self.set_inflow(s, &mut lattice, 0);
        if self.forced() {
            // buoyancy replaces it after the first step
            let a = self.physics.acceleration;
            let f = a.map(|a| R::from_f64(c.lattice_acceleration(Acceleration::new(a))));
            lattice.define_force(|_| f);
        }
        lattice.define_equilibrium(|_| (R::one(), [R::zero(); 3]));
        lattice.initialize();
        Ok(lattice)
    }

    /// Steps between two changes of the inflow during the start-up, and the last change.
    fn ramp(&self, c: &UnitConverter) -> (u64, u64) {
        let steps = c.lattice_time(Time::new(self.run.start_up)) as u64;
        let every = (steps / 1000).max(1);
        (every, steps.next_multiple_of(every))
    }

    /// Prescribe the velocity of the openings as it is at a step.
    ///
    /// Upstream: PolynomialStartScale in src/functors/analytical/analyticalF.hh @ 11b5b76e
    fn set_inflow<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &mut SuperLattice<R, D>,
        step: u64,
    ) {
        let (c, g) = (&s.converter, &s.geometry);
        let (_, last) = self.ramp(c);
        let scale = if step < last {
            let x = step as f64 / last as f64;
            x * x * x * (10.0 + x * (6.0 * x - 15.0))
        } else {
            1.0
        };
        for (k, o) in self.opening.iter().enumerate() {
            let material = FIRST_OPENING + k as u16;
            if let Some(v) = o.velocity {
                let own = || g.grid().iter().filter(|&r| g.get(r) == material);
                // an obstacle may cover a part of the face: the profile spans the rest
                let span: [[i32; 2]; 3] = std::array::from_fn(|a| {
                    own().fold([i32::MAX, i32::MIN], |[lo, hi], r| {
                        [lo.min(r[a]), hi.max(r[a])]
                    })
                });
                // distance of the wall from the outermost cell of the opening
                let gap = if self.domain.walls == Method::BounceBack {
                    0.5
                } else {
                    1.0
                };
                let across = |r: [i32; 3], a: usize| {
                    let [lo, hi] = span[a].map(f64::from);
                    (f64::from(r[a]) - lo + gap) / (hi - lo + 2.0 * gap)
                };
                lattice.define_velocity(|r| {
                    if g.get(r) != material {
                        return None;
                    }
                    let shape = match o.profile {
                        Profile::Uniform => 1.0,
                        Profile::Parabolic => (0..self.dim())
                            .filter(|&a| a != o.face.axis() && !g.grid().periodic()[a])
                            .map(|a| across(r, a))
                            .map(|x| 4.0 * x * (1.0 - x))
                            .product(),
                    } * scale;
                    Some(v.map(|v| R::from_f64(c.lattice_velocity(Velocity::new(v * shape)))))
                });
            }
        }
    }

    fn simulate<R: Float, D: Scheme<R>>(
        &self,
        o: &Options,
        observer: &mut dyn Observer,
    ) -> Result<Report, CaseError> {
        let s = self.setup(o.blocks)?;
        let mut lattice = self.build::<R, D>(&s)?;
        let mut heat = self.thermal::<R, D::Heat>(&s)?;
        let mut context = Context {
            fingerprint: self.fingerprint(),
            interval_energy: 0.0,
        };
        if let Some(path) = &o.resume {
            let mut file = BufReader::new(File::open(path)?);
            context = olb_io::load(&mut lattice, context.fingerprint, &mut file)?;
            if let Some(t) = &mut heat {
                olb_io::load(&mut t.lattice, context.fingerprint, &mut file)?;
                // force and velocity follow from the two states, as at the end of a step
                t.coupling.apply(&mut lattice, &mut t.lattice)?;
            }
        }
        let (every, last_change) = self.ramp(&s.converter);
        // a resumed run continues with the velocity that was in force when it stopped
        let changed = lattice.steps() / every * every;
        self.set_inflow(&s, &mut lattice, changed.min(last_change));
        let body = self.force.as_ref().map(|f| {
            let dx = s.converter.dx().si();
            let area = f.area / dx.powi(self.dim() as i32 - 1);
            let velocity = s.converter.lattice_velocity(Velocity::new(f.velocity));
            let links =
                MomentumExchange::new::<D>(&s.geometry, self.material_of(f.obstacle), FLUID);
            (links, velocity, area)
        });
        let measure = |l: &SuperLattice<R, D>| {
            let of = |(links, u, a): &(MomentumExchange, f64, f64)| {
                let [drag, lift, _] = coefficients(links.force(l), *u, *a);
                [drag, lift]
            };
            body.as_ref().map(of)
        };
        let mut series = self.series(&s, o)?;
        let mut history = Vec::new();
        let steps = self.steps(&s.converter);
        let interval = s
            .converter
            .lattice_time(Time::new(self.run.interval))
            .max(1) as u64;
        let (first, start) = (lattice.steps(), Instant::now());
        let (mut residual, mut converged) = (f64::INFINITY, false);
        // the temperature at the end of the last complete interval, if that is known
        let mut warmth = heat
            .as_ref()
            .filter(|_| first.is_multiple_of(interval))
            .map(|t| lattice_temperature(&s, t));
        let mut stopped = false;
        while lattice.steps() < steps && !converged {
            if observer.stop() {
                stopped = true;
                break;
            }
            let now = lattice.steps();
            if now > 0 && now <= last_change && now.is_multiple_of(every) {
                self.set_inflow(&s, &mut lattice, now);
            }
            if now >= last_change {
                history.extend(measure(&lattice));
            }
            let report = (now + 1).is_multiple_of(interval) || now + 1 == steps;
            if report {
                lattice.step_with_statistics();
            } else {
                lattice.step();
            }
            if let Some(t) = &mut heat {
                t.lattice.step();
                t.coupling.apply(&mut lattice, &mut t.lattice)?;
            }
            if !report {
                continue;
            }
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
                if let Some(t) = &heat {
                    // in a fluid at rest, or one that settles early, only this shows the heat
                    let now = lattice_temperature(&s, t);
                    let change = warmth.as_ref().map_or(f64::INFINITY, |old| {
                        let sum: f64 = old.iter().zip(&now).map(|(a, b)| (a - b).powi(2)).sum();
                        (sum / now.len() as f64).sqrt()
                    });
                    residual = residual.max(change);
                    warmth = Some(now);
                } else if t.average_energy == 0.0 {
                    // nothing has moved yet
                    residual = f64::INFINITY;
                }
                let steady = lattice.steps() > last_change;
                converged = steady && self.run.residual.is_some_and(|e| residual < e);
            }
            if let Some(series) = &mut series {
                self.write_entry(&s, &lattice, heat.as_ref(), series)?;
            }
            observer.progress(&Progress {
                step: lattice.steps(),
                steps,
                average_rho: t.average_rho,
                max_u: t.max_u,
                residual,
                force: measure(&lattice),
            });
            if observer.wants_frame() {
                observer.frame(self.frame(&s, &lattice, observer.frame_cells()));
            }
        }
        if observer.frame_cells() > 0 {
            observer.frame(self.frame(&s, &lattice, observer.frame_cells()));
        }
        let elapsed = start.elapsed();
        let updates = lattice.statistics().cells as f64 * (lattice.steps() - first) as f64;
        let mut files = Vec::new();
        if let Some(dir) = &o.output {
            std::fs::create_dir_all(dir)?;
            let vti = dir.join(format!("{}.vti", self.name));
            self.write_image(&s, &lattice, heat.as_ref(), &vti)?;
            let checkpoint = dir.join(format!("{}.ckpt", self.name));
            let mut file = BufWriter::new(File::create(&checkpoint)?);
            olb_io::save(&lattice, &context, &mut file)?;
            if let Some(t) = &heat {
                olb_io::save(&t.lattice, &context, &mut file)?;
            }
            files.extend([vti, checkpoint]);
            files.extend(series.map(|s| s.dir));
        }
        Ok(Report {
            steps: lattice.steps(),
            converged,
            stopped,
            residual,
            viscosity_at_bound: self.viscosity_at_bound(&s, &lattice),
            error: self.error(&s, &lattice, heat.as_ref()),
            force: measure(&lattice)
                .map(|now| self.force(&s.converter, now, &history, first.max(last_change))),
            reattachment: self.reattachment(&s, &lattice),
            elapsed,
            mlups: updates / elapsed.as_secs_f64().max(1e-9) / 1e6,
            files,
        })
    }

    /// Summary of the force. The second half of its history counts as developed.
    fn force(&self, c: &UnitConverter, now: [f64; 2], history: &[[f64; 2]], since: u64) -> Force {
        let (length, velocity) = self.force.as_ref().map_or((1.0, 1.0), |f| {
            let height = if self.dim() == 2 {
                f.area
            } else {
                self.physics.length
            };
            (f.length.unwrap_or(height), f.velocity)
        });
        const PERIODS: usize = 5;
        let developed = &history[history.len() / 2..];
        let lift: Vec<f64> = developed.iter().map(|f| f[1]).collect();
        let oscillation = Oscillation::of(&lift, PERIODS)
            .filter(|o| o.max - o.min > 1e-3 * now[0].abs())
            .map(|o| Oscillation {
                // one sample per step; the period in units of length / velocity
                frequency: o.frequency * length / (c.dt().si() * velocity),
                ..o
            });
        let max = |o: Oscillation| {
            let drag = developed[o.first..o.end].iter().map(|f| f[0]);
            drag.fold(f64::MIN, f64::max)
        };
        Force {
            drag: now[0],
            lift: now[1],
            max_drag: oscillation.map(max),
            oscillation,
            since,
        }
    }

    /// Where the velocity next to the floor behind the step changes its sign for good.
    fn reattachment<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
    ) -> Option<f64> {
        let Obstacle::Cuboid { origin, size } = self.obstacle[self.reattachment.as_ref()?.obstacle]
        else {
            return None;
        };
        let (g, end) = (&s.geometry, origin[0] + size[0]);
        // the first row of fluid above the floor; its velocity has the sign of the shear
        let row = (0..g.grid().size()[0] as i32).map(|x| [x, 1, 0]);
        let behind = row.filter(|&r| g.get(r) == FLUID && g.grid().position(r).si()[0] > end);
        let u: Vec<(f64, f64)> = behind
            .map(|r| (g.grid().position(r).si()[0], lattice.rho_u(r).1[0].to_f64()))
            .collect();
        let last = u.windows(2).rposition(|w| w[0].1 < 0.0 && w[1].1 >= 0.0)?;
        let ((x0, u0), (x1, u1)) = (u[last], u[last + 1]);
        Some((x0 - u0 * (x1 - x0) / (u1 - u0) - end) / (origin[1] + size[1]))
    }

    /// The flow on at most `cells` points.
    fn frame<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
        cells: usize,
    ) -> Frame {
        let (g, c) = (s.geometry.grid(), &s.converter);
        let points = |n: usize| g.size().map(|l| l.div_ceil(n));
        let every = (1..).find(|&n| points(n).iter().product::<usize>() <= cells.max(1));
        let every = every.unwrap_or(1);
        let size = points(every);
        let (mut velocity, mut pressure) = (Vec::new(), Vec::new());
        for r in (0..size[2]).flat_map(|z| {
            (0..size[1])
                .flat_map(move |y| (0..size[0]).map(move |x| [x, y, z].map(|v| (v * every) as i32)))
        }) {
            let m = s.geometry.get(r);
            let open = (FIRST_OPENING..FIRST_OPENING + self.opening.len() as u16).contains(&m);
            if m == FLUID || open {
                let (rho, u) = lattice.rho_u(r);
                velocity.push(u.map(|u| c.phys_velocity(u.to_f64()).si() as f32));
                pressure.push(c.pressure_from_density(rho.to_f64()).si() as f32);
            } else {
                velocity.push([0.0; 3]);
                pressure.push(f32::NAN);
            }
        }
        Frame {
            step: lattice.steps(),
            time: lattice.steps() as f64 * c.dt().si(),
            size,
            spacing: g.dx().si() * every as f64,
            origin: g.origin().si(),
            velocity,
            pressure,
            ranges: Default::default(),
        }
        .with_ranges()
    }

    fn series(&self, s: &Setup, o: &Options) -> Result<Option<Series>, CaseError> {
        let Some(dir) = o.output.as_ref().filter(|_| self.run.series) else {
            return Ok(None);
        };
        let dir = dir.join(format!("{}.zarr", self.name));
        // never mix the entries of two runs
        if dir.exists() {
            return invalid(format!("{} exists already", dir.display()));
        }
        let g = s.geometry.grid();
        let about = format!(
            r#"{{"case": "{}", "fingerprint": "{:016x}", "spacing": {:e}, "interval": {:e}}}"#,
            self.name,
            self.fingerprint(),
            g.dx().si(),
            self.run.interval
        );
        olb_io::zarr_group(&dir, &about)?;
        let shape = g.size();
        let make = |name: &str, unit: &str| {
            ZarrSeries::create(&dir, name, &["x", "y", "z"], &shape, 64, unit)
        };
        let axes = ["x", "y", "z", "component"];
        let vector = [shape[0], shape[1], shape[2], 3];
        Ok(Some(Series {
            // the coordinate of the first axis: a resumed series does not start at zero, and
            // the last interval of a run may be shorter
            time: ZarrSeries::create(&dir, "time", &[], &[], 1, "s")?,
            velocity: ZarrSeries::create(&dir, "velocity", &axes, &vector, 64, "m/s")?,
            pressure: make("pressure", "Pa")?,
            temperature: match &self.heat {
                Some(_) => Some(make("temperature", "K")?),
                None => None,
            },
            dir,
        }))
    }

    fn write_entry<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
        heat: Option<&Thermal<R, D::Heat>>,
        series: &mut Series,
    ) -> Result<(), CaseError> {
        let c = &s.converter;
        let (mut velocity, mut pressure) = (Vec::new(), Vec::new());
        for r in s.geometry.grid().iter() {
            let (rho, u) = lattice.rho_u(r);
            velocity.extend(u.map(|u| c.phys_velocity(u.to_f64()).si() as f32));
            pressure.push(c.pressure_from_density(rho.to_f64()).si() as f32);
        }
        series.time.push(&[lattice.steps() as f64 * c.dt().si()])?;
        series.velocity.push(&velocity)?;
        series.pressure.push(&pressure)?;
        if let (Some(t), Some(out)) = (heat, &mut series.temperature) {
            out.push(&temperature(s, t))?;
        }
        Ok(())
    }

    fn write_image<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
        heat: Option<&Thermal<R, D::Heat>>,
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
        let mut fields = vec![
            Field::Vector("velocity", velocity),
            Field::Scalar("pressure", pressure),
            Field::Material(s.geometry.materials().to_vec()),
        ];
        if let Some(t) = heat {
            fields.push(Field::Scalar("temperature", temperature(s, t)));
        }
        if self.rheology.is_some() {
            // kinematic, m²/s
            let unit = c.dx().si() * c.dx().si() / c.dt().si() / D::inv_cs2::<f64>();
            let nu = |r| match lattice.omega(r) {
                Some(w) if s.geometry.get(r) == FLUID => (1.0 / w.to_f64() - 0.5) * unit,
                _ => 0.0,
            };
            fields.push(Field::Scalar(
                "viscosity",
                g.iter().map(|r| nu(r) as f32).collect(),
            ));
        }
        writer.write(BufWriter::new(File::create(path)?), &fields)?;
        Ok(())
    }

    fn error<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
        heat: Option<&Thermal<R, D::Heat>>,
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
                if self.rheology.is_some() {
                    let a = Acceleration::new(self.physics.acceleration[0]);
                    let plates = Channel::Plates(height * 0.5);
                    // the profile is the same for every column
                    let exact: Vec<f64> = (0..size[1] as i32)
                        .map(|y| height * (self.between_walls(s, [0, y, 0], 1) - 0.5))
                        .map(|y| plates.velocity(y, a, |g| self.viscosity_at(g)).si())
                        .collect();
                    let fluid = g.grid().iter().filter(|&r| g.get(r) == FLUID);
                    return ErrorNorms::relative(fluid.map(|r| {
                        let u = velocity(r);
                        ([u[0], u[1]], [exact[r[1] as usize], 0.0])
                    }));
                }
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
            Reference::Pipe => {
                let Some(Obstacle::Cylinder { from, radius, .. }) = self.vessel else {
                    return None;
                };
                let a = Acceleration::new(self.physics.acceleration[0]);
                let pipe = Channel::Pipe(Length::new(radius));
                // one section is enough: the flow is the same everywhere
                let fluid = g.grid().iter().filter(|&r| r[0] == 0 && g.get(r) == FLUID);
                ErrorNorms::relative(fluid.map(|r| {
                    let p = g.grid().position(r).si();
                    let from_axis = (p[1] - from[1]).hypot(p[2] - from[2]);
                    let exact = pipe.velocity(Length::new(from_axis), a, |g| self.viscosity_at(g));
                    (velocity(r), [exact.si(), 0.0, 0.0])
                }))
            }
            Reference::NaturalConvection => {
                let (h, t) = (self.heat.as_ref()?, heat?);
                let (ra, _) = h.rayleigh_prandtl(self.physics.length, c.viscosity().si());
                let exact = olb_functors::natural_convection(ra)?;
                let n = size.map(|n| n as i32);
                // on a centre line, which may lie between two rows of cells
                let peak = |axis: usize| {
                    let at = |k: i32, side: i32| {
                        let mut r = [k, k, 0];
                        r[axis] = (n[axis] - 1 + side) / 2;
                        velocity(r)[axis]
                    };
                    let line = (0..n[1 - axis]).map(|k| 0.5 * (at(k, 0) + at(k, 1)));
                    line.fold(0.0, f64::max) * self.physics.length / h.diffusivity
                };
                let got = [peak(0), peak(1), self.nusselt(s, t)?];
                // each number counts by its own size
                ErrorNorms::relative((0..3).map(|k| ([got[k] / exact[k]], [1.0])))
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
