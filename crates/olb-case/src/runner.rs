// SPDX-License-Identifier: GPL-3.0-or-later
//! The time loop.

use crate::fluid::{Scheme, Thermal, Warmth};
use crate::model::{Lattice, Method, Model, Obstacle, Optimiser, Precision, Profile, Reference};
use crate::observe::{Frame, Listener, Observer};
use crate::preflight::{
    FIRST_OPENING, FLUID, MAX_DENSITY_CHANGE, MAX_LATTICE_VELOCITY, Setup, WALL,
};
use crate::{Case, CaseError, invalid};
use olb_boundary::{Bouzidi, set_boundary, set_bulk};
use olb_cell::Params;
use olb_comm::{Communicator, Solo};
use olb_core::units::{Acceleration, Length, Pressure, Time, Velocity};
use olb_core::{Float, UnitConverter};
use olb_couplings::{Content, FreeSurface};
use olb_descriptor::{D2Q9, D3Q19, D3Q27, Descriptor};
use olb_dynamics::{Bgk, admit};
use olb_functors::{
    Channel, ErrorNorms, GHIA_RE100, MomentumExchange, Oscillation, coefficients, poiseuille_plane,
};
use olb_io::{Context, Field, VtiWriter, ZarrSeries};
use olb_lattice::{BulkKernel, GeneralisedNewtonian, Order, SuperLattice, View};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How to run a case. None of these settings changes the flow, except that a steady run with
/// `start` ends at another point within its residual. After a restart, the
/// oscillation of a force is evaluated from the restart on.
#[derive(Clone, Debug)]
pub struct Options {
    /// Number of blocks of every process; one per thread is a good choice.
    pub blocks: usize,
    /// The processes that share the run. All of them run the same case with the same options.
    /// The first one measures and writes files; the others report only what all of them
    /// know. If one fails alone, the caller must end the others.
    pub processes: Arc<dyn Communicator>,
    /// Directory for `<name>.vti` and `<name>.ckpt`.
    pub output: Option<PathBuf>,
    /// Checkpoint to continue from.
    pub resume: Option<PathBuf>,
    /// Flow to start from instead of a fluid at rest, for example a prediction.
    pub start: Option<Arc<Flow>>,
}

/// A flow on the grid of a case: every cell, z fastest and x slowest.
#[derive(Clone, Debug, PartialEq)]
pub struct Flow {
    /// Velocity in m/s.
    pub velocity: Vec<[f64; 3]>,
    /// Pressure in Pa.
    pub pressure: Vec<f64>,
}

/// What became of the flow to start from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartReport {
    /// Did the run start from it? If not, it failed the trial, and the fluid was at rest.
    pub admitted: bool,
    /// Share of the cells where the state had to be changed to be admissible.
    pub changed: f64,
    /// Steps of a trial that failed. They are not among the steps of the run.
    pub lost: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            blocks: 1,
            processes: Arc::new(Solo),
            output: None,
            resume: None,
            start: None,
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
    /// What became of [`Options::start`].
    pub start: Option<StartReport>,
    /// Relative error against the reference of the case.
    pub error: Option<ErrorNorms>,
    /// Force on the measured obstacle.
    pub force: Option<Force>,
    /// Distance between a step and the point where the flow returns to the floor, in step
    /// heights.
    pub reattachment: Option<f64>,
    /// What became of the particles.
    pub particles: Option<crate::ParticleReport>,
    /// Mean and largest shear stress on the wall of the vessel, Pa. Only runs in one process
    /// measure it. With the Smagorinsky model the eddy viscosity is missing from it.
    pub wall_shear: Option<[f64; 2]>,
    /// The same as OpenLB's functor measures it, and lower: for every wall cell the stress
    /// in the fluid cell beside it, without the step to the wall.
    pub wall_shear_beside: Option<[f64; 2]>,
    /// The two fluids at the end.
    pub fluids: Option<crate::FluidsReport>,
    /// The bodies at the end.
    pub bodies: Vec<crate::BodyReport>,
    /// Wall-clock time of the time loop.
    pub elapsed: Duration,
    /// Million updates of non-solid cells per second.
    pub mlups: f64,
    /// Written files.
    pub files: Vec<PathBuf>,
}

/// The share of a cell that something fills.
type Share<'a> = Box<dyn Fn([i32; 3]) -> f32 + 'a>;
/// A density from the place and the density of the flow.
type Gauge<'a> = Box<dyn Fn([i32; 3], f64) -> f64 + 'a>;

/// What a case with a liquid or with two fluids adds to pictures and files.
#[derive(Default)]
pub(crate) struct Extra<'a> {
    /// Name of a field, and the share of a cell that the liquid or the second fluid fills.
    pub share: Option<(&'static str, Share<'a>)>,
    /// The density that stands for the pressure of a cell, from the density of its flow.
    pub pressure: Option<Gauge<'a>>,
}

impl Extra<'_> {
    fn density(&self, r: [i32; 3], rho: f64) -> f64 {
        self.pressure.as_ref().map_or(rho, |f| f(r, rho))
    }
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
fn lattice_temperature<R: Float, H: Descriptor>(s: &Setup, t: &Warmth<R, H>) -> Vec<f64> {
    let cells = s.geometry.grid().iter();
    cells.map(|r| t.at(r)).collect()
}

/// Temperature of all cells in K.
fn temperature<R: Float, H: Descriptor>(s: &Setup, t: &Warmth<R, H>) -> Vec<f32> {
    let cells = s.geometry.grid().iter();
    // insulated walls store no temperature; the neutral one hides them
    let at = |r| t.scale.kelvin(t.at(r)) as f32;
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
        s: &Setup,
        params: Params<R>,
    ) -> Result<SuperLattice<R, D>, CaseError> {
        let forced = self.forced();
        let kernel: Box<dyn BulkKernel<R, D>> = match self.law(&s.converter) {
            Some(rheology) => Box::new(GeneralisedNewtonian { rheology, forced }),
            None => {
                let model = match self.numerics.collision {
                    Model::Bgk => olb_lattice::Model::Bgk,
                    Model::Trt => olb_lattice::Model::Trt,
                    Model::SmagorinskyBgk => olb_lattice::Model::SmagorinskyBgk,
                    Model::ConstRhoBgk => olb_lattice::Model::ConstRhoBgk,
                    Model::Rlb => olb_lattice::Model::Rlb,
                };
                if self.has_bodies() {
                    return s.spread(Box::new(olb_lattice::Homogenised), params);
                }
                match D::kernel(model, forced) {
                    Some(k) => k,
                    None => return invalid("this collision model has no forced variant"),
                }
            }
        };
        s.spread(kernel, params)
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

    pub(crate) fn build<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
    ) -> Result<SuperLattice<R, D>, CaseError> {
        let (c, g) = (&s.converter, &s.geometry);
        let mut params = Params::new(R::from_f64(c.omega()));
        params.smagorinsky = R::from_f64(self.numerics.smagorinsky);
        params.magic = R::from_f64(self.numerics.magic);
        let mut lattice = self.lattice::<R, D>(s, params)?;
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
        match self.pool(s, &lattice) {
            // at rest under its own weight
            Some(pool) => {
                let (weight, spec) = (self.weight(s), lattice.spec().clone());
                lattice.define_equilibrium(|r| {
                    let rho = 1.0 + weight * pool.depth[spec.index(r)];
                    (R::from_f64(rho), [R::zero(); 3])
                });
            }
            None => lattice.define_equilibrium(|_| (R::one(), [R::zero(); 3])),
        }
        lattice.initialize();
        Ok(lattice)
    }

    /// Mean and largest shear stress on the wall of the vessel, Pa.
    fn wall_shear<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &SuperLattice<R, D>,
        beside: bool,
    ) -> Option<[f64; 2]> {
        self.vessel.as_ref()?;
        if s.processes.size() > 1 {
            return None;
        }
        let (g, c) = (&s.geometry, &s.converter);
        // between a cell and the wall lies half a cell, on average also for curved walls
        let material = self.vessel_material();
        let wall = if beside {
            olb_functors::WallShear::beside(g, material, FLUID)
        } else {
            olb_functors::WallShear::new(g, material, FLUID, 0.5)
        };
        let stress = wall.stress(lattice, |r| g.get(r) == FLUID, c.omega());
        let unit = c.conversion_pressure().si();
        let size = |t: &[f64; 3]| unit * t.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (mut sum, mut top) = (0.0, 0.0f64);
        for t in &stress {
            sum += size(t);
            top = top.max(size(t));
        }
        (!stress.is_empty()).then(|| [sum / stress.len() as f64, top])
    }

    /// The additions to pictures and files.
    fn extra<'a, R: Float, D: Scheme<R>>(
        surface: Option<&'a FreeSurface<R>>,
        phases: Option<&'a crate::phases::Phases<R, D>>,
    ) -> Extra<'a> {
        let mut extra = Extra::default();
        if let Some(f) = surface {
            let part = move |r| match f.content(r) != Content::Solid {
                true => f.fill(r).to_f64() as f32,
                false => 0.0,
            };
            extra.share = Some(("liquid", Box::new(part)));
        }
        if let Some(p) = phases {
            extra.share = Some(("second_fluid", Box::new(move |r| Self::second(p, r) as f32)));
            extra.pressure = Some(Box::new(move |r, rho| Self::density_of_pressure(p, r, rho)));
        }
        extra
    }

    /// Steps between two changes of the inflow during the start-up, and the last change.
    pub(crate) fn ramp(&self, c: &UnitConverter) -> (u64, u64) {
        let steps = c.lattice_time(Time::new(self.run.start_up)) as u64;
        let every = (steps / 1000).max(1);
        (every, steps.next_multiple_of(every))
    }

    /// Prescribe the velocity of the openings as it is at a step.
    ///
    /// Upstream: PolynomialStartScale in src/functors/analytical/analyticalF.hh @ 11b5b76e
    pub(crate) fn set_inflow<R: Float, D: Scheme<R>>(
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
                // centre and squared radius of the circle with the area of the opening
                let count = own().count() as f64;
                let centre: [f64; 3] =
                    std::array::from_fn(|a| own().map(|r| f64::from(r[a])).sum::<f64>() / count);
                let square = if self.dim() == 3 {
                    count / std::f64::consts::PI
                } else {
                    count * count / 4.0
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
                        Profile::Round => {
                            let away: f64 =
                                (0..3).map(|a| (f64::from(r[a]) - centre[a]).powi(2)).sum();
                            (1.0 - away / square).max(0.0)
                        }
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
        if self.refine.is_some() {
            return self.simulate_refined::<R, D>(o, observer);
        }
        let s = self.setup_on(o.blocks, o.processes.clone())?;
        let (all, first_process) = (&*o.processes, o.processes.rank() == 0);
        let begin = Instant::now();
        let (given, begun) = match &o.start {
            Some(flow) => {
                let (lattice, report) = self.try_start::<R, D>(o, &s, flow)?;
                (lattice, Some(report))
            }
            None => (None, None),
        };
        let warm = given.is_some();
        let mut lattice = match given {
            Some(lattice) => lattice,
            None => self.build::<R, D>(&s)?,
        };
        if self.liquid.is_some() && (o.resume.is_some() || o.start.is_some()) {
            return invalid("a case with a liquid can neither resume nor start from a prediction");
        }
        let mut surface = self.surface(&s, &mut lattice)?;
        let resumed = o.resume.is_some() || o.start.is_some();
        let mut phases = self.phases(&s, &mut lattice, resumed)?;
        let mut solids = self.solids(&s, o.resume.is_some() || o.start.is_some())?;
        let mut swarm = self.swarm(&s, o.resume.is_some() || o.start.is_some())?;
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
                t.coupling
                    .apply_with_mass_flux(&mut lattice, &mut t.lattice)?;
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
        let mut series = match first_process {
            true => self.series(&s, o)?,
            false => None,
        };
        let mut history = Vec::new();
        let steps = self.steps(&s.converter);
        let interval = s
            .converter
            .lattice_time(Time::new(self.run.interval))
            .max(1) as u64;
        // a trial that failed took time too; one that did not is a part of the run
        let trial = begun.map_or(0, |b| if warm { lattice.steps() } else { b.lost });
        let first = lattice.steps();
        if warm && first.is_multiple_of(interval) {
            context.interval_energy = lattice.statistics().average_energy;
        }
        let start = if begun.is_some() {
            begin
        } else {
            Instant::now()
        };
        let (mut residual, mut converged) = (f64::INFINITY, false);
        // the temperature at the end of the last complete interval, if that is known
        let measure_heat = |t: &Thermal<R, D::Heat>| t.view().map(|t| lattice_temperature(&s, &t));
        let mut warmth = heat
            .as_ref()
            .filter(|_| first.is_multiple_of(interval))
            .and_then(measure_heat);
        let mut stopped = false;
        while lattice.steps() < steps && !converged {
            // several processes ask once per interval, because the answer takes a message
            let ask = all.size() == 1 || lattice.steps().is_multiple_of(interval);
            if ask && all.agree(observer.stop().into()) != 0.0 {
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
            if let Some(solids) = &mut solids {
                solids.bodies.apply(&mut lattice)?;
            }
            if report {
                lattice.step_with_statistics();
            } else {
                lattice.step();
            }
            if let Some(f) = &mut surface {
                f.apply(&mut lattice);
            }
            if let Some(p) = &mut phases {
                self.step_phases(&mut lattice, p)?;
            }
            if let Some(swarm) = &mut swarm {
                self.move_particles(&s, swarm, &lattice);
            }
            if let Some(t) = &mut heat {
                t.lattice.step();
                t.coupling
                    .apply_with_mass_flux(&mut lattice, &mut t.lattice)?;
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
                    let now = measure_heat(t);
                    let change = warmth.as_ref().zip(now.as_ref()).map(|(old, now)| {
                        let sum: f64 = old.iter().zip(now).map(|(a, b)| (a - b).powi(2)).sum();
                        (sum / now.len() as f64).sqrt()
                    });
                    residual = residual.max(all.agree(change.unwrap_or(f64::INFINITY)));
                    warmth = now;
                } else if t.average_energy == 0.0 {
                    // nothing has moved yet
                    residual = f64::INFINITY;
                }
                let steady = lattice.steps() > last_change;
                converged = steady && self.run.residual.is_some_and(|e| residual < e);
            }
            if self.run.series && o.output.is_some() {
                let warmth = heat.as_ref().and_then(Thermal::view);
                if let (Some(series), Some(flow)) = (&mut series, lattice.view()) {
                    self.write_entry(&s, &flow, warmth.as_ref(), series)?;
                }
            }
            if let Some(solids) = &mut solids {
                self.note_bodies(&s, solids, &lattice);
            }
            observer.progress(&Progress {
                step: lattice.steps(),
                steps,
                average_rho: t.average_rho,
                max_u: t.max_u,
                residual,
                force: measure(&lattice),
            });
            if all.agree(observer.wants_frame().into()) != 0.0
                && let Some(flow) = lattice.view()
            {
                let extra = Self::extra(surface.as_ref(), phases.as_ref());
                observer.frame(self.frame(&s, &flow, &extra, observer.frame_cells()));
            }
        }
        let elapsed = start.elapsed();
        let (flow, warmth) = (lattice.view(), heat.as_ref().and_then(Thermal::view));
        let (flow, warmth) = (flow.as_ref(), warmth.as_ref());
        if let Some(flow) = flow
            && observer.frame_cells() > 0
        {
            let extra = Self::extra(surface.as_ref(), phases.as_ref());
            observer.frame(self.frame(&s, flow, &extra, observer.frame_cells()));
        }
        let updates = lattice.statistics().cells as f64 * (lattice.steps() - first + trial) as f64;
        let mut files = Vec::new();
        if let Some(dir) = &o.output {
            let vti = dir.join(format!("{}.vti", self.name));
            let checkpoint = dir.join(format!("{}.ckpt", self.name));
            let mut file: Box<dyn Write> = Box::new(std::io::sink());
            if let Some(flow) = flow {
                std::fs::create_dir_all(dir)?;
                let extra = Self::extra(surface.as_ref(), phases.as_ref());
                self.write_image(&s, flow, warmth, &extra, &vti)?;
                file = Box::new(BufWriter::new(File::create(&checkpoint)?));
            }
            olb_io::save(&lattice, &context, &mut file)?;
            if let Some(t) = &heat {
                olb_io::save(&t.lattice, &context, &mut file)?;
            }
            if let Some(solids) = solids.as_ref().filter(|_| first_process) {
                let path = dir.join(format!("{}_bodies.csv", self.name));
                self.write_bodies(solids, &path)?;
                files.push(path);
            }
            if let Some(swarm) = &swarm {
                let path = dir.join(format!("{}_particles.csv", self.name));
                self.write_particles(&s, swarm, &path)?;
                files.push(path);
            }
            if first_process {
                files.extend([vti, checkpoint]);
                files.extend(series.map(|s| s.dir));
            }
        }
        Ok(Report {
            steps: lattice.steps(),
            converged,
            stopped,
            residual,
            viscosity_at_bound: flow.and_then(|f| self.viscosity_at_bound(&s, f)),
            start: begun,
            error: flow.and_then(|f| self.error(&s, f, warmth)),
            force: measure(&lattice)
                .map(|now| self.force(&s.converter, now, &history, first.max(last_change))),
            reattachment: flow.and_then(|f| self.reattachment(&s, f)),
            particles: swarm.as_ref().map(|w| self.particle_report(w)),
            wall_shear: self.wall_shear(&s, &lattice, false),
            wall_shear_beside: self.wall_shear(&s, &lattice, true),
            fluids: phases.as_ref().map(|p| self.fluids_report(&s, p)),
            bodies: solids
                .as_ref()
                .map_or(Vec::new(), |b| self.body_reports(&s, b)),
            elapsed,
            mlups: updates / elapsed.as_secs_f64().max(1e-9) / 1e6,
            files,
        })
    }

    /// Start from a given flow. It passes the projection of proposition 16 and then a trial:
    /// some steps, after which density and velocity must still be sound. If they are, the run
    /// goes on from there, so the steps of the trial count.
    fn try_start<R: Float, D: Scheme<R>>(
        &self,
        o: &Options,
        s: &Setup,
        flow: &Flow,
    ) -> Result<(Option<SuperLattice<R, D>>, StartReport), CaseError> {
        const TRIAL: u64 = 200;
        let cells = s.geometry.grid().cells();
        if o.resume.is_some() || self.heat.is_some() || self.run.start_up > 0.0 {
            return invalid("a given flow cannot be combined with a checkpoint, heat or start_up");
        }
        if self.run.residual.is_none() {
            // otherwise the result would depend on the given flow
            return invalid(
                "a given flow needs a run that ends when it is steady: set run.residual",
            );
        }
        if flow.velocity.len() != cells || flow.pressure.len() != cells {
            return invalid(format!(
                "the flow to start from has {} velocities and {} pressures, the grid {cells} cells",
                flow.velocity.len(),
                flow.pressure.len()
            ));
        }
        let mut lattice = self.build::<R, D>(s)?;
        let changed = self.set_flow(s, &mut lattice, flow);
        let trial = TRIAL.min(self.steps(&s.converter));
        for _ in 1..trial {
            lattice.step();
        }
        lattice.step_with_statistics();
        let t = lattice.statistics();
        // a flow in a box keeps its mass, and no flow may get near the speed of sound
        let sound =
            (t.average_rho - 1.0).abs() < MAX_DENSITY_CHANGE && t.max_u < MAX_LATTICE_VELOCITY;
        let report = StartReport {
            admitted: sound,
            changed,
            lost: if sound { 0 } else { trial },
        };
        Ok((sound.then_some(lattice), report))
    }

    /// Fill the lattice with a flow and return the share of cells that were not admissible.
    fn set_flow<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &mut SuperLattice<R, D>,
        flow: &Flow,
    ) -> f64 {
        let (c, g) = (&s.converter, &s.geometry);
        let grid = g.grid();
        let [_, ny, nz] = grid.size();
        let index = |r: [i32; 3]| {
            let r = r.map(|v| v as usize);
            (r[0] * ny + r[1]) * nz + r[2]
        };
        let u = |r: [i32; 3]| flow.velocity[index(r)].map(|v| c.lattice_velocity(Velocity::new(v)));
        // half of the force acts before the velocity is read, half after it
        let half = if self.forced() {
            let a = self.physics.acceleration;
            a.map(|a| 0.5 * c.lattice_acceleration(Acceleration::new(a)))
        } else {
            [0.0; 3]
        };
        // walls and openings that lie on their cells have a state of the flow
        let open = FIRST_OPENING..FIRST_OPENING + self.opening.len() as u16;
        let on_cells = self.domain.walls != Method::BounceBack;
        let flows = |r: [i32; 3]| {
            let m = g.get(r);
            m == FLUID || open.contains(&m) || (m == WALL && on_cells)
        };
        let shift = |r: [i32; 3], c: [i32; 3], n: i32| -> [i32; 3] {
            std::array::from_fn(|d| r[d] + n * c[d])
        };
        let depth: i32 = if D::D == 3 { 1 } else { 0 };
        let around: Vec<[i32; 3]> = (0..27_i32)
            .map(|k| [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1])
            .filter(|c| c[2].abs() <= depth && *c != [0; 3])
            .collect();
        // a wall has no pressure in the flow: continue that of the fluid, linearly
        let pressure = |r: [i32; 3]| {
            if g.get(r) == FLUID {
                return flow.pressure[index(r)];
            }
            let fluid = |r| grid.wrap(r).filter(|&r| g.get(r) == FLUID);
            let from = |c: &[i32; 3]| {
                let near = flow.pressure[index(fluid(shift(r, *c, 1))?)];
                let far = fluid(shift(r, *c, 2)).map_or(near, |r| flow.pressure[index(r)]);
                Some(2.0 * near - far)
            };
            let all: Vec<f64> = around.iter().filter_map(from).collect();
            all.iter().sum::<f64>() / all.len().max(1) as f64
        };
        let slope = |r: [i32; 3], d: usize| -> [f64; 3] {
            let own = u(r);
            let next = |by: i32| {
                let mut at = r;
                at[d] += by;
                let at = grid.wrap(at)?;
                // the surface of a body is half a cell away, and the fluid rests there
                Some(if flows(at) { u(at) } else { own.map(|v| -v) })
            };
            match (next(-1), next(1)) {
                (Some(a), Some(b)) => std::array::from_fn(|k| 0.5 * (b[k] - a[k])),
                (None, None) => [0.0; 3],
                // at the end of the grid: second order from one side
                (a, b) => {
                    let side = if b.is_some() { 1 } else { -1 };
                    let near = a.or(b).unwrap_or(own);
                    let far = next(2 * side)
                        .unwrap_or_else(|| std::array::from_fn(|k| 2.0 * near[k] - own[k]));
                    let by = |k: usize| 2.0 * near[k] - 1.5 * own[k] - 0.5 * far[k];
                    std::array::from_fn(|k| f64::from(side) * by(k))
                }
            }
        };
        // the state of a cell before or after its collision
        let state = |r: [i32; 3], collided: bool| {
            let rho = c.density_from_pressure(Pressure::new(pressure(r)));
            let slopes: [[f64; 3]; 3] =
                std::array::from_fn(|d| if d < D::D { slope(r, d) } else { [0.0; 3] });
            let (sign, kept) = if collided {
                (1.0, 1.0 - 1.0 / c.relaxation_time())
            } else {
                (-1.0, 1.0)
            };
            // Chapman-Enskog: Π = −ρ cs² τ (∇u + ∇uᵀ)
            let scale = -kept * rho * c.relaxation_time() / 3.0;
            let mut stress = [0.0; 6];
            let mut n = 0;
            for a in 0..D::D {
                for b in a..D::D {
                    stress[n] = scale * (slopes[a][b] + slopes[b][a]);
                    n += 1;
                }
            }
            let own = u(r);
            let own = std::array::from_fn(|d| own[d] + sign * half[d]);
            admit::<R, D>(rho, own, &stress, MAX_LATTICE_VELOCITY * 3f64.sqrt())
        };
        let mut changed = 0usize;
        let mut states = Vec::with_capacity(grid.cells());
        for r in grid.iter() {
            if flows(r) {
                let state = state(r, false);
                changed += usize::from(state.as_ref().is_none_or(|s| s.shortened || s.kept < 1.0));
                states.push(state.map_or_else(|| D::pops(|_| R::zero()), |s| s.pops));
                continue;
            }
            // full-way bounce-back: the cell holds what the fluid has just sent into the wall
            states.push(D::pops(|i| {
                let from = grid
                    .wrap(shift(r, D::C[i].map(i32::from), -1))
                    .filter(|&r| flows(r));
                let sent = from.and_then(|r| state(r, true));
                sent.map_or(R::zero(), |s| s.pops.as_ref()[i])
            }));
        }
        lattice.define_populations(|r| grid.wrap(r).map_or(states[0], |r| states[index(r)]));
        lattice.initialize();
        changed as f64 / grid.cells() as f64
    }

    /// Summary of the force. The second half of its history counts as developed.
    pub(crate) fn force(
        &self,
        c: &UnitConverter,
        now: [f64; 2],
        history: &[[f64; 2]],
        since: u64,
    ) -> Force {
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
    fn reattachment<R: Float, D: Scheme<R>>(&self, s: &Setup, lattice: &View<R, D>) -> Option<f64> {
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
    pub(crate) fn frame<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &View<R, D>,
        extra: &Extra<'_>,
        cells: usize,
    ) -> Frame {
        let (g, c) = (s.geometry.grid(), &s.converter);
        let points = |n: usize| g.size().map(|l| l.div_ceil(n));
        let every = (1..).find(|&n| points(n).iter().product::<usize>() <= cells.max(1));
        let every = every.unwrap_or(1);
        let size = points(every);
        let (mut velocity, mut pressure, mut liquid) = (Vec::new(), Vec::new(), Vec::new());
        for r in (0..size[2]).flat_map(|z| {
            (0..size[1])
                .flat_map(move |y| (0..size[0]).map(move |x| [x, y, z].map(|v| (v * every) as i32)))
        }) {
            if let Some((_, share)) = &extra.share {
                liquid.push(share(r));
            }
            let m = s.geometry.get(r);
            let open = (FIRST_OPENING..FIRST_OPENING + self.opening.len() as u16).contains(&m);
            if m == FLUID || open {
                let (rho, u) = lattice.rho_u(r);
                let rho = extra.density(r, rho.to_f64());
                velocity.push(u.map(|u| c.phys_velocity(u.to_f64()).si() as f32));
                pressure.push(c.pressure_from_density(rho).si() as f32);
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
            liquid,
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
        lattice: &View<R, D>,
        heat: Option<&Warmth<R, D::Heat>>,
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

    pub(crate) fn write_image<R: Float, D: Scheme<R>>(
        &self,
        s: &Setup,
        lattice: &View<R, D>,
        heat: Option<&Warmth<R, D::Heat>>,
        extra: &Extra<'_>,
        path: &std::path::Path,
    ) -> Result<(), CaseError> {
        let (g, c) = (s.geometry.grid(), &s.converter);
        let (mut velocity, mut pressure) = (Vec::new(), Vec::new());
        for r in g.iter() {
            let (rho, u) = lattice.rho_u(r);
            let rho = extra.density(r, rho.to_f64());
            velocity.push(u.map(|u| c.phys_velocity(u.to_f64()).si() as f32));
            pressure.push(c.pressure_from_density(rho).si() as f32);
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
        if let Some((name, share)) = &extra.share {
            fields.push(Field::Scalar(name, g.iter().map(share).collect()));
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
        lattice: &View<R, D>,
        heat: Option<&Warmth<R, D::Heat>>,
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
