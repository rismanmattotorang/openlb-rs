// SPDX-License-Identifier: GPL-3.0-or-later
//! The case file. All quantities are in SI units.
//!
//! The fields stay private to the crate: outside, a case is only ever a checked whole.

use crate::{CaseError, invalid};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path};
use std::sync::Arc;

/// A simulation case.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: String,
    pub(crate) lattice: Lattice,
    #[serde(default)]
    pub(crate) precision: Precision,
    pub(crate) physics: Physics,
    pub(crate) rheology: Option<Rheology>,
    pub(crate) heat: Option<Heat>,
    pub(crate) numerics: Numerics,
    pub(crate) domain: Domain,
    #[serde(default)]
    pub(crate) obstacle: Vec<Obstacle>,
    /// The flow is inside this body: a pipe or a vessel. Openings are where the body leaves
    /// the box of the domain.
    pub(crate) vessel: Option<Obstacle>,
    #[serde(default)]
    pub(crate) opening: Vec<Opening>,
    /// A liquid with a free surface; the rest of the domain is gas.
    pub(crate) liquid: Option<Liquid>,
    /// Inputs that are not known exactly. A run ignores them; `olb uq` runs the case for them.
    pub(crate) uncertainty: Option<Uncertainty>,
    /// A second fluid that does not mix with the first.
    pub(crate) fluids: Option<Fluids>,
    /// Rigid bodies that move in the fluid.
    #[serde(default)]
    pub(crate) body: Vec<Solid>,
    /// Small particles that the flow carries.
    pub(crate) particles: Option<Cloud>,
    /// A box with a grid twice as fine.
    pub(crate) refine: Option<Region>,
    /// This case is the finer grid of another one: its grid covers this box and nothing else.
    #[serde(skip)]
    pub(crate) window: Option<[[f64; 3]; 2]>,
    pub(crate) run: Run,
    pub(crate) force: Option<ForceOn>,
    pub(crate) reattachment: Option<Behind>,
    pub(crate) reference: Option<Reference>,
    /// Contents of the files that the obstacles name.
    #[serde(skip)]
    pub(crate) files: Files,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub(crate) enum Lattice {
    D2Q9,
    D3Q19,
    D3Q27,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Precision {
    F32,
    #[default]
    F64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Physics {
    /// Characteristic length, m.
    pub length: f64,
    /// Characteristic velocity, m/s.
    pub velocity: f64,
    /// Kinematic viscosity, m²/s.
    pub viscosity: f64,
    /// Density, kg/m³.
    #[serde(default = "one")]
    pub density: f64,
    /// Gravity, m/s², for particles and bodies: it acts on them as far as their density differs
    /// from that of the fluid. The fluid itself does not feel it; `acceleration` does that.
    #[serde(default)]
    pub gravity: [f64; 3],
    /// Body force per unit mass, m/s².
    #[serde(default)]
    pub acceleration: [f64; 3],
}

/// Fluids whose viscosity follows the shear rate. All values are for dynamic viscosities and
/// stresses, as a rheometer reports them; `physics.density` makes them kinematic. The
/// constant `physics.viscosity` still sets the time step and the Reynolds number.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum Rheology {
    /// Shear-thinning between two constant viscosities.
    CarreauYasuda {
        /// Viscosity at rest, Pa s.
        viscosity_rest: f64,
        /// Viscosity at high shear rates, Pa s.
        viscosity_infinite: f64,
        /// Time constant, s.
        time: f64,
        /// Exponent at high shear rates.
        exponent: f64,
        /// Sharpness of the transition.
        #[serde(default = "two")]
        transition: f64,
    },
    /// A yield stress and one viscosity.
    Casson {
        /// Yield stress, Pa.
        yield_stress: f64,
        /// Viscosity at high shear rates, Pa s.
        viscosity: f64,
    },
    /// Shear-thinning (exponent below 1) or thickening without limits.
    PowerLaw {
        /// Consistency, Pa s^n.
        consistency: f64,
        /// Exponent.
        exponent: f64,
    },
    /// A power law with a yield stress.
    HerschelBulkley {
        /// Consistency, Pa s^n.
        consistency: f64,
        /// Exponent.
        exponent: f64,
        /// Yield stress, Pa.
        yield_stress: f64,
        /// Below this rate the fluid counts as very stiff instead of rigid, 1/s.
        min_shear_rate: f64,
    },
}

impl Rheology {
    /// Shear stress in Pa at a shear rate in 1/s.
    pub fn stress(&self, shear_rate: f64) -> f64 {
        crate::fluid::law::<f64>(self, 1.0, 1.0, 1.0).at(shear_rate) * shear_rate
    }

    /// The `[rheology]` section of a case file.
    pub fn to_toml(&self) -> String {
        let body = toml::to_string(self).unwrap_or_default();
        format!("[rheology]\n{body}")
    }
}

fn two() -> f64 {
    2.0
}

/// Transport of heat, or of any other scalar, and the buoyancy that it causes.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Heat {
    /// Thermal diffusivity, m²/s.
    pub diffusivity: f64,
    /// Temperature at the start, K. Buoyancy vanishes at this temperature.
    pub initial: f64,
    /// Coefficient of thermal expansion, 1/K.
    #[serde(default)]
    pub expansion: f64,
    /// m/s²
    #[serde(default)]
    pub gravity: [f64; 3],
    #[serde(default)]
    pub collision: Transport,
    /// Faces with a fixed temperature. All other walls are insulated.
    #[serde(default)]
    pub wall: Vec<Wall>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Transport {
    #[default]
    Bgk,
    Trt,
    Rlb,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Wall {
    pub face: Face,
    /// K
    pub temperature: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Numerics {
    /// Cells per characteristic length.
    pub resolution: usize,
    /// Time step from the lattice velocity (acoustic scaling) …
    pub lattice_velocity: Option<f64>,
    /// … or from the relaxation time (diffusive scaling).
    pub relaxation_time: Option<f64>,
    pub collision: Model,
    #[serde(default = "smagorinsky")]
    pub smagorinsky: f64,
    #[serde(default = "magic")]
    pub magic: f64,
    /// `exact` repeats OpenLB's rounding, `fast` rearranges the formulas.
    #[serde(default)]
    pub optimiser: Optimiser,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Optimiser {
    #[default]
    Exact,
    Fast,
}

fn smagorinsky() -> f64 {
    0.1
}
fn magic() -> f64 {
    3.0 / 16.0
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Model {
    Bgk,
    ConstRhoBgk,
    Trt,
    Rlb,
    SmagorinskyBgk,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Method {
    BounceBack,
    Interpolated,
    Local,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub(crate) enum Axis {
    #[serde(rename = "x")]
    X = 0,
    #[serde(rename = "y")]
    Y = 1,
    #[serde(rename = "z")]
    Z = 2,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Domain {
    /// Edge lengths, m. Two values in 2D, three in 3D.
    pub size: Vec<f64>,
    #[serde(default)]
    pub periodic: Vec<Axis>,
    /// Condition on every face that is neither periodic nor an opening, and on obstacles.
    #[serde(default = "bounce_back")]
    pub walls: Method,
}

fn bounce_back() -> Method {
    Method::BounceBack
}

/// Where the liquid is at the start. The gas around it has a pressure and no flow. The
/// acceleration of `physics` points along one axis; the wall that it pushes to is the floor.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Liquid {
    /// Height of the liquid above the floor, m.
    pub level: Option<f64>,
    /// Amplitude and wavelength, m, of a cosine on the level, along the first axis across the
    /// acceleration.
    pub wave: Option<[f64; 2]>,
    /// Surface tension, N/m.
    #[serde(default)]
    pub tension: f64,
    /// More liquid, in boxes.
    #[serde(default, rename = "box")]
    pub boxes: Vec<Region>,
}

/// Spheres much smaller than a cell. The flow carries them and does not feel them. One that
/// touches a wall or an obstacle stays there; one that reaches an opening leaves.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cloud {
    /// How many.
    pub count: usize,
    /// Radius, m.
    pub radius: f64,
    /// Density of the spheres, kg/m³; that of the fluid is `physics.density`.
    pub density: f64,
    /// The box in which they start, spread evenly and with the velocity of the fluid, m.
    pub from: Vec<f64>,
    pub to: Vec<f64>,
    /// When they start, s.
    #[serde(default)]
    pub release: f64,
    /// Resistance after Stokes instead of Schiller and Naumann.
    #[serde(default)]
    pub stokes: bool,
}

/// A rigid body in the fluid: a sphere (a disc in two dimensions) with `radius` or a box with
/// `size`. With `density` it is free: the fluid and `physics.gravity` move it. With `velocity`
/// or `spin` it keeps them, whatever the fluid does. Bodies do not feel each other or walls.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Solid {
    /// Centre of mass at the start, m.
    pub center: [f64; 3],
    /// Radius of a sphere, m.
    pub radius: Option<f64>,
    /// Edges of a box, m.
    pub size: Option<[f64; 3]>,
    /// Density, kg/m³.
    pub density: Option<f64>,
    /// Velocity, m/s.
    pub velocity: Option<[f64; 3]>,
    /// Angular velocity, rad/s.
    pub spin: Option<[f64; 3]>,
}

/// Two fluids of the same density and viscosity that do not mix, after the free-energy model.
/// The domain is full of the first one; drops and boxes hold the second one.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Fluids {
    /// Surface tension, N/m.
    pub tension: f64,
    /// Contact angle on walls, measured in the first fluid, degrees.
    #[serde(default = "right_angle")]
    pub angle: f64,
    /// Half the width of the interface, in cells.
    #[serde(default = "interface")]
    pub width: f64,
    /// How fast the fluids part, in lattice units.
    #[serde(default = "one")]
    pub mobility: f64,
    /// Spheres (discs in two dimensions) of the second fluid.
    #[serde(default)]
    pub drop: Vec<Drop>,
    /// Boxes of the second fluid.
    #[serde(default, rename = "box")]
    pub boxes: Vec<Region>,
}

fn right_angle() -> f64 {
    90.0
}

fn interface() -> f64 {
    1.5
}

/// A sphere, m.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Drop {
    pub center: [f64; 3],
    pub radius: f64,
}

/// A study of uncertain inputs with polynomial chaos.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Uncertainty {
    /// Highest degree of the polynomials.
    #[serde(default = "second_degree")]
    pub order: usize,
    /// Runs per input; more than `order`.
    #[serde(default = "three_points")]
    pub points: usize,
    /// The inputs.
    pub input: Vec<Uncertain>,
}

fn second_degree() -> usize {
    2
}

fn three_points() -> usize {
    3
}

/// A number of the case file that is not known exactly.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Uncertain {
    /// Where it stands in the file: section and name with dots between them, and a number for
    /// a place in a list, such as `physics.viscosity` or `physics.gravity.1`.
    pub key: String,
    /// Lower and upper bound, if all values between them are equally likely.
    pub uniform: Option<[f64; 2]>,
    /// Mean and standard deviation of a normal distribution.
    pub normal: Option<[f64; 2]>,
}

/// A box along the axes, m.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Region {
    pub from: Vec<f64>,
    pub to: Vec<f64>,
}

/// A solid body.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Obstacle {
    Cuboid {
        origin: [f64; 3],
        size: [f64; 3],
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
        /// Place the wall on the true surface instead of on the edges of the cells.
        #[serde(default)]
        curved: bool,
    },
    Cylinder {
        from: [f64; 3],
        to: [f64; 3],
        radius: f64,
        #[serde(default)]
        curved: bool,
    },
    /// A body of revolution around an axis along x, for example a nozzle.
    Revolution {
        /// Any point of the axis; the positions of the profile count from here.
        from: [f64; 3],
        /// Position along the axis and radius, in ascending order. Two points at the same
        /// position make a step.
        profile: Vec<[f64; 2]>,
        #[serde(default)]
        curved: bool,
    },
    /// A closed surface from an STL file.
    Stl {
        /// Path relative to the case file.
        file: String,
        /// Length of one unit of the file, m.
        unit: f64,
        /// Added to all coordinates, m.
        #[serde(default)]
        offset: [f64; 3],
        #[serde(default)]
        curved: bool,
    },
    /// The voxels with one label in a segmented image (NIfTI).
    Mask {
        /// Path relative to the case file.
        file: String,
        label: u16,
        /// Position of the corner of the image, m.
        #[serde(default)]
        offset: [f64; 3],
    },
}

/// The files of a case by their names in the case file.
#[derive(Clone, Default)]
pub(crate) struct Files(pub BTreeMap<String, Arc<Vec<u8>>>);

impl std::fmt::Debug for Files {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.0.keys()).finish()
    }
}

/// Files larger than this are refused.
const MAX_FILES: u64 = 1 << 30;

impl Obstacle {
    pub fn file(&self) -> Option<&str> {
        match self {
            Self::Stl { file, .. } | Self::Mask { file, .. } => Some(file),
            _ => None,
        }
    }
    pub fn curved(&self) -> bool {
        match *self {
            Self::Cuboid { .. } | Self::Mask { .. } => false,
            Self::Sphere { curved, .. }
            | Self::Cylinder { curved, .. }
            | Self::Revolution { curved, .. }
            | Self::Stl { curved, .. } => curved,
        }
    }
}

/// Measure the force on an obstacle.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ForceOn {
    /// Number of the obstacle, counted from 0.
    pub obstacle: usize,
    /// Reference velocity of the coefficients, m/s.
    pub velocity: f64,
    /// Frontal area, m², or height in 2D, m.
    pub area: f64,
    /// Length in the Strouhal number, m. Default: the height in 2D, `physics.length` in 3D.
    pub length: Option<f64>,
}

/// Measure where the flow behind a step returns to the floor, the lower y wall.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Behind {
    /// Number of the obstacle, counted from 0. It must be a cuboid.
    pub obstacle: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub(crate) enum Face {
    #[serde(rename = "x-")]
    XMin,
    #[serde(rename = "x+")]
    XMax,
    #[serde(rename = "y-")]
    YMin,
    #[serde(rename = "y+")]
    YMax,
    #[serde(rename = "z-")]
    ZMin,
    #[serde(rename = "z+")]
    ZMax,
}

impl Face {
    pub fn axis(self) -> usize {
        self as usize / 2
    }
    pub fn upper(self) -> bool {
        self as usize % 2 == 1
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Profile {
    #[default]
    Uniform,
    /// Parabola between the walls; the given velocity is the peak.
    Parabolic,
    /// Developed flow in a round pipe; the given velocity is the peak. The circle has the
    /// centre and the area of the opening.
    Round,
}

/// A face, or a moving wall, with a prescribed velocity or pressure.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Opening {
    pub face: Face,
    /// m/s
    pub velocity: Option<[f64; 3]>,
    /// Gauge pressure, Pa.
    pub pressure: Option<f64>,
    /// Temperature of the fluid that comes in, K. Without it the heat leaves through the
    /// opening. Only with `[heat]`.
    pub temperature: Option<f64>,
    #[serde(default)]
    pub profile: Profile,
    #[serde(default = "interpolated")]
    pub method: Method,
}

fn interpolated() -> Method {
    Method::Interpolated
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Run {
    /// Simulated time at which the run ends, s.
    pub max_time: f64,
    /// Simulated time between two reports, s.
    pub interval: f64,
    /// Raise the velocity of all openings smoothly from zero over this time, s. Shorter than
    /// `max_time`; the force is evaluated and the residual compared afterwards.
    #[serde(default)]
    pub start_up: f64,
    /// Write the flow of every interval into a Zarr group, `<name>.zarr`.
    #[serde(default)]
    pub series: bool,
    /// Stop when the kinetic energy changes by less than this fraction per interval.
    pub residual: Option<f64>,
    /// Refuse a case that needs more memory than this.
    #[serde(default = "max_memory_gib")]
    pub max_memory_gib: f64,
}

fn max_memory_gib() -> f64 {
    8.0
}

/// What the result is compared with.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Reference {
    /// Steady flow along x between plane walls normal to y, for the fluid of the case.
    Poiseuille,
    /// Steady flow in a circular pipe along x, for the fluid of the case.
    Pipe,
    /// Buoyant flow in a square cavity with a hot wall at x- and a cold one at x+
    /// (de Vahl Davis 1983).
    NaturalConvection,
    /// Centre-line velocity of the lid-driven cavity at Re = 100 (Ghia et al. 1982).
    GhiaRe100,
}

impl Case {
    /// The study of uncertain inputs that the case asks for.
    pub fn uncertainty(&self) -> Option<&Uncertainty> {
        self.uncertainty.as_ref()
    }

    /// Parse a case file. Unknown keys are errors. A case that names other files needs
    /// [`from_file`](Self::from_file).
    pub fn from_toml(text: &str) -> Result<Self, CaseError> {
        Ok(toml::from_str(text)?)
    }
    /// Parse a case whose files the caller has already, for example from an upload. The case
    /// opens nothing itself: `find` gives the contents for a name.
    pub fn from_toml_with(
        text: &str,
        find: impl Fn(&str) -> Option<Arc<Vec<u8>>>,
    ) -> Result<Self, CaseError> {
        let mut case = Self::from_toml(text)?;
        let mut left = MAX_FILES;
        for name in case.file_names()? {
            // the check names a file that is missing
            if let Some(bytes) = find(&name) {
                let Some(rest) = left.checked_sub(bytes.len() as u64) else {
                    return invalid(format!("{name}: the files are larger than 1 GiB together"));
                };
                left = rest;
                case.files.0.insert(name, bytes);
            }
        }
        Ok(case)
    }
    /// Read a case file and the geometry files that it names: at most 16, with 1 GiB together.
    /// Their paths are relative to the case file and must not leave its directory, also not
    /// through a link.
    pub fn from_file(path: &Path) -> Result<Self, CaseError> {
        let mut case = Self::from_toml(&std::fs::read_to_string(path)?)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let mut left = MAX_FILES;
        for name in case.file_names()? {
            let mut parts = Path::new(&name).components();
            if name.is_empty() || !parts.all(|c| matches!(c, Component::Normal(_))) {
                return invalid(format!(
                    "{name}: give a path below the directory of the case file"
                ));
            }
            let file = dir.join(&name);
            let bad = |e| CaseError::File(name.clone(), e);
            let file = file.canonicalize().map_err(bad)?;
            let home = if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            };
            if !file.starts_with(home.canonicalize()?) {
                return invalid(format!(
                    "{name}: leads out of the directory of the case file"
                ));
            }
            // opening a pipe would wait for its writer
            if !std::fs::metadata(&file).map_err(bad)?.is_file() {
                return invalid(format!("{name}: not a file"));
            }
            let mut bytes = Vec::new();
            let open = std::fs::File::open(&file).map_err(bad)?;
            open.take(left + 1).read_to_end(&mut bytes).map_err(bad)?;
            let Some(rest) = left.checked_sub(bytes.len() as u64) else {
                return invalid(format!("{name}: the files are larger than 1 GiB together"));
            };
            left = rest;
            case.files.0.insert(name, Arc::new(bytes));
        }
        Ok(case)
    }
    /// Names of the files that obstacles and vessels need.
    fn file_names(&self) -> Result<Vec<String>, CaseError> {
        let bodies = self.obstacle.iter().chain(&self.vessel);
        let names = bodies.filter_map(|o| o.file().map(str::to_string));
        let names: Vec<_> = names.collect();
        if names.len() > 16 {
            return invalid("at most 16 obstacles and vessels with files");
        }
        Ok(names)
    }
    /// Name of the case; also the stem of its output files.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// One-line description.
    pub fn description(&self) -> &str {
        &self.description
    }
    /// The same case with another number of cells per characteristic length.
    pub fn with_resolution(mut self, cells: usize) -> Self {
        self.numerics.resolution = cells;
        self
    }
    /// The same case, refused by the check if it needs more memory than this. A stricter
    /// limit in the file stays in force.
    pub fn with_memory_limit(mut self, gib: f64) -> Self {
        self.run.max_memory_gib = self.run.max_memory_gib.min(gib);
        self
    }
    /// Everything that a checkpoint must have in common with the run that loads it.
    pub(crate) fn fingerprint(&self) -> u64 {
        olb_io::fingerprint(&format!(
            "{:?}",
            (
                &self.physics,
                &self.numerics,
                &self.domain,
                &self.obstacle,
                &self.opening,
                self.run.interval,
                self.run.start_up,
                (&self.rheology, &self.heat, &self.vessel),
                (&self.particles, &self.body, &self.fluids),
                self.files
                    .0
                    .values()
                    .map(|b| olb_io::fingerprint_bytes(b))
                    .collect::<Vec<_>>(),
            )
        ))
    }
    pub(crate) fn dim(&self) -> usize {
        if self.lattice == Lattice::D2Q9 { 2 } else { 3 }
    }
    pub(crate) fn forced(&self) -> bool {
        self.physics.acceleration != [0.0; 3]
            || self.buoyant()
            || self.liquid.is_some()
            || self.fluids.is_some()
    }
    pub(crate) fn buoyant(&self) -> bool {
        let push = |h: &Heat| h.expansion != 0.0 && h.gravity != [0.0; 3];
        self.heat.as_ref().is_some_and(push)
    }
}
