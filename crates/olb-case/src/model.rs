// SPDX-License-Identifier: GPL-3.0-or-later
//! The case file. All quantities are in SI units.
//!
//! The fields stay private to the crate: outside, a case is only ever a checked whole.

use crate::CaseError;
use serde::Deserialize;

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
    pub(crate) numerics: Numerics,
    pub(crate) domain: Domain,
    #[serde(default)]
    pub(crate) obstacle: Vec<Obstacle>,
    #[serde(default)]
    pub(crate) opening: Vec<Opening>,
    pub(crate) run: Run,
    pub(crate) force: Option<ForceOn>,
    pub(crate) reattachment: Option<Behind>,
    pub(crate) reference: Option<Reference>,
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
    /// Body force per unit mass, m/s².
    #[serde(default)]
    pub acceleration: [f64; 3],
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
}

impl Obstacle {
    pub fn curved(&self) -> bool {
        match *self {
            Self::Cuboid { .. } => false,
            Self::Sphere { curved, .. } | Self::Cylinder { curved, .. } => curved,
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
    /// Plane Poiseuille flow along x between walls normal to y.
    Poiseuille,
    /// Centre-line velocity of the lid-driven cavity at Re = 100 (Ghia et al. 1982).
    GhiaRe100,
}

impl Case {
    /// Parse a case file. Unknown keys are errors.
    pub fn from_toml(text: &str) -> Result<Self, CaseError> {
        Ok(toml::from_str(text)?)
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
            )
        ))
    }
    pub(crate) fn dim(&self) -> usize {
        if self.lattice == Lattice::D2Q9 { 2 } else { 3 }
    }
    pub(crate) fn forced(&self) -> bool {
        self.physics.acceleration != [0.0; 3]
    }
}
