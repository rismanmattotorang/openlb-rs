// SPDX-License-Identifier: GPL-3.0-or-later
//! Checks before the first time step.

use crate::model::{Case, Face, Method, Model, Obstacle, Opening, Precision, Profile, Reference};
use crate::{CaseError, invalid};
use olb_boundary::{Boundary, Bouzidi, check_boundary};
use olb_cell::Params;
use olb_comm::{Communicator, Solo};
use olb_core::units::{Density, Length, Pressure, Velocity, Viscosity};
use olb_core::{Float, UnitConverter};
use olb_descriptor::{D2Q5, D2Q9, D3Q7, D3Q19, D3Q27, Descriptor};
use olb_geometry::{
    CuboidDecomposition, Indicator, Mask, Mesh, Point, Shape, SuperGeometry, Surface,
};
use olb_lattice::{BlockSpec, BulkKernel, LatticeSpec, SuperLattice};
use std::fmt;
use std::sync::Arc;

/// Material numbers that the runner uses.
pub(crate) const FLUID: u16 = 1;
pub(crate) const WALL: u16 = 2;
pub(crate) const FIRST_OPENING: u16 = 3;

/// Largest admissible lattice velocity. The compressibility error grows with its square.
pub(crate) const MAX_LATTICE_VELOCITY: f64 = 0.3;

/// Largest admissible deviation of a prescribed lattice density from 1.
pub(crate) const MAX_DENSITY_CHANGE: f64 = 0.2;

/// Result of a successful check.
#[derive(Clone, Debug)]
pub struct Preflight {
    /// Lattice, for example D3Q19.
    pub lattice: &'static str,
    /// Edge lengths of the simulated domain, between the walls.
    pub domain: [Length; 3],
    /// Mach number of the characteristic velocity.
    pub mach: f64,
    /// Cells of the grid.
    pub cells: usize,
    /// Cells in blocks; blocks outside the model are not stored.
    pub stored_cells: usize,
    /// Cells that hold fluid.
    pub fluid_cells: usize,
    /// Time steps until the end of the run.
    pub steps: u64,
    /// Bytes for the populations of one lattice.
    pub population_bytes: usize,
    /// Bytes that the run writes: image, checkpoint and time series.
    pub output_bytes: f64,
    /// Reynolds number.
    pub reynolds: f64,
    /// Characteristic velocity in lattice units.
    pub lattice_velocity: f64,
    /// Relaxation time in lattice units.
    pub relaxation_time: f64,
    /// Points that deserve attention but do not prevent the run.
    pub warnings: Vec<String>,
}

/// What a cell belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Part {
    /// Not part of the model.
    Outside,
    /// Fluid.
    Fluid,
    /// A wall, or an obstacle that acts like one.
    Wall,
    /// An obstacle with a curved wall, or one whose force is measured.
    Obstacle,
    /// An opening.
    Opening,
}

/// The geometry of a case before its run.
#[derive(Clone, Debug)]
pub struct Preview {
    /// Cells per axis.
    pub size: [usize; 3],
    /// Distance between them, m.
    pub spacing: f64,
    /// Position of the first one, m.
    pub origin: [f64; 3],
    /// Part of every cell, x fastest.
    pub parts: Vec<Part>,
}

impl Preview {
    /// As bytes, little-endian: `OLBG`, version 1 and the cells per axis (`u32`), spacing and
    /// origin (`f64`), then one byte per cell: 0 outside, 1 fluid, 2 wall, 3 obstacle,
    /// 4 opening.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(52 + self.parts.len());
        out.extend(b"OLBG");
        out.extend(1u32.to_le_bytes());
        for n in self.size {
            out.extend((n as u32).to_le_bytes());
        }
        for v in [self.spacing].iter().chain(&self.origin) {
            out.extend(v.to_le_bytes());
        }
        out.extend(self.parts.iter().map(|&p| p as u8));
        out
    }
}

impl fmt::Display for Preflight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [x, y, z] = self.domain.map(Length::si);
        writeln!(f, "lattice            {}", self.lattice)?;
        writeln!(f, "domain             {x:.6} x {y:.6} x {z:.6} m")?;
        writeln!(
            f,
            "cells              {} ({} fluid, {} stored)",
            self.cells, self.fluid_cells, self.stored_cells
        )?;
        writeln!(f, "steps              {} at most", self.steps)?;
        writeln!(
            f,
            "populations        {:.1} MiB",
            self.population_bytes as f64 / 1048576.0
        )?;
        writeln!(
            f,
            "output             {:.1} MiB at most",
            self.output_bytes / 1048576.0
        )?;
        writeln!(f, "Reynolds number    {:.4}", self.reynolds)?;
        writeln!(f, "lattice velocity   {:.5}", self.lattice_velocity)?;
        writeln!(f, "Mach number        {:.5}", self.mach)?;
        write!(f, "relaxation time    {:.5}", self.relaxation_time)?;
        for w in &self.warnings {
            write!(f, "\nwarning: {w}")?;
        }
        Ok(())
    }
}

fn point(p: [f64; 3]) -> Point {
    Point::new(p[0], p[1], p[2])
}

/// Everything the runner needs, in checked form.
pub(crate) struct Setup {
    pub converter: UnitConverter,
    pub geometry: SuperGeometry,
    pub lattice: LatticeSpec,
    pub bodies: Vec<CurvedBody>,
    pub processes: Arc<dyn Communicator>,
}

impl Setup {
    /// An empty lattice on the grid, spread over the processes so that everyone holds about
    /// the same number of cells, in blocks that follow each other.
    pub fn spread<R: Float, D: Descriptor>(
        &self,
        kernel: Box<dyn BulkKernel<R, D>>,
        params: Params<R>,
    ) -> Result<SuperLattice<R, D>, CaseError> {
        let spec = self.lattice.clone();
        let cells = |b: &BlockSpec| b.size.iter().product::<usize>();
        let all: usize = spec.blocks.iter().map(cells).sum();
        let mut before = 0;
        let rank_of = spec.blocks.iter().map(|b| {
            // the process that owns the middle cell of the block
            let middle = 2 * before + cells(b);
            before += cells(b);
            middle * self.processes.size() / (2 * all)
        });
        let rank_of = rank_of.collect();
        let processes = self.processes.clone();
        let lattice = SuperLattice::distributed(kernel, spec, params, processes, rank_of);
        Ok(lattice?)
    }
}

/// A body whose wall lies between the cells.
pub(crate) struct CurvedBody {
    name: String,
    pub material: u16,
    pub surface: Box<dyn Surface>,
}

/// The space around a body.
struct Outside(Box<dyn Surface>);

impl Indicator for Outside {
    fn contains(&self, p: Point) -> bool {
        !self.0.contains(p)
    }
}
impl Surface for Outside {
    fn distance(&self, from: Point, direction: Point) -> Option<Length> {
        // bisection between a point in the fluid and one in the wall
        (|p: Point| self.contains(p)).distance(from, direction)
    }
}

/// A body that was moved. Coordinates of the body are those of its file.
struct Moved<T> {
    body: T,
    by: [f64; 3],
}

impl<T> Moved<T> {
    fn back(&self, p: Point) -> Point {
        let p = p.si();
        point(std::array::from_fn(|d| p[d] - self.by[d]))
    }
}
impl Indicator for Moved<Mesh> {
    fn contains(&self, p: Point) -> bool {
        self.body.contains(self.back(p))
    }
}
impl Surface for Moved<Mesh> {
    fn distance(&self, from: Point, direction: Point) -> Option<Length> {
        self.body.distance(self.back(from), direction)
    }
}
impl Indicator for Moved<(Mask, u16)> {
    fn contains(&self, p: Point) -> bool {
        self.body.0.label(self.back(p)) == Some(self.body.1)
    }
}
impl Surface for Moved<(Mask, u16)> {}

/// Does the periodic image of a body reach a cell that the body itself does not cover?
fn crosses(shape: &dyn Surface, g: &SuperGeometry, axis: usize) -> bool {
    let grid = g.grid();
    let period = grid.size()[axis] as i32;
    grid.iter().any(|r| {
        [-period, period].iter().any(|shift| {
            let mut image = r;
            image[axis] += shift;
            shape.contains(grid.position(image)) && !shape.contains(grid.position(r))
        })
    })
}

impl Obstacle {
    /// The body as a formula; `None` if it comes from a file.
    fn shape(&self) -> Option<Shape> {
        Some(match *self {
            Self::Stl { .. } | Self::Mask { .. } | Self::Revolution { .. } => return None,
            Self::Cuboid { origin, size } => Shape::Cuboid {
                origin: point(origin),
                extent: point(size),
            },
            Self::Sphere { center, radius, .. } => Shape::Sphere {
                center: point(center),
                radius: Length::new(radius),
            },
            Self::Cylinder {
                from, to, radius, ..
            } => Shape::Cylinder {
                from: point(from),
                to: point(to),
                radius: Length::new(radius),
            },
        })
    }
}

impl Case {
    /// Check the case without running it.
    pub fn check(&self) -> Result<Preflight, CaseError> {
        self.setup(1).map(|s| self.preflight(&s))
    }

    /// The materials of the cells, as the solver sees the geometry. If there are more than
    /// `most`, every second cell along each axis is taken, or every third and so on.
    pub fn preview(&self, most: usize) -> Result<Preview, CaseError> {
        let s = self.setup(1)?;
        let (g, all) = (s.geometry.grid(), s.geometry.materials());
        let size = g.size();
        let thin = |k: usize| size.map(|n| n.div_ceil(k));
        let cells = |k: usize| thin(k).iter().product::<usize>();
        let every = (1..).find(|&k| cells(k) <= most.max(1)).unwrap_or(1);
        let openings = FIRST_OPENING as usize + self.opening.len();
        let part = |m| match m {
            0 => Part::Outside,
            FLUID => Part::Fluid,
            WALL => Part::Wall,
            m if (m as usize) < openings => Part::Opening,
            _ => Part::Obstacle,
        };
        let mut parts = Vec::with_capacity(cells(every));
        // the grid runs fastest along z, pictures run fastest along x
        let [nx, ny, nz] = size.map(|n| n as i32);
        for z in (0..nz).step_by(every) {
            for y in (0..ny).step_by(every) {
                let row = (0..nx).step_by(every).map(|x| all[g.index([x, y, z])]);
                parts.extend(row.map(part));
            }
        }
        Ok(Preview {
            size: thin(every),
            spacing: g.dx().si() * every as f64,
            origin: g.origin().si(),
            parts,
        })
    }

    fn q(&self) -> usize {
        self.lattice_name().1
    }

    fn lattice_name(&self) -> (&'static str, usize) {
        use crate::model::Lattice as L;
        match self.lattice {
            L::D2Q9 => ("D2Q9", D2Q9::Q),
            L::D3Q19 => ("D3Q19", D3Q19::Q),
            L::D3Q27 => ("D3Q27", D3Q27::Q),
        }
    }

    pub(crate) fn walls(&self) -> Boundary {
        match self.domain.walls {
            Method::BounceBack => Boundary::BounceBack,
            Method::Interpolated => Boundary::InterpolatedVelocity,
            Method::Local => Boundary::LocalVelocity,
        }
    }

    fn file(&self, name: &str) -> Result<&[u8], CaseError> {
        match self.files.0.get(name) {
            Some(bytes) => Ok(bytes),
            None => invalid(format!(
                "the case needs the file {name}; only a case that is itself a file can name others"
            )),
        }
    }

    /// Surface of an obstacle or a vessel. The ends of a cylinder that spans a periodic axis
    /// are no surface: they move out of the way.
    fn body(&self, o: &Obstacle, dx: f64) -> Result<Box<dyn Surface>, CaseError> {
        match o {
            Obstacle::Stl {
                file, unit, offset, ..
            } => {
                let body = Mesh::from_stl(self.file(file)?, Length::new(*unit));
                let body = body.map_err(|e| CaseError::Invalid(format!("{file}: {e}")))?;
                return Ok(Box::new(Moved { body, by: *offset }));
            }
            Obstacle::Mask {
                file,
                label,
                offset,
            } => {
                let mask = olb_io::read_nifti(self.file(file)?);
                let mask = mask.map_err(|e| CaseError::Invalid(format!("{file}: {e}")))?;
                // the origin of a mask is the centre of its first voxel
                let half = mask.spacing.si().map(|h| 0.5 * h);
                return Ok(Box::new(Moved {
                    by: std::array::from_fn(|d| offset[d] + half[d]),
                    body: (mask, *label),
                }));
            }
            Obstacle::Revolution { from, profile, .. } => {
                let [mut start, mut end] = [profile[0], profile[profile.len() - 1]];
                // an end on or beyond a face is an opening: move it out of the way
                let [low, high] = [start[0] + from[0], end[0] + from[0]];
                if low <= 0.0 {
                    start[0] -= 4.0 * dx;
                }
                if high >= self.domain.size[0] {
                    end[0] += 4.0 * dx;
                }
                let whole: Vec<_> = [&[start], &profile[..], &[end]].concat();
                let body = Mesh::revolution(point(*from), &whole);
                let body = body.map_err(|e| CaseError::Invalid(format!("revolution: {e}")))?;
                return Ok(Box::new(Moved { body, by: [0.0; 3] }));
            }
            _ => {}
        }
        let shape = o.shape();
        let Some(Shape::Cylinder { from, to, radius }) = shape else {
            return match shape {
                Some(s) => Ok(Box::new(s)),
                None => invalid("this shape needs a file"),
            };
        };
        let (mut a, mut b) = (from.si(), to.si());
        for d in 0..self.dim() {
            let along = (0..3).all(|e| e == d || a[e] == b[e]);
            let [low, high] = [a[d].min(b[d]), a[d].max(b[d])];
            let end = self.domain.size[d];
            if self.is_periodic(d) && along && low <= 0.0 && high >= end - dx {
                (a[d], b[d]) = (low - end, high + end);
            }
        }
        Ok(Box::new(Shape::Cylinder {
            from: point(a),
            to: point(b),
            radius,
        }))
    }

    /// Solid bodies with a wall of their own, with their material: the obstacles that are
    /// not part of the ordinary walls, and the space around the vessel.
    pub(crate) fn curved_bodies(&self, dx: f64) -> Result<Vec<CurvedBody>, CaseError> {
        let mut out = Vec::new();
        for (k, o) in self.obstacle.iter().enumerate().filter(|(_, o)| o.curved()) {
            out.push(CurvedBody {
                name: format!("obstacle {k}"),
                material: self.material_of(k),
                surface: self.body(o, dx)?,
            });
        }
        if let Some(v) = self.vessel.as_ref().filter(|v| v.curved()) {
            out.push(CurvedBody {
                name: "vessel".into(),
                material: self.vessel_material(),
                surface: Box::new(Outside(self.body(v, dx)?)),
            });
        }
        Ok(out)
    }

    pub(crate) fn vessel_material(&self) -> u16 {
        match &self.vessel {
            Some(v) if v.curved() => {
                FIRST_OPENING + (self.opening.len() + self.obstacle.len()) as u16
            }
            _ => WALL,
        }
    }

    /// What the user should know about the walls of the obstacles.
    fn wall_warnings(&self, g: &SuperGeometry, bodies: &[CurvedBody]) -> Vec<String> {
        use crate::model::Lattice as L;
        let mut warnings = Vec::new();
        for b in bodies {
            let (name, material, shape) = (&b.name, b.material, &*b.surface);
            let f = match self.lattice {
                L::D2Q9 => Bouzidi::<f64>::new::<D2Q9>(g, material, FLUID, shape).1,
                L::D3Q19 => Bouzidi::<f64>::new::<D3Q19>(g, material, FLUID, shape).1,
                L::D3Q27 => Bouzidi::<f64>::new::<D3Q27>(g, material, FLUID, shape).1,
            };
            if f.missed + f.enclosed > 0 {
                warnings.push(format!(
                    "{name}: {} of {} links to its surface use half-way bounce-back, because a wall or another body is too close",
                    f.missed + f.enclosed,
                    f.links
                ));
            }
        }
        if let Some(f) = &self.force {
            let own = self.material_of(f.obstacle);
            let z = if self.dim() == 3 { -1..=1 } else { 0..=0 };
            let touches = |r: [i32; 3]| {
                (-1..=1).any(|x| {
                    (-1..=1).any(|y| {
                        z.clone().any(|z| {
                            let m = g.get([r[0] + x, r[1] + y, r[2] + z]);
                            m > FLUID && m != own
                        })
                    })
                })
            };
            if g.grid().iter().any(|r| g.get(r) == own && touches(r)) {
                warnings.push(format!(
                    "force: obstacle {} touches a wall or an opening; its force leaves out the links there and depends on the reference pressure",
                    f.obstacle
                ));
            }
        }
        warnings
    }

    /// Material of an obstacle. Those that need attention later have their own.
    pub(crate) fn material_of(&self, obstacle: usize) -> u16 {
        let measured = self.force.as_ref().is_some_and(|f| f.obstacle == obstacle);
        if measured || self.obstacle[obstacle].curved() {
            FIRST_OPENING + (self.opening.len() + obstacle) as u16
        } else {
            WALL
        }
    }

    pub(crate) fn is_periodic(&self, axis: usize) -> bool {
        self.domain.periodic.iter().any(|&a| a as usize == axis)
    }

    /// Distance from the first and the last cell of an axis to the end of the domain, in
    /// cells. A bounce-back wall acts half a cell inside its own cells; all other boundary
    /// conditions act on the cells themselves.
    pub(crate) fn overhang(&self, axis: usize) -> [f64; 2] {
        if axis >= self.dim() || self.is_periodic(axis) {
            return [0.0; 2];
        }
        [false, true].map(|upper| {
            let open = |o: &Opening| o.face.axis() == axis && o.face.upper() == upper;
            let wall = !self.opening.iter().any(open);
            if wall && self.domain.walls == Method::BounceBack {
                0.5
            } else {
                0.0
            }
        })
    }

    fn domain_size(&self, s: &Setup) -> [f64; 3] {
        let (size, dx) = (s.geometry.grid().size(), s.converter.dx().si());
        std::array::from_fn(|d| {
            let intervals = if d >= self.dim() || self.is_periodic(d) {
                size[d] as f64
            } else {
                (size[d] - 1) as f64
            };
            dx * (intervals - self.overhang(d).iter().sum::<f64>())
        })
    }

    pub(crate) fn preflight(&self, s: &Setup) -> Preflight {
        let c = &s.converter;
        let bytes = if self.precision == Precision::F32 {
            4
        } else {
            8
        };
        let mut warnings = Vec::new();
        let (tau, u) = (c.relaxation_time(), c.char_lattice_velocity());
        if tau < 0.51 && self.numerics.collision != Model::SmagorinskyBgk {
            warnings.push(format!(
                "the relaxation time {tau:.4} is close to the stability limit 0.5"
            ));
        }
        if tau > 2.0 {
            warnings.push(format!(
                "the relaxation time {tau:.3} is large; walls become inaccurate"
            ));
        }
        if u > 0.15 {
            warnings.push(format!(
                "the lattice velocity {u:.3} causes a compressibility error of order {:.0} %",
                300.0 * u * u
            ));
        }
        warnings.extend(self.rheology_warning(c));
        if self.rheology.is_some() && !self.opening.is_empty() {
            warnings.push(
                "rheology: cells on an opening use the constant physics.viscosity".to_string(),
            );
        }
        if let Some(h) = &self.heat {
            let inv_cs2 = if self.dim() == 2 {
                D2Q5::inv_cs2::<f64>()
            } else {
                D3Q7::inv_cs2::<f64>()
            };
            let tau = h.relaxation_time(c, inv_cs2);
            if !(0.51..2.0).contains(&tau) {
                warnings.push(format!(
                    "heat: the relaxation time {tau:.4} of the temperature is outside 0.51 to 2; expect oscillations or inaccurate walls"
                ));
            }
        }
        let domain = self.domain_size(s);
        let asked = &self.domain.size;
        if (asked.iter().zip(&domain)).any(|(a, d)| (a - d).abs() > 1e-6 * a) {
            warnings.push(format!(
                "the domain is not a whole number of cells: {asked:?} m was asked for, {:?} m is simulated",
                &domain[..asked.len()]
            ));
        }
        warnings.extend(self.wall_warnings(&s.geometry, &s.bodies));
        Preflight {
            lattice: self.lattice_name().0,
            domain: domain.map(Length::new),
            mach: c.mach(),
            cells: s.geometry.grid().cells(),
            stored_cells: s
                .lattice
                .blocks
                .iter()
                .map(|b| b.size.iter().product::<usize>())
                .sum(),
            fluid_cells: s.geometry.count(FLUID),
            steps: self.steps(c),
            population_bytes: s.geometry.grid().cells() * self.q() * bytes,
            output_bytes: self.output_estimate(s),
            reynolds: c.reynolds(),
            lattice_velocity: u,
            relaxation_time: tau,
            warnings,
        }
    }

    pub(crate) fn steps(&self, c: &UnitConverter) -> u64 {
        c.lattice_time(olb_core::units::Time::new(self.run.max_time))
            .max(1) as u64
    }

    fn converter(&self) -> Result<UnitConverter, CaseError> {
        let (p, n) = (&self.physics, &self.numerics);
        let (l, u) = (Length::new(p.length), Velocity::new(p.velocity));
        let (nu, rho) = (Viscosity::new(p.viscosity), Density::new(p.density));
        // cs² = 1/3 on all lattices of the case model
        let cs2 = D2Q9::CS2;
        Ok(match (n.lattice_velocity, n.relaxation_time) {
            (Some(v), None) => UnitConverter::from_resolution_and_lattice_velocity(
                cs2,
                n.resolution,
                v,
                l,
                u,
                nu,
                rho,
            )?,
            (None, Some(t)) => UnitConverter::from_resolution_and_relaxation_time(
                cs2,
                n.resolution,
                t,
                l,
                u,
                nu,
                rho,
            )?,
            _ => return invalid("numerics: give either lattice_velocity or relaxation_time"),
        })
    }

    fn validate(&self, c: &UnitConverter) -> Result<(), CaseError> {
        let dim = self.dim();
        let name_ok = !self.name.is_empty()
            && self
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if !name_ok {
            return invalid("name: use letters, digits, '-' and '_' only");
        }
        // it becomes the name of files, which most systems limit to 255 bytes
        if self.name.len() > 100 {
            return invalid("name: at most 100 characters");
        }
        if self.domain.size.len() != dim {
            return invalid(format!(
                "domain.size: a {dim}-dimensional lattice needs {dim} values"
            ));
        }
        if self
            .domain
            .size
            .iter()
            .any(|v| !(v.is_finite() && *v > 0.0))
        {
            return invalid("domain.size: edge lengths must be positive");
        }
        let u = c.char_lattice_velocity();
        if u > MAX_LATTICE_VELOCITY {
            return invalid(format!(
                "the lattice velocity {u:.3} exceeds {MAX_LATTICE_VELOCITY}: raise the resolution or lower the time step"
            ));
        }
        let limit = self.run.max_memory_gib;
        if !(limit.is_finite() && limit > 0.0) {
            return invalid("run.max_memory_gib must be positive");
        }
        let gib = self.memory_estimate(c) / f64::from(1 << 30);
        if gib > limit {
            return invalid(format!(
                "the case needs about {gib:.1} GiB, more than run.max_memory_gib = {limit}: lower the resolution or raise the limit"
            ));
        }
        self.validate_obstacles()?;
        self.validate_liquid()?;
        self.validate_refine()?;
        self.validate_cloud()?;
        self.validate_bodies()?;
        self.validate_fluids()?;
        let n = &self.numerics;
        if !(n.smagorinsky.is_finite()
            && n.smagorinsky >= 0.0
            && n.magic.is_finite()
            && n.magic > 0.0)
        {
            return invalid(
                "numerics: smagorinsky must not be negative and magic must be positive",
            );
        }
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if !finite(&self.physics.acceleration) || (dim == 2 && self.physics.acceleration[2] != 0.0)
        {
            return invalid("physics.acceleration: not a vector of the domain");
        }
        self.validate_fluid(c)?;
        if self.forced() && matches!(n.collision, Model::ConstRhoBgk | Model::Rlb) {
            return invalid(
                "this collision model has no forced variant; use bgk, trt or smagorinsky_bgk",
            );
        }
        let r = &self.run;
        if !(finite(&[r.max_time, r.interval]) && r.max_time > 0.0 && r.interval > 0.0) {
            return invalid("run: max_time and interval must be positive");
        }
        if !(r.start_up.is_finite() && r.start_up >= 0.0) {
            return invalid("run.start_up must not be negative");
        }
        if r.start_up > 0.0 {
            if r.start_up >= r.max_time {
                return invalid("run.start_up must be shorter than run.max_time");
            }
            if self.opening.iter().all(|o| o.velocity.is_none()) {
                return invalid("run.start_up needs an opening with a velocity");
            }
        }
        if let Some(f) = &self.force {
            if f.obstacle >= self.obstacle.len() {
                return invalid(format!("force: there is no obstacle {}", f.obstacle));
            }
            let positive = |v: f64| v.is_finite() && v > 0.0;
            if ![f.velocity, f.area, f.length.unwrap_or(1.0)]
                .map(positive)
                .iter()
                .all(|&ok| ok)
            {
                return invalid("force: velocity, area and length must be positive");
            }
        }
        if let Some(b) = &self.reattachment {
            let on_floor = match self.obstacle.get(b.obstacle) {
                Some(Obstacle::Cuboid { origin, size }) => {
                    origin[1] <= 0.0 && origin[1] + size[1] > 0.0
                }
                _ => false,
            };
            if dim != 2 || !on_floor || self.is_periodic(1) {
                return invalid(
                    "reattachment: needs a cuboid obstacle that stands on the lower y wall of a D2Q9 channel",
                );
            }
        }
        if r.residual.is_some_and(|e| !(e.is_finite() && e > 0.0)) {
            return invalid("run.residual must be positive");
        }
        for (k, o) in self.opening.iter().enumerate() {
            let axis = o.face.axis();
            if axis >= dim || self.domain.periodic.iter().any(|&a| a as usize == axis) {
                return invalid(format!(
                    "opening {k}: this face does not exist or is periodic"
                ));
            }
            if self.opening[..k].iter().any(|p| p.face == o.face) {
                return invalid(format!("opening {k}: the face already has an opening"));
            }
            if o.method == Method::BounceBack {
                return invalid(format!("opening {k}: method must be interpolated or local"));
            }
            if o.temperature.is_some() && self.heat.is_none() {
                return invalid(format!(
                    "opening {k}: a temperature needs the section [heat]"
                ));
            }
            match (o.velocity, o.pressure) {
                (Some(v), None) if finite(&v) && (dim == 3 || v[2] == 0.0) => {}
                (None, Some(p)) if p.is_finite() && o.profile == Profile::Uniform => {}
                _ => {
                    return invalid(format!(
                        "opening {k}: give either a velocity or a uniform pressure"
                    ));
                }
            }
            if let Some(v) = o.velocity {
                let u =
                    c.lattice_velocity(Velocity::new(v.iter().map(|x| x * x).sum::<f64>().sqrt()));
                if u > MAX_LATTICE_VELOCITY {
                    return invalid(format!(
                        "opening {k}: its velocity is {u:.3} in lattice units, more than {MAX_LATTICE_VELOCITY}; physics.velocity should be the largest velocity"
                    ));
                }
            }
            if let Some(p) = o.pressure {
                let rho = c.density_from_pressure(Pressure::new(p));
                if (rho - 1.0).abs() > MAX_DENSITY_CHANGE {
                    return invalid(format!(
                        "opening {k}: its pressure changes the lattice density to {rho:.3}; at most {MAX_DENSITY_CHANGE} from 1 is admissible"
                    ));
                }
            }
            let through = o.velocity.is_none_or(|v| v[axis] != 0.0);
            if through && n.collision == Model::ConstRhoBgk {
                return invalid(format!(
                    "opening {k}: const_rho_bgk holds the total mass constant and works only without inflow and outflow; use bgk or trt"
                ));
            }
        }
        if self.domain.periodic.iter().any(|&a| a as usize >= dim) {
            return invalid("domain.periodic: this axis does not exist");
        }
        let periodic_x = self.domain.periodic.iter().any(|&a| a as usize == 0);
        match self.reference {
            Some(Reference::Poiseuille) => {
                let a = self.physics.acceleration;
                let driven = (periodic_x && a[0] != 0.0 && a[1] == 0.0) || self.inflow().is_some();
                if dim != 2 || !driven || !self.obstacle.is_empty() || self.vessel.is_some() {
                    return invalid(
                        "reference poiseuille: needs an empty D2Q9 channel along x, periodic with an acceleration or with a parabolic inflow at x-",
                    );
                }
                if self.rheology.is_some() && self.inflow().is_some() {
                    return invalid(
                        "reference poiseuille: with a rheology the channel must be periodic and driven by an acceleration",
                    );
                }
            }
            Some(Reference::GhiaRe100) => {
                let p = &self.physics;
                let lid = match self.opening.as_slice() {
                    [o] => {
                        o.face == Face::YMax
                            && o.profile == Profile::Uniform
                            && o.velocity == Some([p.velocity, 0.0, 0.0])
                    }
                    _ => false,
                };
                let square = self.domain.size == [p.length; 2] && self.domain.periodic.is_empty();
                let empty = self.obstacle.is_empty() && !self.forced();
                if !(dim == 2 && lid && square && empty && (c.reynolds() - 100.0).abs() < 1e-6) {
                    return invalid(
                        "reference ghia_re100: needs an empty square D2Q9 cavity at Re = 100 whose y+ face moves with physics.velocity",
                    );
                }
            }
            Some(Reference::Pipe) => {
                let a = self.physics.acceleration;
                let along_x = match self.vessel {
                    Some(Obstacle::Cylinder { from, to, .. }) => {
                        from[1] == to[1] && from[2] == to[2]
                    }
                    _ => false,
                };
                let driven = periodic_x && a[0] != 0.0 && a[1] == 0.0 && a[2] == 0.0;
                if dim != 3 || !along_x || !driven || !self.obstacle.is_empty() {
                    return invalid(
                        "reference pipe: needs a cylinder along x as vessel, periodic and driven by an acceleration along x",
                    );
                }
            }
            Some(Reference::NaturalConvection) => {
                let heat = self.heat.as_ref().filter(|h| {
                    let [hot, cold] = [Face::XMin, Face::XMax]
                        .map(|f| h.wall.iter().find(|w| w.face == f).map(|w| w.temperature));
                    let between =
                        |a: f64, b: f64| (h.initial - 0.5 * (a + b)).abs() < 1e-9 * a.abs();
                    h.wall.len() == 2
                        && matches!((hot, cold), (Some(a), Some(b)) if a > b && between(a, b))
                        && h.gravity[0] == 0.0
                        && h.gravity[1] < 0.0
                });
                let numbers =
                    heat.map(|h| h.rayleigh_prandtl(self.physics.length, c.viscosity().si()));
                let known = |(ra, pr): (f64, f64)| {
                    olb_functors::natural_convection(ra).is_some() && (pr - 0.71).abs() < 1e-6
                };
                let square = self.domain.size == [self.physics.length; 2];
                if dim != 2 || !square || !numbers.is_some_and(known) {
                    return invalid(
                        "reference natural_convection: needs a square D2Q9 cavity, hot at x-, cold at x+, initially at the mean temperature, with gravity along -y, Pr = 0.71 and Ra = 1e3, 1e4, 1e5 or 1e6",
                    );
                }
            }
            None => {}
        }
        Ok(())
    }

    /// Bytes that a run to its end writes. The entries of a series have whole chunks.
    fn output_estimate(&self, s: &Setup) -> f64 {
        let grid = s.geometry.grid();
        let heat = usize::from(self.heat.is_some());
        let scalar = if self.precision == Precision::F32 {
            4
        } else {
            8
        };
        // checkpoint and image
        let once = grid.cells() * ((self.q() + 1 + 7 * heat) * scalar + 4 * (6 + heat));
        let entry: usize = grid
            .size()
            .map(|n| n.next_multiple_of(n.min(64)))
            .iter()
            .product();
        let interval = (s.converter)
            .lattice_time(olb_core::units::Time::new(self.run.interval))
            .max(1) as u64;
        let entries = if self.run.series {
            self.steps(&s.converter).div_ceil(interval)
        } else {
            0
        };
        once as f64 + entries as f64 * (entry * 4 * (4 + heat)) as f64
    }

    /// Upper bound of the memory for the lattice, the history of the force and the geometry
    /// files, bytes.
    fn memory_estimate(&self, c: &UnitConverter) -> f64 {
        let cells: f64 = (self.domain.size.iter())
            .map(|l| l / c.dx().si() + 2.0)
            .product();
        let scalar = if self.precision == Precision::F32 {
            4
        } else {
            8
        };
        // two numbers per step, in a list that may be half empty
        let force = if self.force.is_some() {
            32.0 * self.steps(c) as f64
        } else {
            0.0
        };
        // prescribed velocities, forces and a second lattice; a frequency per cell
        let heat = self
            .heat
            .as_ref()
            .map_or(0, |_| (7 + 3 + 3) * scalar + 40 + 16);
        let omega = self.rheology.map_or(0, |_| scalar);
        // populations, then statistics, materials, dynamics and prescribed fields
        let lattice = cells * (self.q() * scalar + 40 + 7 * scalar + heat + omega) as f64;
        // a mesh with its edges and bins takes several times the size of its file
        let files: usize = self.files.0.values().map(|f| f.len()).sum();
        lattice + force + 10.0 * files as f64
    }

    fn validate_obstacles(&self) -> Result<(), CaseError> {
        // each one is compared with every cell; larger bodies belong into a geometry file
        if self.obstacle.len() > 256 {
            return invalid("obstacle: at most 256");
        }
        for (k, o) in (self.obstacle.iter().chain(&self.vessel)).enumerate() {
            let k = if k == self.obstacle.len() {
                "(vessel)".to_string()
            } else {
                k.to_string()
            };
            let finite = |v: &[f64; 3]| v.iter().all(|x| x.is_finite());
            let positive = |r: f64| r.is_finite() && r > 0.0;
            let ok = match o {
                Obstacle::Cuboid { origin, size } => {
                    let edges = &size[..self.dim()];
                    finite(origin) && finite(size) && edges.iter().all(|&e| positive(e))
                }
                Obstacle::Sphere { center, radius, .. } => {
                    if self.dim() == 2 && center[2] != 0.0 {
                        return invalid(format!(
                            "obstacle {k}: the third coordinate of its centre must be 0 in two dimensions"
                        ));
                    }
                    finite(center) && positive(*radius)
                }
                Obstacle::Revolution { from, profile, .. } => {
                    let ordered = profile.windows(2).all(|p| p[0][0] <= p[1][0]);
                    let real = profile.iter().all(|p| p[0].is_finite() && positive(p[1]));
                    let long =
                        (profile.first().zip(profile.last())).is_some_and(|(a, b)| a[0] < b[0]);
                    self.dim() == 3
                        && profile.len() <= 10_000
                        && finite(from)
                        && ordered
                        && real
                        && long
                }
                Obstacle::Stl { unit, offset, .. } => positive(*unit) && finite(offset),
                Obstacle::Mask { offset, .. } => finite(offset),
                Obstacle::Cylinder {
                    from, to, radius, ..
                } => finite(from) && finite(to) && from != to && positive(*radius),
            };
            if !ok {
                return invalid(format!(
                    "obstacle {k}: positions must be finite, sizes and radii positive, a cylinder needs two different ends, and a revolution needs D3Q19 or D3Q27 and a profile in ascending order"
                ));
            }
        }
        Ok(())
    }

    /// Peak velocity of a parabolic inflow at the lower x face.
    pub(crate) fn inflow(&self) -> Option<Velocity> {
        self.opening
            .iter()
            .find(|o| o.face == crate::model::Face::XMin && o.profile == Profile::Parabolic)
            .and_then(|o| o.velocity)
            .map(|v| Velocity::new(v[0]))
    }

    /// Build units, grid and materials for one process.
    pub(crate) fn setup(&self, blocks: usize) -> Result<Setup, CaseError> {
        self.setup_on(blocks, Arc::new(Solo))
    }

    /// Grid and geometry, with a number of blocks for every process.
    pub(crate) fn setup_on(
        &self,
        blocks: usize,
        processes: Arc<dyn Communicator>,
    ) -> Result<Setup, CaseError> {
        // all processes have to build the same grid, whatever their machines are like
        let run = (self.run.max_time, self.run.residual, self.run.series);
        let mine = olb_io::fingerprint(&format!("{} {run:?}", self.fingerprint()));
        // 52 bits fit into the number that `agree` passes on
        let mine = (mine >> 12) as f64;
        if processes.agree(mine) != mine {
            return Err(CaseError::Processes(processes.rank()));
        }
        let blocks = processes.agree(blocks.max(1) as f64) as usize * processes.size();
        let converter = self.converter()?;
        self.validate(&converter)?;
        let dim = self.dim();
        let size: [f64; 3] =
            std::array::from_fn(|d| self.domain.size.get(d).copied().unwrap_or(0.0));
        let is_periodic: [bool; 3] = std::array::from_fn(|d| self.is_periodic(d));
        let dx = converter.dx().si();
        // a periodic axis must not hold its end point twice
        let extent = std::array::from_fn(|d| {
            if is_periodic[d] {
                size[d] - dx
            } else {
                size[d] + dx * self.overhang(d).iter().sum::<f64>()
            }
        });
        let origin: [f64; 3] = std::array::from_fn(|d| -dx * self.overhang(d)[0]);
        // the finer grid of another case: cells from the first to the last of its box
        let (origin, extent, is_periodic) = match self.window {
            Some([from, to]) => {
                let inside = |d: usize| if d < dim { 1.0 } else { 0.0 };
                (
                    std::array::from_fn(|d| from[d] + 0.5 * dx * inside(d)),
                    std::array::from_fn(|d| (to[d] - from[d] - dx) * inside(d)),
                    [false; 3],
                )
            }
            None => (origin, extent, is_periodic),
        };
        let whole = self.window.is_none();
        let grid =
            CuboidDecomposition::covering(dim, point(origin), point(extent), converter.dx())?
                .with_periodicity(is_periodic)
                .split_evenly(blocks)?;
        let mut g = SuperGeometry::new(grid);
        g.rename(0, WALL);
        match whole {
            true => g.rename_interior(WALL, FLUID, 1),
            false => g.rename(WALL, FLUID),
        }
        if let Some(v) = &self.vessel {
            let vessel = self.body(v, dx)?;
            let before = g.count(FLUID);
            g.rename_in(FLUID, self.vessel_material(), &|p: Point| {
                !vessel.contains(p)
            });
            if g.count(FLUID) == 0 || g.count(FLUID) == before {
                return invalid(
                    "vessel: it must cover a part of the domain; check its position and its unit",
                );
            }
            // where the vessel leaves the box, the wall of the box may become an opening;
            // elsewhere the face belongs to no fluid and disappears in the clean-up
        }
        for k in 0..self.obstacle.len() {
            let shape = self.body(&self.obstacle[k], dx)?;
            if let Some(axis) = (0..dim).find(|&a| is_periodic[a] && crosses(&*shape, &g, a)) {
                return invalid(format!(
                    "obstacle {k}: it crosses the periodic {} faces; move it inside, or give it the same section at both ends",
                    ["x", "y", "z"][axis]
                ));
            }
            let covered = g.grid().iter().filter(|&r| {
                let m = g.get(r);
                m != FLUID && m != WALL && shape.contains(g.grid().position(r))
            });
            let hidden = covered.count();
            if hidden > 0 && self.force.as_ref().is_some_and(|f| f.obstacle == k) {
                return invalid(format!(
                    "obstacle {k}: another obstacle covers {hidden} of its cells, so its force would be incomplete"
                ));
            }
            let before = g.count(FLUID);
            g.rename_in(FLUID, self.material_of(k), &|p: Point| shape.contains(p));
            if g.count(FLUID) == before && whole {
                return invalid(format!(
                    "obstacle {k}: it covers no fluid cell; check its position and the resolution"
                ));
            }
        }
        for (k, o) in self.opening.iter().enumerate() {
            let axis = o.face.axis();
            let last = g.grid().size()[axis] as i32 - 1;
            let at = if o.face.upper() { last } else { 0 };
            let half = 0.5 * dx;
            let corner = std::array::from_fn(|d| {
                let cell = if d == axis { at } else { 0 };
                origin[d] + f64::from(cell) * dx - half
            });
            let slab = std::array::from_fn(|d| {
                let cells = if d == axis { 1 } else { g.grid().size()[d] };
                cells as f64 * dx
            });
            let material = FIRST_OPENING + k as u16;
            g.rename_opening(
                WALL,
                material,
                FLUID,
                &Shape::Cuboid {
                    origin: point(corner),
                    extent: point(slab),
                },
            );
            if g.count(material) == 0 {
                return invalid(format!(
                    "opening {k}: the face has no cell with two fluid cells behind it"
                ));
            }
        }
        g.clean();
        if g.count(FLUID) == 0 {
            return invalid("the domain contains no fluid");
        }
        if let Some(cell) = g.errors().first().filter(|_| whole) {
            return invalid(format!(
                "the fluid cell {cell:?} touches the outside of the domain"
            ));
        }
        self.check_boundaries(&g)?;
        let (lattice, _) = g.sparse_lattice(blocks);
        Ok(Setup {
            converter,
            geometry: g,
            lattice,
            bodies: self.curved_bodies(dx)?,
            processes,
        })
    }

    fn check_boundaries(&self, g: &SuperGeometry) -> Result<(), CaseError> {
        if let Err(e) = check_boundary(g, WALL, self.walls()) {
            return invalid(format!(
                "{e}; use walls = \"bounce_back\" for this geometry"
            ));
        }
        for (k, o) in self.opening.iter().enumerate() {
            check_boundary(g, FIRST_OPENING + k as u16, o.boundary())?;
        }
        for (k, o) in self.obstacle.iter().enumerate() {
            let material = self.material_of(k);
            if material != WALL && !o.curved() {
                check_boundary(g, material, self.walls())?;
            }
        }
        Ok(())
    }
}

impl Opening {
    pub(crate) fn boundary(&self) -> Boundary {
        match (self.velocity.is_some(), self.method == Method::Local) {
            (true, true) => Boundary::LocalVelocity,
            (true, false) => Boundary::InterpolatedVelocity,
            (false, true) => Boundary::LocalPressure,
            (false, false) => Boundary::InterpolatedPressure,
        }
    }
}
