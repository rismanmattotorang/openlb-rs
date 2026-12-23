// SPDX-License-Identifier: GPL-3.0-or-later
//! What `olb serve` sends (`crates/olb-serve/src/http.rs`, `SPECS.md` §8.1).

use crate::grid::{Grid, Points};
use crate::slice::Image;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// State of a running simulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
pub struct Sample {
    /// Completed steps.
    pub step: u64,
    /// Steps until the end time.
    pub steps: u64,
    /// Mean density in lattice units.
    pub average_rho: f64,
    /// Largest velocity in lattice units.
    pub max_u: f64,
    /// Relative change of the kinetic energy; absent in the first interval.
    pub residual: Option<f64>,
    /// Drag coefficient.
    pub drag: Option<f64>,
    /// Lift coefficient.
    pub lift: Option<f64>,
}

/// Cost of a case and what to think about.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct Check {
    /// Name of the velocity set.
    pub lattice: String,
    /// Edges of the domain, m.
    pub domain_m: [f64; 3],
    /// All cells.
    pub cells: u64,
    /// Cells with fluid.
    pub fluid_cells: u64,
    /// Steps until the end time.
    pub steps: u64,
    /// Cells times steps.
    pub cell_updates: f64,
    /// Memory for the populations.
    pub population_bytes: f64,
    /// Size of the written files, at most.
    #[serde(default)]
    pub output_bytes: f64,
    /// Reynolds number.
    pub reynolds: f64,
    /// Mach number.
    pub mach: f64,
    /// Characteristic velocity in lattice units.
    pub lattice_velocity: f64,
    /// Relaxation time.
    pub relaxation_time: f64,
    /// What to think about before the start.
    pub warnings: Vec<String>,
}

/// Where a run is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Waits for others.
    Queued,
    /// Computes.
    Running,
    /// Reached its end.
    Finished,
    /// Ended early with a checkpoint.
    Stopped,
    /// Ended with an error.
    Failed,
}

impl Status {
    /// Can the run still change?
    pub fn is_open(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
    /// Name for people.
    pub fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Finished => "finished",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
        }
    }
}

/// Forces at the end of a run.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Force {
    /// Drag coefficient.
    pub drag: f64,
    /// Lift coefficient.
    pub lift: f64,
    /// Frequency of the lift, if it oscillates.
    pub strouhal: Option<f64>,
}

/// Difference from a reference solution.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Difference {
    /// Relative error in the L2 norm.
    pub l2: f64,
}

/// Result of a run.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Report {
    /// Completed steps.
    pub steps: u64,
    /// Did the residual end the run?
    pub converged: bool,
    /// Difference from the reference of the case.
    pub error: Option<Difference>,
    /// Forces on the obstacle of the case.
    pub force: Option<Force>,
    /// Length of the bubble behind a step, in step heights.
    pub reattachment: Option<f64>,
    /// Time that the run took, s.
    pub seconds: f64,
    /// Million cell updates per second.
    pub mlups: f64,
    /// Written files.
    pub files: Vec<String>,
}

/// What made the files of a run.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Provenance {
    /// Version of the program.
    #[serde(default)]
    pub version: String,
    /// SHA-256 of each file.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// Has a repeated run the files of its original?
    pub identical: Option<bool>,
}

/// One simulation.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Run {
    /// Its number.
    pub id: u64,
    /// Name of the case.
    pub name: String,
    /// The run whose end was its start.
    pub parent: Option<u64>,
    /// Cells per characteristic length, if it differs from the case.
    pub resolution: Option<u64>,
    /// Where it is in its life.
    pub status: Status,
    /// Why it failed.
    pub error: Option<String>,
    /// Cost of the case.
    pub check: Check,
    /// Latest state.
    pub progress: Option<Sample>,
    /// The result.
    pub report: Option<Report>,
    /// What made the files.
    #[serde(default)]
    pub provenance: Option<Provenance>,
}

impl Run {
    /// Completed share, 0 to 1.
    pub fn share(&self) -> f32 {
        match self.progress {
            Some(p) if p.steps > 0 => (p.step as f64 / p.steps as f64).clamp(0.0, 1.0) as f32,
            _ => 0.0,
        }
    }
}

/// A surface that the server keeps.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Surface {
    /// Its name for cases.
    pub name: String,
    /// Number of triangles.
    pub triangles: u64,
    /// Lowest coordinates in units of the file.
    pub low: [f64; 3],
    /// Highest coordinates.
    pub high: [f64; 3],
}

/// A case to check or to start.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Submission {
    /// Text of the case file.
    pub case: String,
    /// Cells per characteristic length instead of those in the file.
    pub resolution: Option<u64>,
    /// Continue from the end of this run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<u64>,
}

/// Why bytes are not a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotAPicture(&'static str);

impl std::fmt::Display for NotAPicture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the server sent no valid picture: {}", self.0)
    }
}
impl std::error::Error for NotAPicture {}

/// More points than a server sends.
const MOST: usize = 1 << 28;

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], NotAPicture> {
        let (head, rest) = self
            .0
            .split_first_chunk()
            .ok_or(NotAPicture("it is cut off"))?;
        self.0 = rest;
        Ok(*head)
    }
    fn u32(&mut self) -> Result<u32, NotAPicture> {
        self.take().map(u32::from_le_bytes)
    }
    fn f64(&mut self) -> Result<f64, NotAPicture> {
        self.take().map(f64::from_le_bytes)
    }
    fn size(&mut self) -> Result<[usize; 3], NotAPicture> {
        let size = [self.u32()?, self.u32()?, self.u32()?].map(|n| n as usize);
        let points = size.iter().try_fold(1usize, |p, &n| p.checked_mul(n));
        match points {
            Some(1..=MOST) => Ok(size),
            _ => Err(NotAPicture("its size makes no sense")),
        }
    }
    fn head(&mut self, magic: &[u8; 4]) -> Result<(), NotAPicture> {
        if self.take::<4>()? != *magic {
            return Err(NotAPicture("it has another format"));
        }
        if self.u32()? != 1 {
            return Err(NotAPicture("it comes from another version of the server"));
        }
        Ok(())
    }
}

/// Read the answer of `GET /api/runs/{id}/frame`.
pub fn frame(bytes: &[u8]) -> Result<Grid, NotAPicture> {
    let mut r = Reader(bytes);
    r.head(b"OLBF")?;
    let size = r.size()?;
    let step = r.take().map(u64::from_le_bytes)?;
    let time = r.f64()?;
    let spacing = r.f64()?;
    let origin = [r.f64()?, r.f64()?, r.f64()?];
    if !(spacing.is_finite() && spacing > 0.0 && origin.iter().all(|v| v.is_finite())) {
        return Err(NotAPicture("its place makes no sense"));
    }
    let points = Points {
        size,
        spacing,
        origin,
    };
    let n = points.len();
    if Some(r.0.len()) != n.checked_mul(16) {
        return Err(NotAPicture("its length does not fit its size"));
    }
    let (pressure, velocity) = r.0.split_at(4 * n);
    let real = |b: &[u8; 4]| f32::from_le_bytes(*b);
    Ok(Grid {
        points,
        step,
        time,
        pressure: pressure.as_chunks().0.iter().map(real).collect(),
        velocity: (velocity.as_chunks::<4>().0.as_chunks::<3>().0.iter())
            .map(|u| u.each_ref().map(real))
            .collect(),
    })
}

/// What a cell of a case belongs to before the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Not part of the model.
    Outside,
    /// Fluid.
    Fluid,
    /// A wall.
    Wall,
    /// An obstacle.
    Obstacle,
    /// An opening.
    Opening,
}

impl Part {
    /// All parts in the order of their numbers.
    pub const ALL: [Self; 5] = [
        Self::Outside,
        Self::Fluid,
        Self::Wall,
        Self::Obstacle,
        Self::Opening,
    ];
    /// Name for people.
    pub fn name(self) -> &'static str {
        ["outside", "fluid", "wall", "obstacle", "opening"][self as usize]
    }
    /// Its colour: red, green, blue.
    pub fn color(self) -> [u8; 3] {
        // distinct for people with colour-blindness (Okabe and Ito)
        [
            [225, 225, 225],
            [86, 180, 233],
            [85, 90, 96],
            [213, 94, 0],
            [240, 228, 66],
        ][self as usize]
    }
}

/// The geometry of a case.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    /// The cells.
    pub points: Points,
    /// What each belongs to, x fastest.
    pub parts: Vec<Part>,
}

/// Read the answer of `POST /api/preview`.
pub fn geometry(bytes: &[u8]) -> Result<Geometry, NotAPicture> {
    let mut r = Reader(bytes);
    r.head(b"OLBG")?;
    let size = r.size()?;
    let spacing = r.f64()?;
    let origin = [r.f64()?, r.f64()?, r.f64()?];
    if !(spacing.is_finite() && spacing > 0.0 && origin.iter().all(|v| v.is_finite())) {
        return Err(NotAPicture("its place makes no sense"));
    }
    let points = Points {
        size,
        spacing,
        origin,
    };
    if r.0.len() != points.len() {
        return Err(NotAPicture("its length does not fit its size"));
    }
    let part = |b: &u8| Part::ALL.get(*b as usize).copied();
    let parts: Option<Vec<_>> = r.0.iter().map(part).collect();
    let parts = parts.ok_or(NotAPicture("it has unknown parts"))?;
    Ok(Geometry { points, parts })
}

impl Geometry {
    /// A plane normal to an axis, one pixel per cell; `None` if there is no such plane.
    pub fn plane(&self, axis: usize, index: usize) -> Option<Image> {
        let size = self.points.size;
        if index >= *size.get(axis)? {
            return None;
        }
        let [a, b] = [[1, 2], [0, 2], [0, 1]][axis];
        let mut bgra = Vec::with_capacity(4 * size[a] * size[b]);
        for j in (0..size[b]).rev() {
            for i in 0..size[a] {
                let mut r = [index; 3];
                (r[a], r[b]) = (i, j);
                let [red, green, blue] = self.parts[self.points.index(r)].color();
                bgra.extend([blue, green, red, 255]);
            }
        }
        Some(Image {
            width: size[a],
            height: size[b],
            bgra,
        })
    }
}

/// Write a picture as the server does; for tests and files.
pub fn write_frame(g: &Grid) -> Vec<u8> {
    let mut out = b"OLBF".to_vec();
    out.extend(1u32.to_le_bytes());
    g.points
        .size
        .iter()
        .for_each(|&n| out.extend((n as u32).to_le_bytes()));
    out.extend(g.step.to_le_bytes());
    let place = [
        [g.time, g.points.spacing, g.points.origin[0]],
        [g.points.origin[1], g.points.origin[2], 0.0],
    ];
    place
        .iter()
        .flatten()
        .take(5)
        .for_each(|v| out.extend(v.to_le_bytes()));
    g.pressure.iter().for_each(|v| out.extend(v.to_le_bytes()));
    g.velocity
        .iter()
        .flatten()
        .for_each(|v| out.extend(v.to_le_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::tests::grid;

    #[test]
    fn a_picture_survives_the_way() {
        let mut g = grid([4, 3, 2], 0.1, |[x, y, z]| [x, y, z], |[x, _, _]| x);
        g.pressure[5] = f32::NAN;
        (g.step, g.time) = (77, 1.5);
        let bytes = write_frame(&g);
        assert_eq!(bytes.len(), 4 + 4 + 12 + 8 + 40 + 16 * 24);
        let h = frame(&bytes).unwrap();
        assert_eq!((h.points, h.step, h.time), (g.points, 77, 1.5));
        assert_eq!(h.velocity, g.velocity);
        assert!(h.solid(5) && h.pressure[4] == g.pressure[4]);
    }

    #[test]
    fn a_geometry_is_read() {
        let mut b = b"OLBG".to_vec();
        [1u32, 3, 2, 1]
            .iter()
            .for_each(|v| b.extend(v.to_le_bytes()));
        [0.5f64, 0.0, 1.0, 0.0]
            .iter()
            .for_each(|v| b.extend(v.to_le_bytes()));
        b.extend([0, 1, 2, 3, 4, 1]);
        let g = geometry(&b).unwrap();
        assert_eq!(g.points.size, [3, 2, 1]);
        assert_eq!(g.parts[3..], [Part::Obstacle, Part::Opening, Part::Fluid]);
        let i = g.plane(2, 0).unwrap();
        // the upper row comes first
        let [r, gr, bl] = Part::Obstacle.color();
        assert_eq!((i.width, &i.bgra[..4]), (3, &[bl, gr, r, 255][..]));
        assert!(g.plane(2, 1).is_none() && g.plane(3, 0).is_none());
        for k in 0..b.len() {
            assert!(geometry(&b[..k]).is_err(), "{k}");
        }
        *b.last_mut().unwrap() = 5;
        assert!(geometry(&b).is_err());
    }

    #[test]
    fn wrong_bytes_are_refused() {
        let good = write_frame(&grid([2, 2, 1], 1.0, |_| [0.0; 3], |_| 0.0));
        for k in 0..good.len() {
            assert!(frame(&good[..k]).is_err(), "{k}");
        }
        let change = |at: usize, v: u32| {
            let mut b = good.clone();
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            frame(&b)
        };
        assert!(change(0, 0).is_err() && change(4, 2).is_err());
        assert!(change(8, 0).is_err() && change(8, u32::MAX).is_err());
        assert!(frame(&[&good[..], &[0]].concat()).is_err());
    }

    #[test]
    fn summaries_of_the_server_are_read() {
        let text = r#"{"id":3,"name":"cavity2d","parent":null,"resolution":null,"status":"running",
            "error":null,"check":{"lattice":"D2Q9","domain_m":[1.0,1.0,0.0],"cells":100,
            "stored_cells":100,"fluid_cells":81,"steps":50,"cell_updates":5000.0,
            "population_bytes":7200.0,"output_bytes":10.0,"reynolds":100.0,"mach":0.1,
            "lattice_velocity":0.05,"relaxation_time":0.6,"warnings":["a"]},
            "progress":{"step":25,"steps":50,"average_rho":1.0,"max_u":0.05,"residual":null,
            "drag":null,"lift":null},"report":null,"repeats":null,"provenance":null}"#;
        let run: Run = serde_json::from_str(text).unwrap();
        assert!(run.status.is_open() && run.share() == 0.5);
        assert_eq!(run.check.warnings, ["a"]);
    }
}
