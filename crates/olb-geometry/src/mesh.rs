// SPDX-License-Identifier: GPL-3.0-or-later
//! Bodies with a triangulated surface, as in STL files.
//!
//! Upstream has an `STLreader` with a choice of ray methods and an octree. This is an own
//! design: a point is inside if a ray along x crosses the surface an odd number of times,
//! and the crossings of a closed surface are counted exactly, see `side`.

use crate::{Indicator, Point, Surface};
use olb_core::units::Length;
use std::collections::HashMap;

/// Why a surface cannot be used.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MeshError {
    /// The bytes are no STL file.
    #[error("not an STL file: {0}")]
    Format(String),
    /// Inside and outside are defined for closed surfaces only.
    #[error(
        "the surface is not closed: {open} edges do not belong to exactly two triangles of the same orientation"
    )]
    Open {
        /// Number of edges without a partner.
        open: usize,
    },
}

type Vertex = [f64; 3];

/// A closed, triangulated surface.
#[derive(Clone, Debug)]
pub struct Mesh {
    triangles: Vec<[Vertex; 3]>,
    low: Vertex,
    high: Vertex,
    /// Triangles by the squares of a grid in the y-z plane that they may cover.
    bins: Vec<Vec<u32>>,
    side: usize,
}

/// On which side of the line through `a` and `b` in the y-z plane lies `p`? The answer for
/// (b, a) is always the opposite of the answer for (a, b), also when `p` is on the line.
/// Therefore a ray through an edge crosses exactly one of the two triangles.
fn side(a: Vertex, b: Vertex, p: [f64; 2]) -> bool {
    let swapped = (b[1], b[2]) < (a[1], a[2]);
    let (a, b) = if swapped { (b, a) } else { (a, b) };
    let e = (b[1] - a[1]) * (p[1] - a[2]) - (b[2] - a[2]) * (p[0] - a[1]);
    (e >= 0.0) != swapped
}

/// Where a line along x through (y, z) = `p` crosses a triangle.
fn crossing(t: &[Vertex; 3], p: [f64; 2]) -> Option<f64> {
    let [a, b, c] = *t;
    let first = side(a, b, p);
    if side(b, c, p) != first || side(c, a, p) != first {
        return None;
    }
    let area = |u: Vertex, v: Vertex| (u[1] - p[0]) * (v[2] - p[1]) - (u[2] - p[1]) * (v[1] - p[0]);
    let (wa, wb, wc) = (area(b, c), area(c, a), area(a, b));
    let sum = wa + wb + wc;
    // the projection of a sliver may vanish: any of its points will do
    Some(if sum == 0.0 {
        a[0]
    } else {
        (wa * a[0] + wb * b[0] + wc * c[0]) / sum
    })
}

/// Distance in units of `v` from `o` to a triangle, if a ray hits it.
///
/// T. Möller and B. Trumbore, Journal of Graphics Tools 2 (1997).
fn hit(t: &[Vertex; 3], o: Vertex, v: Vertex) -> Option<f64> {
    let sub = |a: Vertex, b: Vertex| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: Vertex, b: Vertex| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: Vertex, b: Vertex| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
    let p = cross(v, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return None;
    }
    let s = sub(o, t[0]);
    let (a, q) = (dot(s, p) / det, cross(s, e1));
    let b = dot(v, q) / det;
    // a ray through an edge may hit both triangles, but must not slip between them
    const E: f64 = 1e-12;
    let inside = a >= -E && b >= -E && a + b <= 1.0 + E;
    let d = dot(e2, q) / det;
    (inside && d >= 0.0).then_some(d)
}

impl Mesh {
    /// Read a binary or a text STL file. `unit` is the length of one unit of the file: STL
    /// does not say whether it means metres or millimetres.
    pub fn from_stl(bytes: &[u8], unit: Length) -> Result<Self, MeshError> {
        // a binary file may start with "solid" too, but only its length fits the count
        let count = (bytes.get(80..84)).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let binary = count.is_some_and(|n| bytes.len() as u64 == 84 + 50 * u64::from(n));
        let mut triangles = if binary {
            let real = |b: &[u8]| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            // normal, three vertices, attribute
            let vertex = |t: &[u8], k: usize| -> Vertex {
                std::array::from_fn(|d| real(&t[12 + 12 * k + 4 * d..]))
            };
            (bytes[84..].as_chunks::<50>().0.iter())
                .map(|t| [0, 1, 2].map(|k| vertex(t, k)))
                .collect()
        } else {
            Self::parse_text(bytes)?
        };
        let scale = unit.si();
        (triangles.iter_mut().flatten().flatten()).for_each(|v| *v *= scale);
        Self::new(triangles)
    }

    /// A body of revolution around an axis along x through `axis`. The profile gives distances
    /// along the axis and radii in metres, in ascending order; the ends are closed. The body
    /// is a prism with 256 sides that has the area of the circles.
    pub fn revolution(axis: Point, profile: &[[f64; 2]]) -> Result<Self, MeshError> {
        const SIDES: usize = 256;
        let turn = std::f64::consts::TAU / SIDES as f64;
        let wider = (turn / turn.sin()).sqrt();
        let [x0, y0, z0] = axis.si();
        let at = |[x, r]: [f64; 2], k: usize| -> Vertex {
            let (sin, cos) = (turn * (k % SIDES) as f64).sin_cos();
            [x0 + x, y0 + r * wider * cos, z0 + r * wider * sin]
        };
        let mut triangles = Vec::new();
        for k in 0..SIDES {
            for p in profile.windows(2).filter(|p| p[0] != p[1]) {
                let [a, b, c, d] = [at(p[0], k), at(p[0], k + 1), at(p[1], k), at(p[1], k + 1)];
                triangles.extend([[a, b, c], [b, d, c]]);
            }
            if let [first, .., last] = profile {
                let [low, high] = [first, last].map(|p| [x0 + p[0], y0, z0]);
                triangles.push([low, at(*first, k + 1), at(*first, k)]);
                triangles.push([high, at(*last, k), at(*last, k + 1)]);
            }
        }
        Self::new(triangles)
    }

    fn parse_text(bytes: &[u8]) -> Result<Vec<[Vertex; 3]>, MeshError> {
        let bad = |what: &str| MeshError::Format(what.to_string());
        let text = std::str::from_utf8(bytes)
            .map_err(|_| bad("the length does not fit the number of triangles"))?;
        if !text.trim_start().starts_with("solid") {
            return Err(bad("it does not start with \"solid\""));
        }
        let mut vertices: Vec<Vertex> = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let Some(rest) = line.trim_start().strip_prefix("vertex") else {
                continue;
            };
            let v: Result<Vec<f64>, _> = rest.split_whitespace().map(str::parse).collect();
            let v = v.ok().and_then(|v| v.try_into().ok());
            let missing = || bad(&format!("line {}: three numbers expected", n + 1));
            vertices.push(v.ok_or_else(missing)?);
        }
        let (whole, rest) = vertices.as_chunks::<3>();
        if !rest.is_empty() {
            return Err(bad("the last triangle is incomplete"));
        }
        Ok(whole.to_vec())
    }

    /// From triangles in metres. The surface must be closed. Triangles without area vanish.
    pub fn new(mut triangles: Vec<[Vertex; 3]>) -> Result<Self, MeshError> {
        if triangles.iter().flatten().flatten().any(|v| !v.is_finite()) {
            return Err(MeshError::Format("a coordinate is not finite".into()));
        }
        // -0 and 0 are the same place
        (triangles.iter_mut().flatten().flatten()).for_each(|v| *v += 0.0);
        triangles.retain(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
        if triangles.is_empty() || triangles.len() > u32::MAX as usize {
            return Err(MeshError::Format("no triangles, or too many".into()));
        }
        // every edge must be used once in each direction
        let mut edges: HashMap<[[u64; 3]; 2], i64> = HashMap::new();
        for t in &triangles {
            for k in 0..3 {
                let [a, b] = [t[k], t[(k + 1) % 3]].map(|v| v.map(f64::to_bits));
                let (key, one) = if a < b { ([a, b], 1) } else { ([b, a], -1) };
                *edges.entry(key).or_default() += one;
            }
        }
        let open = edges.values().filter(|&&n| n != 0).count();
        if open > 0 {
            return Err(MeshError::Open { open });
        }
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for v in triangles.iter().flatten() {
            for d in 0..3 {
                low[d] = low[d].min(v[d]);
                high[d] = high[d].max(v[d]);
            }
        }
        let side = ((triangles.len() as f64).sqrt() as usize).clamp(1, 1024);
        let mut mesh = Self {
            triangles,
            low,
            high,
            bins: Vec::new(),
            side,
        };
        // many large triangles would each fill many bins
        while mesh.side > 1 && mesh.entries() > 16 * mesh.triangles.len() {
            mesh.side /= 2;
        }
        let mut bins = vec![Vec::new(); mesh.side * mesh.side];
        for (k, t) in mesh.triangles.iter().enumerate() {
            for z in mesh.covers(t, 2) {
                for y in mesh.covers(t, 1) {
                    bins[z * mesh.side + y].push(k as u32);
                }
            }
        }
        mesh.bins = bins;
        Ok(mesh)
    }

    /// Columns or rows of the bins that the box around a triangle touches.
    fn covers(&self, t: &[Vertex; 3], d: usize) -> std::ops::RangeInclusive<usize> {
        let v = t.map(|v| v[d]);
        let lo = v.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let hi = v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        self.bin(d, lo)..=self.bin(d, hi)
    }

    /// Number of entries of all bins.
    fn entries(&self) -> usize {
        let of = |t| {
            [1, 2]
                .map(|d| self.covers(t, d).count())
                .iter()
                .product::<usize>()
        };
        self.triangles.iter().map(of).sum()
    }

    /// Column or row of the bin that holds a coordinate. It grows with the coordinate, so a
    /// point between two others is never in a bin outside theirs.
    fn bin(&self, d: usize, v: f64) -> usize {
        let width = (self.high[d] - self.low[d]).max(f64::MIN_POSITIVE);
        (((v - self.low[d]) / width * self.side as f64) as usize).min(self.side - 1)
    }

    /// Number of triangles.
    pub fn len(&self) -> usize {
        self.triangles.len()
    }
    /// A mesh is never empty.
    pub fn is_empty(&self) -> bool {
        false
    }
    /// The box around the body: its smallest and its largest coordinates.
    pub fn bounds(&self) -> [Point; 2] {
        [self.low, self.high].map(|p| Point(p.map(Length::new)))
    }
    /// Enclosed volume, m³; negative if the triangles look inwards.
    pub fn volume(&self) -> f64 {
        let o = self.low;
        let of = |t: &[Vertex; 3]| {
            let [a, b, c] = t.map(|v| [v[0] - o[0], v[1] - o[1], v[2] - o[2]]);
            a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
        };
        self.triangles.iter().map(of).sum::<f64>() / 6.0
    }
}

impl Indicator for Mesh {
    fn contains(&self, p: Point) -> bool {
        let p = p.si();
        if (0..3).any(|d| !(self.low[d]..=self.high[d]).contains(&p[d])) {
            return false;
        }
        let bin = &self.bins[self.bin(2, p[2]) * self.side + self.bin(1, p[1])];
        let at = bin.iter().map(|&k| &self.triangles[k as usize]);
        let ahead = at
            .filter_map(|t| crossing(t, [p[1], p[2]]))
            .filter(|&x| x > p[0]);
        ahead.count() % 2 == 1
    }
}

impl Surface for Mesh {
    /// Upstream: STLreader::distance in src/io/stlReader.hh @ 11b5b76e has the same meaning.
    fn distance(&self, from: Point, direction: Point) -> Option<Length> {
        let (o, v) = (from.si(), direction.si());
        let range = |d: usize| {
            let (a, b) = (o[d], o[d] + v[d]);
            self.bin(d, a.min(b))..=self.bin(d, a.max(b))
        };
        let mut nearest = f64::INFINITY;
        for z in range(2) {
            for y in range(1) {
                for &k in &self.bins[z * self.side + y] {
                    if let Some(d) = hit(&self.triangles[k as usize], o, v) {
                        nearest = nearest.min(d);
                    }
                }
            }
        }
        let norm = v.iter().map(|v| v * v).sum::<f64>().sqrt();
        (nearest <= 1.0).then(|| Length::new(nearest * norm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The unit cube, 12 triangles that look outwards.
    fn cube() -> Vec<[Vertex; 3]> {
        let quads = [
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
            [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
            [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
            [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
        ];
        let quads = quads.map(|q| q.map(|v: [i32; 3]| v.map(f64::from)));
        (quads
            .iter()
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]))
        .collect()
    }

    fn sphere(n: usize) -> Vec<[Vertex; 3]> {
        // the cube with every face divided n times, projected onto the unit sphere
        let mut out = Vec::new();
        for t in cube() {
            let at = |i: usize, j: usize| -> Vertex {
                let (a, b) = (i as f64 / n as f64, j as f64 / n as f64);
                let p: Vertex = std::array::from_fn(|d| {
                    2.0 * (t[0][d] + a * (t[1][d] - t[0][d]) + b * (t[2][d] - t[0][d])) - 1.0
                });
                // rounded, so that neighbours agree on their common vertices
                let p = p.map(|v| (v * 1e9).round() / 1e9);
                let r = p.iter().map(|v| v * v).sum::<f64>().sqrt();
                p.map(|v| v / r)
            };
            for i in 0..n {
                for j in 0..n - i {
                    out.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
                    if i + j + 1 < n {
                        out.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
                    }
                }
            }
        }
        out
    }

    fn binary(t: &[[Vertex; 3]]) -> Vec<u8> {
        let mut b = b"solid in name only".to_vec();
        b.resize(80, 0);
        b.extend((t.len() as u32).to_le_bytes());
        for t in t {
            b.extend([0; 12]);
            t.iter()
                .flatten()
                .for_each(|&v| b.extend((v as f32).to_le_bytes()));
            b.extend([0; 2]);
        }
        b
    }

    /// Rays through edges and corners of the triangulation are the difficult ones, and the
    /// centres of a regular grid produce them all the time.
    #[test]
    fn rays_through_edges_count_once() {
        let m = Mesh::new(cube()).unwrap();
        assert_eq!(m.volume(), 1.0);
        let mut inside = 0;
        for i in -2..=10 {
            for j in -2..=10 {
                for k in -2..=10 {
                    let p = [i, j, k].map(|v| f64::from(v) / 8.0);
                    let strictly = p.iter().all(|&v| v > 0.0 && v < 1.0);
                    let outside = p.iter().any(|&v| !(0.0..=1.0).contains(&v));
                    let c = m.contains(Point::new(p[0], p[1], p[2]));
                    assert!(!(strictly && !c) && !(outside && c), "{p:?}");
                    inside += usize::from(c);
                }
            }
        }
        // every point of the surface belongs to one side: a half-open cube
        assert_eq!(inside, 8 * 8 * 8);
    }

    #[test]
    fn a_ball_has_the_right_cells_and_distances() {
        let m = Mesh::new(sphere(24)).unwrap();
        let exact = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((m.volume() / exact - 1.0).abs() < 5e-3, "{}", m.volume());
        for i in 0..4000u32 {
            // a cheap low-discrepancy sequence
            let p =
                [0.754_877, 0.569_840, 0.430_159].map(|a| (f64::from(i) * a).fract() * 2.4 - 1.2);
            let r = p.iter().map(|v| v * v).sum::<f64>().sqrt();
            let p = Point(p.map(Length::new));
            if (r - 1.0).abs() > 5e-3 {
                assert_eq!(m.contains(p), r < 1.0, "{p:?}");
            }
        }
        let d = m.distance(Point::new(1.2, 0.0, 0.0), Point::new(-0.5, 0.0, 0.0));
        assert!((d.unwrap().si() - 0.2).abs() < 5e-3);
        assert!(
            m.distance(Point::new(1.2, 0.0, 0.0), Point::new(0.5, 0.0, 0.0))
                .is_none()
        );
        assert!(
            m.distance(Point::new(1.2, 0.0, 0.0), Point::new(-0.1, 0.0, 0.0))
                .is_none()
        );
    }

    /// A cone with a step: closed, and as large as the formula says.
    #[test]
    fn a_revolution_has_the_volume_of_its_circles() {
        let profile = [[0.0, 2.0], [3.0, 1.0], [3.0, 3.0], [4.0, 3.0]];
        let m = Mesh::revolution(Point::new(-1.0, 5.0, 7.0), &profile).unwrap();
        let exact = std::f64::consts::PI * (3.0 / 3.0 * (4.0 + 2.0 + 1.0) + 9.0);
        assert!((m.volume() / exact - 1.0).abs() < 1e-9, "{}", m.volume());
        assert!(m.contains(Point::new(2.5, 7.5, 7.0)) && !m.contains(Point::new(1.5, 7.5, 7.0)));
        assert!(Mesh::revolution(Point::default(), &[]).is_err());
    }

    /// Two triangles back to back, many times: closed, and every one covers everything.
    #[test]
    fn large_triangles_do_not_fill_the_memory() {
        let t = [[0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let back = [t[0], t[2], t[1]];
        let m = Mesh::new([t, back].repeat(1000)).unwrap();
        assert!(m.bins.iter().map(Vec::len).sum::<usize>() <= 16 * m.len());
        // small triangles keep their fine grid
        assert_eq!(Mesh::new(sphere(24)).unwrap().side, 83);
    }

    #[test]
    fn both_kinds_of_stl_agree() {
        let mm = Length::new(1e-3);
        let b = Mesh::from_stl(&binary(&cube()), mm).unwrap();
        let mut text = String::from("solid cube\n");
        for t in cube() {
            text += "facet normal 0 0 0\n outer loop\n";
            for v in t {
                text += &format!("  vertex {:e} {} {}\n", v[0], v[1], v[2]);
            }
            text += " endloop\nendfacet\n";
        }
        let a = Mesh::from_stl((text.clone() + "endsolid").as_bytes(), mm).unwrap();
        assert_eq!(a.triangles, b.triangles);
        assert!((a.volume() - 1e-9).abs() < 1e-20 && a.len() == 12);
        assert_eq!(a.bounds()[1].si(), [1e-3; 3]);

        let format = |b: &[u8]| matches!(Mesh::from_stl(b, mm), Err(MeshError::Format(_)));
        let bytes = binary(&cube());
        assert!(format(&bytes[..bytes.len() - 1]) && format(b"") && format(b"solid x\n"));
        assert!(format(text.replace("vertex 1e0", "vertex").as_bytes()));
        assert!(format(text.replace("1e0", "nan").as_bytes()));
        let hole = Mesh::new(cube()[1..].to_vec()).unwrap_err();
        assert_eq!(hole, MeshError::Open { open: 3 });
        let mut turned = cube();
        turned[0].swap(0, 1);
        assert!(matches!(Mesh::new(turned), Err(MeshError::Open { .. })));
    }
}
