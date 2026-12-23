// SPDX-License-Identifier: GPL-3.0-or-later
//! Isosurfaces from six tetrahedra per cell (A. Doi and A. Koide, IEICE Transactions E74,
//! 1991). Tetrahedra have no ambiguous cases, so the surface has no holes.

use crate::camera::{cross, dot, unit};
use crate::grid::Scalar;

/// A corner of a triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    /// Position in the scene.
    pub position: [f32; 3],
    /// Unit normal, towards smaller values.
    pub normal: [f32; 3],
    /// Value that gives the colour.
    pub value: f32,
}

/// Triangles, three corners each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// The corners.
    pub vertices: Vec<Vertex>,
}

impl Mesh {
    /// Number of triangles.
    pub fn triangles(&self) -> usize {
        self.vertices.len() / 3
    }
    /// Area in the units of the scene.
    pub fn area(&self) -> f64 {
        let area = |t: &[Vertex; 3]| {
            let side = |k: usize| -> [f32; 3] {
                std::array::from_fn(|d| t[k].position[d] - t[0].position[d])
            };
            let n = cross(side(1), side(2));
            0.5 * f64::from(dot(n, n)).sqrt()
        };
        self.vertices.as_chunks().0.iter().map(area).sum()
    }
}

/// The paths along three axes from corner 0 to corner 7 of a cell. Neighbouring cells cut
/// their common face along the same diagonal.
const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

/// The surface where `s` has the value `level`, coloured by `color` on the same grid. Cells
/// that touch a solid have no part of the surface.
pub fn isosurface(s: &Scalar, level: f32, color: &Scalar) -> Mesh {
    let mut mesh = Mesh::default();
    let points = s.points;
    if s.values.len() != color.values.len() || !level.is_finite() {
        return mesh;
    }
    let [nx, ny, nz] = points.size;
    let corner: [usize; 8] = std::array::from_fn(|k| points.index([k & 1, k >> 1 & 1, k >> 2]));
    let cells = |n: usize| 0..n.saturating_sub(1);
    for z in cells(nz) {
        for y in cells(ny) {
            for x in cells(nx) {
                let first = points.index([x, y, z]);
                let at = corner.map(|c| first + c);
                let v = at.map(|k| s.values[k]);
                if v.iter().any(|v| v.is_nan()) {
                    continue;
                }
                let above = v.map(|v| v >= level);
                if above == [above[0]; 8] {
                    continue;
                }
                let place = |c: usize| [x + (c & 1), y + (c >> 1 & 1), z + (c >> 2)];
                let cut = |a: usize, b: usize| {
                    // from the same end in every cell, so that neighbours get the same bits
                    let (a, b) = if at[a] < at[b] { (a, b) } else { (b, a) };
                    let t = ((level - v[a]) / (v[b] - v[a])).clamp(0.0, 1.0);
                    let mix = |p: f32, q: f32| p + t * (q - p);
                    let (p, q) = (place(a), place(b));
                    let r = std::array::from_fn(|d| mix(p[d] as f32, q[d] as f32));
                    let (g, h) = (s.gradient(at[a]), s.gradient(at[b]));
                    let mut value = mix(color.values[at[a]], color.values[at[b]]);
                    if value.is_nan() {
                        value = color.range[0];
                    }
                    Vertex {
                        position: points.to_scene(r),
                        normal: unit(std::array::from_fn(|d| -mix(g[d], h[d]))),
                        value,
                    }
                };
                for t in TETRAHEDRA {
                    triangles(t, &above, &cut, &mut mesh.vertices);
                }
            }
        }
    }
    mesh
}

fn triangles(
    t: [usize; 4],
    above: &[bool; 8],
    cut: &impl Fn(usize, usize) -> Vertex,
    out: &mut Vec<Vertex>,
) {
    let mut side = [[0; 4]; 2];
    let mut n = [0; 2];
    for c in t {
        let s = usize::from(above[c]);
        side[s][n[s]] = c;
        n[s] += 1;
    }
    let mut push = |mut t: [Vertex; 3]| {
        let [a, b, c] = t.map(|v| v.position);
        if a == b || b == c || c == a {
            return;
        }
        let edge = |p: [f32; 3]| std::array::from_fn(|d| p[d] - a[d]);
        let mean: [f32; 3] = std::array::from_fn(|d| t.iter().map(|v| v.normal[d]).sum());
        if dot(cross(edge(b), edge(c)), mean) < 0.0 {
            t.swap(1, 2);
        }
        out.extend(t);
    };
    let [low, high] = side;
    match n {
        [1, 3] => push([0, 1, 2].map(|k| cut(low[0], high[k]))),
        [3, 1] => push([0, 1, 2].map(|k| cut(high[0], low[k]))),
        [2, 2] => {
            let [a, b] = [0, 1].map(|k| cut(low[0], high[k]));
            let [c, d] = [0, 1].map(|k| cut(low[1], high[k]));
            push([a, b, c]);
            push([b, d, c]);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::tests::grid;
    use std::collections::HashMap;

    fn ball(n: usize) -> Scalar {
        let h = 1.0 / (n - 1) as f64;
        let r = |[x, y, z]: [f64; 3]| (x * x + y * y + z * z).sqrt();
        let g = grid([n; 3], h, |_| [0.0; 3], r);
        Scalar::new(g.points, g.pressure)
    }

    #[test]
    fn a_ball_is_round_closed_and_has_its_area() {
        let s = ball(41);
        let m = isosurface(&s, 0.3003, &s);
        for v in &m.vertices {
            let r = dot(v.position, v.position).sqrt();
            assert!((r - 0.3003).abs() < 1e-3, "{r}");
            // values grow outwards, normals point inwards
            assert!(dot(v.normal, unit(v.position)) < -0.999);
            assert!((v.value - 0.3003).abs() < 1e-3);
        }
        let area = 4.0 * std::f64::consts::PI * 0.3003f64.powi(2);
        assert!((m.area() / area - 1.0).abs() < 0.01, "{} {area}", m.area());
        let mut edges: HashMap<[[u32; 3]; 2], i32> = HashMap::new();
        for t in m.vertices.as_chunks::<3>().0 {
            let p = t.map(|v| v.position.map(|x| (x + 0.0).to_bits()));
            for k in 0..3 {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                let (key, one) = if a < b { ([a, b], 1) } else { ([b, a], -1) };
                *edges.entry(key).or_default() += one;
            }
        }
        assert!(m.triangles() > 1000 && edges.values().all(|&n| n == 0));
    }

    #[test]
    fn nothing_beside_solids_and_outside_the_range() {
        let s = ball(11);
        assert_eq!(isosurface(&s, 5.0, &s).triangles(), 0);
        assert_eq!(isosurface(&s, f32::NAN, &s).triangles(), 0);
        let mut v = s.values.to_vec();
        v.iter_mut()
            .filter(|v| **v < 0.35)
            .for_each(|v| *v = f32::NAN);
        let hollow = Scalar::new(s.points, v);
        assert_eq!(isosurface(&hollow, 0.3, &hollow).triangles(), 0);
        let flat = grid([5, 5, 1], 1.0, |_| [0.0; 3], |[x, _, _]| x);
        let flat = Scalar::new(flat.points, flat.pressure);
        assert_eq!(isosurface(&flat, 0.0, &flat).triangles(), 0);
    }
}
