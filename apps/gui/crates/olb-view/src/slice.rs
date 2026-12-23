// SPDX-License-Identifier: GPL-3.0-or-later
//! Planes of a field as pictures.

use crate::color::{Map, normalise};
use crate::grid::{Points, Scalar};
use crate::iso::{Mesh, Vertex};

/// Pixels, 8 bits each for blue, green, red and opacity, the top row first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// Pixels per row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// The pixels.
    pub bgra: Vec<u8>,
}

/// Colour of solids: blue, green, red, opacity.
pub const SOLID: [u8; 4] = [96, 90, 85, 255];

/// Values on a plane normal to an axis. The first of the other two axes points to the right,
/// the second up.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    /// Points along both directions.
    pub size: [usize; 2],
    /// The axes of the grid to the right and up.
    pub axes: [usize; 2],
    /// Values, the lowest row first; NaN in solids.
    pub values: Vec<f32>,
}

impl Image {
    /// The picture as a PNG file.
    pub fn png(&self) -> Result<Vec<u8>, String> {
        let mut rgba = self.bgra.clone();
        rgba.as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|p| p.swap(0, 2));
        let mut out = Vec::new();
        let mut file = png::Encoder::new(&mut out, self.width as u32, self.height as u32);
        file.set_color(png::ColorType::Rgba);
        file.set_depth(png::BitDepth::Eight);
        let mut file = file.write_header().map_err(|e| e.to_string())?;
        file.write_image_data(&rgba).map_err(|e| e.to_string())?;
        file.finish().map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Every pixel as a square of n x n pixels: a window toolkit that enlarges the picture
    /// then shows the cells and does not blur them.
    pub fn enlarged(&self, n: usize) -> Self {
        let n = n.max(1);
        let mut bgra = Vec::with_capacity(self.bgra.len() * n * n);
        for row in self.bgra.chunks(4 * self.width.max(1)) {
            let first = bgra.len();
            for pixel in row.chunks(4) {
                (0..n).for_each(|_| bgra.extend_from_slice(pixel));
            }
            let end = bgra.len();
            (1..n).for_each(|_| bgra.extend_from_within(first..end));
        }
        Self {
            width: self.width * n,
            height: self.height * n,
            bgra,
        }
    }
}

impl Slice {
    /// The plane number `index` normal to `axis`; `None` if there is no such plane.
    pub fn new(s: &Scalar, axis: usize, index: usize) -> Option<Self> {
        let size = s.points.size;
        if index >= *size.get(axis)? {
            return None;
        }
        let axes = [[1, 2], [0, 2], [0, 1]][axis];
        let mut values = Vec::with_capacity(size[axes[0]] * size[axes[1]]);
        for j in 0..size[axes[1]] {
            for i in 0..size[axes[0]] {
                let mut r = [index; 3];
                (r[axes[0]], r[axes[1]]) = (i, j);
                values.push(s.values[s.points.index(r)]);
            }
        }
        Some(Self {
            size: axes.map(|a| size[a]),
            axes,
            values,
        })
    }

    /// The point under a place in the picture; both parts from 0 to 1, from the left and
    /// from the top.
    pub fn at(&self, x: f32, y: f32) -> Option<([usize; 2], f32)> {
        if !((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)) || self.values.is_empty() {
            return None;
        }
        let [w, h] = self.size;
        let i = ((x * w as f32) as usize).min(w - 1);
        let j = (((1.0 - y) * h as f32) as usize).min(h - 1);
        Some(([i, j], self.values[j * w + i]))
    }

    /// The plane number `index` normal to `axis` as a surface without light, for pictures in
    /// space. Squares that touch a solid are left out.
    pub fn mesh(&self, points: &Points, axis: usize, index: usize) -> Mesh {
        let [w, h] = self.size;
        let mut mesh = Mesh::default();
        for j in 1..h {
            for i in 1..w {
                let at = [[i - 1, j - 1], [i, j - 1], [i, j], [i - 1, j]];
                let v = at.map(|[i, j]| self.values[j * w + i]);
                if v.iter().any(|v| v.is_nan()) {
                    continue;
                }
                for k in [0, 1, 2, 0, 2, 3] {
                    let mut r = [0.0; 3];
                    r[axis] = index as f32;
                    r[self.axes[0]] = at[k][0] as f32;
                    r[self.axes[1]] = at[k][1] as f32;
                    mesh.vertices.push(Vertex {
                        position: points.to_scene(r),
                        normal: [0.0; 3],
                        value: v[k],
                    });
                }
            }
        }
        mesh
    }

    /// One pixel per point.
    pub fn paint(&self, map: Map, range: [f32; 2]) -> Image {
        // a table is much faster than the colour map for every pixel
        let table: Vec<[u8; 4]> = (0..=255)
            .map(|k| {
                let [r, g, b] = map.at(k as f32 / 255.0).map(|c| (c * 255.0).round() as u8);
                [b, g, r, 255]
            })
            .collect();
        let [width, height] = self.size;
        let mut bgra = Vec::with_capacity(4 * self.values.len());
        for row in self.values.chunks(width.max(1)).rev() {
            for &v in row {
                bgra.extend(if v.is_nan() {
                    SOLID
                } else {
                    table[(normalise(v, range) * 255.0).round() as usize]
                });
            }
        }
        Image {
            width,
            height,
            bgra,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers() -> Scalar {
        let points = Points {
            size: [2, 3, 4],
            spacing: 1.0,
            origin: [0.0; 3],
        };
        Scalar::new(points, (0..24).map(|k| k as f32).collect())
    }

    #[test]
    fn planes_have_the_values_of_the_server() {
        // the same numbers as in the test of olb_case::Frame::slice
        let s = numbers();
        let p = |axis, index| Slice::new(&s, axis, index).unwrap();
        assert_eq!(p(0, 1).size, [3, 4]);
        assert_eq!(p(0, 1).values[..4], [1.0, 3.0, 5.0, 7.0]);
        assert_eq!(p(1, 2).values[..3], [4.0, 5.0, 10.0]);
        assert_eq!(p(2, 3).values, [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]);
        assert!(Slice::new(&s, 2, 4).is_none() && Slice::new(&s, 3, 0).is_none());
    }

    #[test]
    fn up_is_up() {
        let s = Slice::new(&numbers(), 2, 0).unwrap();
        let image = s.paint(Map::Grey, [0.0, 5.0]);
        assert_eq!((image.width, image.height, image.bgra.len()), (2, 3, 24));
        // the last row of the grid is at the top
        assert_eq!(image.bgra[4..8], [255; 4]);
        assert_eq!(image.bgra[16..20], [0, 0, 0, 255]);
        assert_eq!(s.at(0.9, 0.1), Some(([1, 2], 5.0)));
        assert_eq!(s.at(0.0, 1.0), Some(([0, 0], 0.0)));
        assert_eq!(s.at(1.1, 0.0), None);
    }

    #[test]
    fn solids_have_their_own_colour() {
        let mut s = Slice::new(&numbers(), 2, 0).unwrap();
        s.values[0] = f32::NAN;
        let image = s.paint(Map::Viridis, [0.0, 5.0]);
        assert_eq!(image.bgra[16..20], SOLID);
    }

    #[test]
    fn enlarging_repeats_pixels() {
        let a = Image {
            width: 2,
            height: 1,
            bgra: vec![1, 1, 1, 1, 2, 2, 2, 2],
        };
        let b = a.enlarged(2);
        assert_eq!((b.width, b.height), (4, 2));
        let row = [[1; 8], [2; 8]].concat();
        assert_eq!(b.bgra, [row.clone(), row].concat());
    }

    #[test]
    fn a_plane_in_space_has_its_area_and_place() {
        let points = Points {
            size: [5, 3, 3],
            spacing: 1.0,
            origin: [0.0; 3],
        };
        let mut values = vec![1.0; 45];
        values[points.index([0, 0, 2])] = f32::NAN;
        let s = Scalar::new(points, values);
        let m = Slice::new(&s, 2, 2).unwrap().mesh(&points, 2, 2);
        // seven of eight squares with edges of a quarter
        assert_eq!(m.triangles(), 14);
        assert!((m.area() - 7.0 / 16.0).abs() < 1e-6);
        assert!(m.vertices.iter().all(|v| v.position[2] == 0.25));
    }
}
