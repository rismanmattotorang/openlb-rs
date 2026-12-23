// SPDX-License-Identifier: GPL-3.0-or-later
//! Fields on a regular grid. x runs fastest; solids are NaN.

use std::sync::Arc;

/// Places of the values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Points {
    /// Points per axis; the last is 1 in two dimensions.
    pub size: [usize; 3],
    /// Distance between two points, m.
    pub spacing: f64,
    /// Position of the first point, m.
    pub origin: [f64; 3],
}

impl Points {
    /// Number of points.
    pub fn len(&self) -> usize {
        self.size.iter().product()
    }
    /// A grid without points holds nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Is there only one layer?
    pub fn is_flat(&self) -> bool {
        self.size[2] == 1
    }
    /// Number of a point in the values.
    pub fn index(&self, r: [usize; 3]) -> usize {
        r[0] + self.size[0] * (r[1] + self.size[1] * r[2])
    }
    /// Position of a point in m; places between the points are allowed.
    pub fn position(&self, r: [f32; 3]) -> [f64; 3] {
        std::array::from_fn(|d| self.origin[d] + self.spacing * f64::from(r[d]))
    }
    /// Half the edges of the box around all points in the units of the scene: the longest
    /// edge is 1 and the box is centred on zero.
    pub fn half(&self) -> [f32; 3] {
        let scale = self.scale();
        self.size
            .map(|n| 0.5 * (n.saturating_sub(1)) as f32 * scale)
    }
    /// Distance between two points in the units of the scene.
    pub fn scale(&self) -> f32 {
        let longest = self.size.iter().max().map_or(1, |n| n.saturating_sub(1));
        1.0 / longest.max(1) as f32
    }
    /// From places on the grid to the scene.
    pub fn to_scene(&self, r: [f32; 3]) -> [f32; 3] {
        let (h, s) = (self.half(), self.scale());
        std::array::from_fn(|d| r[d] * s - h[d])
    }
    /// From the scene to places on the grid.
    pub fn from_scene(&self, p: [f32; 3]) -> [f32; 3] {
        let (h, s) = (self.half(), self.scale());
        std::array::from_fn(|d| (p[d] + h[d]) / s)
    }
    /// The point next to a place, if the place is on the grid.
    pub fn nearest(&self, r: [f32; 3]) -> Option<usize> {
        let mut i = [0; 3];
        for d in 0..3 {
            let last = self.size[d].checked_sub(1)? as f32;
            // also refuses NaN
            if !(r[d] >= -0.5 && r[d] <= last + 0.5) {
                return None;
            }
            i[d] = r[d].round().clamp(0.0, last) as usize;
        }
        Some(self.index(i))
    }
    /// The eight points around a place on the grid and their weights.
    pub fn around(&self, r: [f32; 3]) -> [(usize, f32); 8] {
        let mut low = [0; 3];
        let mut part = [0.0; 3];
        for d in 0..3 {
            let last = self.size[d].saturating_sub(1);
            let x = r[d].clamp(0.0, last as f32);
            low[d] = (x as usize).min(last.saturating_sub(1));
            part[d] = x - low[d] as f32;
        }
        std::array::from_fn(|k| {
            let mut weight = 1.0;
            let at = std::array::from_fn(|d| {
                let up = k >> d & 1;
                weight *= if up == 1 { part[d] } else { 1.0 - part[d] };
                (low[d] + up).min(self.size[d].saturating_sub(1))
            });
            (self.index(at), weight)
        })
    }
}

/// One number per point.
#[derive(Clone, Debug)]
pub struct Scalar {
    /// Where the values are.
    pub points: Points,
    /// The values; NaN in solids.
    pub values: Arc<[f32]>,
    /// Smallest and largest value; both 0 if there is no fluid.
    pub range: [f32; 2],
    /// Has the quantity a sign, whatever the values here are?
    pub signed: bool,
}

impl Scalar {
    /// Panics if the number of values is not that of the points.
    pub fn new(points: Points, values: Vec<f32>) -> Self {
        assert_eq!(points.len(), values.len(), "one value per point");
        let range = range(&values);
        Self {
            points,
            values: values.into(),
            range,
            signed: false,
        }
    }

    /// Value at a place on the grid: the mean of the fluid points around it, with trilinear
    /// weights. NaN outside and where solid points have more than half of the weight. A GPU
    /// computes the same with two linearly filtered channels.
    pub fn sample(&self, r: [f32; 3]) -> f32 {
        if self.points.nearest(r).is_none() {
            return f32::NAN;
        }
        let (mut sum, mut fluid) = (0.0, 0.0);
        for (k, w) in self.points.around(r) {
            let v = self.values[k];
            if !v.is_nan() {
                sum += w * v;
                fluid += w;
            }
        }
        if fluid >= 0.5 { sum / fluid } else { f32::NAN }
    }

    /// Change per point distance along each axis: central differences, one-sided next to
    /// solids and at the ends.
    pub fn gradient(&self, k: usize) -> [f32; 3] {
        let [nx, ny, _] = self.points.size;
        let at = [k % nx, k / nx % ny, k / (nx * ny)];
        let stride = [1, nx, nx * ny];
        std::array::from_fn(|d| {
            let value = |inside: bool, k: usize| {
                let v = if inside { self.values[k] } else { f32::NAN };
                (!v.is_nan()).then_some(v)
            };
            let low = value(at[d] > 0, k.wrapping_sub(stride[d]));
            let high = value(at[d] + 1 < self.points.size[d], k + stride[d]);
            let v = self.values[k];
            match (low, high) {
                (Some(a), Some(b)) => 0.5 * (b - a),
                (None, Some(b)) => b - v,
                (Some(a), None) => v - a,
                (None, None) => 0.0,
            }
        })
    }
}

/// Smallest and largest finite value; zeros if there is none.
pub fn range(values: &[f32]) -> [f32; 2] {
    let finite = values.iter().filter(|v| v.is_finite());
    let r = finite.fold([f32::INFINITY, f32::NEG_INFINITY], |[lo, hi], &v| {
        [lo.min(v), hi.max(v)]
    });
    if r[0] <= r[1] { r } else { [0.0; 2] }
}

/// Velocity and pressure at one time, as the server sends them.
#[derive(Clone, Debug)]
pub struct Grid {
    /// Where the values are.
    pub points: Points,
    /// Completed steps.
    pub step: u64,
    /// Simulated time, s.
    pub time: f64,
    /// Gauge pressure, Pa; NaN in solids.
    pub pressure: Vec<f32>,
    /// Velocity, m/s; zero in solids.
    pub velocity: Vec<[f32; 3]>,
}

impl Grid {
    /// Is this point solid?
    pub fn solid(&self, k: usize) -> bool {
        self.pressure[k].is_nan()
    }
    /// Trilinear velocity at a place on the grid. The velocity of solids is zero, so that it
    /// falls towards walls. `None` in solids and outside.
    pub fn velocity_at(&self, r: [f32; 3]) -> Option<[f32; 3]> {
        let nearest = self.points.nearest(r)?;
        if self.solid(nearest) {
            return None;
        }
        let mut u = [0.0; 3];
        for (k, w) in self.points.around(r) {
            for d in 0..3 {
                u[d] += w * self.velocity[k][d];
            }
        }
        Some(u)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A grid around zero with values from functions of the position.
    pub fn grid(
        size: [usize; 3],
        spacing: f64,
        u: impl Fn([f64; 3]) -> [f64; 3],
        p: impl Fn([f64; 3]) -> f64,
    ) -> Grid {
        let origin = size.map(|n| -0.5 * spacing * (n - 1) as f64);
        let points = Points {
            size,
            spacing,
            origin,
        };
        let mut at = Vec::new();
        for z in 0..size[2] {
            for y in 0..size[1] {
                at.extend((0..size[0]).map(|x| points.position([x, y, z].map(|v| v as f32))));
            }
        }
        Grid {
            points,
            step: 0,
            time: 0.0,
            pressure: at.iter().map(|&r| p(r) as f32).collect(),
            velocity: at.iter().map(|&r| u(r).map(|v| v as f32)).collect(),
        }
    }

    #[test]
    fn samples_are_exact_for_linear_fields() {
        let g = grid([5, 4, 3], 0.5, |_| [0.0; 3], |[x, y, z]| x + 2.0 * y - z);
        let s = Scalar::new(g.points, g.pressure);
        for r in [[0.0, 0.0, 0.0], [1.5, 2.25, 0.5], [4.0, 3.0, 2.0]] {
            let [x, y, z] = g.points.position(r);
            assert!(
                (f64::from(s.sample(r)) - (x + 2.0 * y - z)).abs() < 1e-6,
                "{r:?}"
            );
        }
        assert!(s.sample([4.6, 0.0, 0.0]).is_nan());
        assert!(s.sample([f32::NAN, 0.0, 0.0]).is_nan());
    }

    #[test]
    fn solids_do_not_enter_the_mean() {
        let points = Points {
            size: [3, 1, 1],
            spacing: 1.0,
            origin: [0.0; 3],
        };
        let s = Scalar::new(points, vec![1.0, 3.0, f32::NAN]);
        assert_eq!(s.sample([0.5, 0.0, 0.0]), 2.0);
        assert_eq!(s.sample([1.4, 0.0, 0.0]), 3.0);
        assert!(s.sample([1.8, 0.0, 0.0]).is_nan());
        assert_eq!(s.range, [1.0, 3.0]);
        assert_eq!(range(&[f32::NAN]), [0.0; 2]);
    }

    #[test]
    fn the_scene_is_centred_and_has_length_one() {
        let points = Points {
            size: [11, 6, 1],
            spacing: 0.1,
            origin: [3.0, 0.0, 0.0],
        };
        assert_eq!(points.half(), [0.5, 0.25, 0.0]);
        assert_eq!(points.to_scene([10.0, 0.0, 0.0]), [0.5, -0.25, 0.0]);
        let back = points.from_scene(points.to_scene([2.0, 3.0, 0.0]));
        assert!((back[0] - 2.0).abs() < 1e-5 && (back[1] - 3.0).abs() < 1e-5);
    }
}
