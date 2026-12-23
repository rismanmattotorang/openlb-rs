// SPDX-License-Identifier: GPL-3.0-or-later
//! A camera that turns around a point of the scene; z is up.

use serde::{Deserialize, Serialize};

/// Vector in the scene.
pub type V3 = [f32; 3];

pub(crate) fn add(a: V3, b: V3, s: f32) -> V3 {
    std::array::from_fn(|d| a[d] + s * b[d])
}
pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0.0 { a.map(|v| v / l) } else { a }
}

/// Where the scene is seen from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    /// The point in the middle of the picture.
    pub target: V3,
    /// Distance from it.
    pub distance: f32,
    /// Angle around z, radians; at zero the camera looks from the positive x axis.
    pub yaw: f32,
    /// Angle above the x-y plane, radians.
    pub pitch: f32,
}

/// Vertical angle of view, radians.
const VIEW: f32 = 0.7;
/// The camera never looks straight along z, where "up" would have no meaning.
const STEEPEST: f32 = 1.55;
const NEAR: f32 = 0.01;
const FAR: f32 = 100.0;

impl Default for Camera {
    /// Shows a scene of length 1 from the front, the right and above.
    fn default() -> Self {
        Self {
            target: [0.0; 3],
            // a cube of this length just fits
            distance: 2.6,
            yaw: -1.1,
            pitch: 0.45,
        }
    }
}

/// The directions of a camera.
#[derive(Clone, Copy, Debug)]
pub struct Basis {
    /// Position of the camera.
    pub eye: V3,
    /// Direction of view.
    pub forward: V3,
    /// To the right in the picture, times half the height of the picture at distance 1.
    pub right: V3,
    /// Up in the picture, scaled like `right`.
    pub up: V3,
}

impl Camera {
    /// Turn by angles in radians.
    pub fn turn(&mut self, yaw: f32, pitch: f32) {
        self.yaw = (self.yaw + yaw).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + pitch).clamp(-STEEPEST, STEEPEST);
    }
    /// Move the target in the plane of the picture, in heights of the picture.
    pub fn shift(&mut self, right: f32, up: f32) {
        let b = self.basis();
        let to = add(
            add(self.target, b.right, 2.0 * right * self.distance),
            b.up,
            2.0 * up * self.distance,
        );
        self.target = to.map(|v| v.clamp(-2.0, 2.0));
    }
    /// Go nearer (below 1) or further away (above 1).
    pub fn zoom(&mut self, factor: f32) {
        if factor.is_finite() {
            self.distance = (self.distance * factor).clamp(0.05, 20.0);
        }
    }

    /// Position and directions.
    pub fn basis(&self) -> Basis {
        let (sin, cos) = self.pitch.clamp(-STEEPEST, STEEPEST).sin_cos();
        let back = [cos * self.yaw.cos(), cos * self.yaw.sin(), sin];
        let forward = back.map(|v| -v);
        let right = unit(cross(forward, [0.0, 0.0, 1.0]));
        let up = cross(right, forward);
        let half = (0.5 * VIEW).tan();
        Basis {
            eye: add(self.target, back, self.distance),
            forward,
            right: right.map(|v| v * half),
            up: up.map(|v| v * half),
        }
    }

    /// Direction of the ray through a place in the picture, both parts from -1 to 1, to the
    /// right and up. `aspect` is width over height.
    pub fn ray(&self, x: f32, y: f32, aspect: f32) -> V3 {
        let b = self.basis();
        unit(add(add(b.forward, b.right, x * aspect), b.up, y))
    }

    /// From the scene to clip space with depths from 0 to 1, column by column.
    pub fn matrix(&self, aspect: f32) -> [[f32; 4]; 4] {
        let b = self.basis();
        let square = dot(b.up, b.up);
        let (r, u) = (
            b.right.map(|v| v / (square * aspect)),
            b.up.map(|v| v / square),
        );
        let (a, c) = (FAR / (FAR - NEAR), -NEAR * FAR / (FAR - NEAR));
        let rows = [
            [r[0], r[1], r[2], -dot(r, b.eye)],
            [u[0], u[1], u[2], -dot(u, b.eye)],
            [
                a * b.forward[0],
                a * b.forward[1],
                a * b.forward[2],
                -a * dot(b.forward, b.eye) + c,
            ],
            [
                b.forward[0],
                b.forward[1],
                b.forward[2],
                -dot(b.forward, b.eye),
            ],
        ];
        std::array::from_fn(|k| std::array::from_fn(|j| rows[j][k]))
    }

    /// Place of a point in the picture, as for [`ray`](Self::ray); `None` behind the camera.
    pub fn project(&self, p: V3, aspect: f32) -> Option<[f32; 2]> {
        let m = self.matrix(aspect);
        let c: [f32; 4] =
            std::array::from_fn(|j| m[0][j] * p[0] + m[1][j] * p[1] + m[2][j] * p[2] + m[3][j]);
        (c[3] > NEAR).then(|| [c[0] / c[3], c[1] / c[3]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_goes_through_the_point_that_it_projects_to() {
        let mut c = Camera::default();
        c.turn(0.4, -0.2);
        c.shift(0.1, -0.05);
        for p in [[0.3, -0.2, 0.1], [0.0; 3], [-0.5, 0.5, -0.5]] {
            let [x, y] = c.project(p, 1.6).unwrap();
            let (eye, ray) = (c.basis().eye, c.ray(x, y, 1.6));
            let to = unit(add(p, eye, -1.0));
            assert!(dot(to, ray) > 0.999_99, "{p:?}");
        }
    }

    #[test]
    fn right_is_right_and_up_is_up() {
        // from the negative y axis: x to the right, z up
        let c = Camera {
            yaw: -std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
            ..Camera::default()
        };
        let [x, y] = c.project([0.2, 0.0, 0.1], 1.0).unwrap();
        assert!(x > 0.0 && y > 0.0 && (x - 2.0 * y).abs() < 1e-5);
        assert!(c.project([0.0, -5.0, 0.0], 1.0).is_none());
    }

    #[test]
    fn depths_are_between_zero_and_one() {
        let c = Camera::default();
        let m = c.matrix(1.0);
        let b = c.basis();
        for (d, want) in [(NEAR, 0.0), (FAR, 1.0)] {
            let p = add(b.eye, b.forward, d);
            let [z, w] = [2, 3].map(|j| m[0][j] * p[0] + m[1][j] * p[1] + m[2][j] * p[2] + m[3][j]);
            assert!((z / w - want).abs() < 1e-3, "{d}: {}", z / w);
        }
    }

    #[test]
    fn it_stops_before_the_poles() {
        let mut c = Camera::default();
        c.turn(0.0, 9.0);
        assert_eq!(c.pitch, STEEPEST);
        c.zoom(0.0);
        assert!(c.distance > 0.0);
        c.zoom(f32::NAN);
        assert!(c.distance.is_finite());
    }
}
