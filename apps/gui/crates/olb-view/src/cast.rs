// SPDX-License-Identifier: GPL-3.0-or-later
//! Volume rendering on the CPU. The shader in `olb-render` uses the same formulas and is
//! compared with this one.

use crate::camera::{Camera, V3, add};
use crate::color::{ENTRIES, Transfer, normalise};
use crate::grid::Scalar;
use crate::slice::Image;

/// What a volume looks like.
#[derive(Clone, Debug)]
pub struct Look {
    /// Colour and opacity.
    pub transfer: Transfer,
    /// Values with the first and the last colour.
    pub range: [f32; 2],
    /// Factor for all opacities.
    pub density: f32,
    /// Samples per distance of two points.
    pub samples: f32,
    /// Shown part of the box, 0 to 1 along each axis.
    pub clip: [[f32; 2]; 3],
    /// Colour behind the volume, sRGB from 0 to 1.
    pub background: [f32; 3],
}

impl Look {
    /// The whole volume with the default colours.
    pub fn new(range: [f32; 2]) -> Self {
        Self {
            transfer: Transfer::default(),
            range,
            density: 1.0,
            samples: 2.0,
            clip: [[0.0, 1.0]; 3],
            background: [0.0; 3],
        }
    }
}

/// Rays end when less light than this comes through.
pub const REST: f32 = 0.01;

/// Where a ray enters and leaves a box.
pub fn cross_box(eye: V3, ray: V3, low: V3, high: V3) -> Option<[f32; 2]> {
    let (mut t0, mut t1) = (0.0f32, f32::INFINITY);
    for d in 0..3 {
        if ray[d].abs() < 1e-9 {
            if eye[d] < low[d] || eye[d] > high[d] {
                return None;
            }
            continue;
        }
        let (a, b) = ((low[d] - eye[d]) / ray[d], (high[d] - eye[d]) / ray[d]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    (t1 > t0).then_some([t0, t1])
}

/// Corners of the shown part in the scene.
pub fn clipped(half: V3, clip: [[f32; 2]; 3]) -> [V3; 2] {
    [0, 1].map(|e| std::array::from_fn(|d| half[d] * (2.0 * clip[d][e].clamp(0.0, 1.0) - 1.0)))
}

/// Draw a volume.
pub fn cast(s: &Scalar, look: &Look, camera: &Camera, width: usize, height: usize) -> Image {
    let table = look.transfer.table();
    let points = &s.points;
    let [low, high] = clipped(points.half(), look.clip);
    let eye = camera.basis().eye;
    let unit = points.scale();
    let aspect = width as f32 / height.max(1) as f32;
    let mut bgra = Vec::with_capacity(4 * width * height);
    for j in 0..height {
        for i in 0..width {
            let x = 2.0 * (i as f32 + 0.5) / width as f32 - 1.0;
            let y = 1.0 - 2.0 * (j as f32 + 0.5) / height as f32;
            let ray = camera.ray(x, y, aspect);
            let (mut color, mut through) = ([0.0f32; 3], 1.0f32);
            if let Some([t0, t1]) = cross_box(eye, ray, low, high) {
                let n = ((t1 - t0) / unit * look.samples).ceil().max(1.0);
                let step = (t1 - t0) / n;
                for k in 0..n as usize {
                    let p = add(eye, ray, t0 + (k as f32 + 0.5) * step);
                    let v = s.sample(points.from_scene(p));
                    if v.is_nan() {
                        continue;
                    }
                    let e = (normalise(v, look.range) * ENTRIES as f32) as usize;
                    let [r, g, b, a] = table[e.min(ENTRIES - 1)];
                    let a = 1.0 - (1.0 - (a * look.density).min(0.999)).powf(step / unit);
                    color = add(color, [r, g, b], through * a);
                    through *= 1.0 - a;
                    if through < REST {
                        break;
                    }
                }
            }
            let [r, g, b] = add(color, look.background, through)
                .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
            bgra.extend([b, g, r, 255]);
        }
    }
    Image {
        width,
        height,
        bgra,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Map;
    use crate::grid::tests::grid;

    fn from_front() -> Camera {
        Camera {
            yaw: 0.0,
            pitch: 0.0,
            ..Camera::default()
        }
    }

    #[test]
    fn a_homogeneous_volume_has_the_exact_opacity() {
        let g = grid([11, 11, 11], 1.0, |_| [0.0; 3], |_| 1.0);
        let s = Scalar::new(g.points, g.pressure);
        let mut look = Look::new([0.0, 1.0]);
        look.transfer = Transfer::new(Map::Grey, &[[0.0, 0.1], [1.0, 0.1]]);
        for samples in [0.5, 1.0, 3.0] {
            look.samples = samples;
            let image = cast(&s, &look, &from_front(), 1, 1);
            // ten distances with an opacity of 0.1 each
            let want = (1.0 - 0.9f32.powi(10)) * 255.0;
            let got = f32::from(image.bgra[0]);
            assert!((got - want).abs() <= 1.0, "{samples}: {got} {want}");
        }
        look.clip[0] = [0.0, 0.5];
        let half = f32::from(cast(&s, &look, &from_front(), 1, 1).bgra[0]);
        assert!((half - (1.0 - 0.9f32.powi(5)) * 255.0).abs() <= 1.0);
    }

    #[test]
    fn solids_and_the_outside_show_the_background() {
        let g = grid([5, 5, 5], 1.0, |_| [0.0; 3], |_| f64::NAN);
        let s = Scalar::new(g.points, g.pressure);
        let mut look = Look::new([0.0, 1.0]);
        look.background = [1.0, 0.0, 0.0];
        let image = cast(&s, &look, &Camera::default(), 9, 9);
        assert!(
            image
                .bgra
                .as_chunks()
                .0
                .iter()
                .all(|p| *p == [0, 0, 255, 255])
        );
    }

    #[test]
    fn the_front_hides_the_back() {
        // seen from +x: bright in front, dark behind
        let g = grid([9, 9, 9], 1.0, |_| [0.0; 3], |[x, _, _]| f64::from(x > 0.0));
        let s = Scalar::new(g.points, g.pressure);
        let mut look = Look::new([0.0, 1.0]);
        look.transfer = Transfer::new(Map::Grey, &[[0.0, 0.9], [1.0, 0.9]]);
        let at = |yaw: f32| {
            let c = Camera {
                yaw,
                ..from_front()
            };
            cast(&s, &look, &c, 1, 1).bgra[0]
        };
        assert!(at(0.0) > 240 && at(std::f32::consts::PI) < 15);
    }

    #[test]
    fn rays_miss_boxes() {
        let (low, high) = ([-1.0; 3], [1.0; 3]);
        let ray = |eye, ray| cross_box(eye, ray, low, high);
        assert_eq!(ray([-3.0, 0.0, 0.0], [1.0, 0.0, 0.0]), Some([2.0, 4.0]));
        assert_eq!(ray([0.0; 3], [1.0, 0.0, 0.0]), Some([0.0, 1.0]));
        assert_eq!(ray([-3.0, 2.0, 0.0], [1.0, 0.0, 0.0]), None);
        assert_eq!(ray([3.0, 0.0, 0.0], [1.0, 0.0, 0.0]), None);
    }
}
