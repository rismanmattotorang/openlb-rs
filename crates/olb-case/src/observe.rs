// SPDX-License-Identifier: GPL-3.0-or-later
//! Looking at a run from outside while it computes.

use crate::Progress;

/// Follows a run. Nothing an observer does changes the flow; it can only end the run early.
pub trait Observer {
    /// Called once per interval.
    fn progress(&mut self, _: &Progress) {}
    /// Asked before every step. After `true` the run ends as if its time were up, with a
    /// checkpoint from which it can continue.
    fn stop(&mut self) -> bool {
        false
    }
    /// Asked once per interval: is a picture of the flow needed? The end of the run always
    /// provides one if [`frame_cells`](Self::frame_cells) is not zero.
    fn wants_frame(&mut self) -> bool {
        false
    }
    /// Largest number of points of a picture; larger lattices are thinned out.
    fn frame_cells(&self) -> usize {
        0
    }
    /// Receives the picture.
    fn frame(&mut self, _: Frame) {}
}

/// Observer that only listens to the progress.
pub(crate) struct Listener<'a>(pub &'a mut dyn FnMut(&Progress));

impl Observer for Listener<'_> {
    fn progress(&mut self, p: &Progress) {
        (self.0)(p)
    }
}

/// Velocity and pressure at one time, on every n-th cell of each axis.
#[derive(Clone, Debug)]
pub struct Frame {
    /// Completed steps.
    pub step: u64,
    /// Simulated time, s.
    pub time: f64,
    /// Points per axis.
    pub size: [usize; 3],
    /// Distance between two points, m.
    pub spacing: f64,
    /// Position of the first point, m.
    pub origin: [f64; 3],
    /// Velocity, m/s; x runs fastest. Zero in solids.
    pub velocity: Vec<[f32; 3]>,
    /// Gauge pressure, Pa. NaN in solids.
    pub pressure: Vec<f32>,
    /// Part of each cell that is liquid, in cases with a free surface, or that the second fluid
    /// fills, in cases with two fluids; empty in all others.
    pub liquid: Vec<f32>,
    /// Smallest and largest value of every quantity. A client asks for them with every plane.
    pub(crate) ranges: [[f32; 2]; 5],
}

/// Scalar that a [`Frame`] can show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// Magnitude of the velocity, m/s.
    Speed,
    /// Component of the velocity, m/s.
    Velocity(usize),
    /// Gauge pressure, Pa.
    Pressure,
}

impl std::str::FromStr for Quantity {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s {
            "speed" => Self::Speed,
            "u" => Self::Velocity(0),
            "v" => Self::Velocity(1),
            "w" => Self::Velocity(2),
            "pressure" => Self::Pressure,
            _ => {
                return Err(format!(
                    "unknown quantity {s:?}: speed, u, v, w or pressure"
                ));
            }
        })
    }
}

/// A plane of a [`Frame`].
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    /// Points along the first and the second remaining axis; the first runs fastest.
    pub size: [usize; 2],
    /// Values; NaN in solids.
    pub values: Vec<f32>,
}

impl Frame {
    /// The plane number `index` normal to `axis`. `None` if there is no such plane.
    pub fn slice(&self, quantity: Quantity, axis: usize, index: usize) -> Option<Slice> {
        if index >= *self.size.get(axis)? {
            return None;
        }
        let [nx, ny, _] = self.size;
        let stride = [1, nx, nx * ny];
        let (a, b) = [(1, 2), (0, 2), (0, 1)][axis];
        let start = index * stride[axis];
        let cells = (0..self.size[b])
            .flat_map(|j| (0..self.size[a]).map(move |i| start + i * stride[a] + j * stride[b]));
        Some(Slice {
            size: [self.size[a], self.size[b]],
            values: cells.map(|k| self.value(quantity, k)).collect(),
        })
    }

    /// The whole picture as bytes, little-endian: `OLBF`, version 1 and the points per axis
    /// (`u32`); the step (`u64`); time, spacing and origin (`f64`); the pressures, NaN in
    /// solids, then the velocities (`f32`), x fastest.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(68 + 16 * self.pressure.len());
        out.extend(b"OLBF");
        out.extend(1u32.to_le_bytes());
        for n in self.size {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(self.step.to_le_bytes());
        for v in [self.time, self.spacing].iter().chain(&self.origin) {
            out.extend(v.to_le_bytes());
        }
        for v in self.pressure.iter().chain(self.velocity.iter().flatten()) {
            out.extend(v.to_le_bytes());
        }
        out
    }

    /// Smallest and largest value of a quantity in the fluid.
    pub fn range(&self, quantity: Quantity) -> [f32; 2] {
        self.ranges[match quantity {
            Quantity::Velocity(d) => d.min(2),
            Quantity::Speed => 3,
            Quantity::Pressure => 4,
        }]
    }

    /// Fill in the ranges.
    pub(crate) fn with_ranges(mut self) -> Self {
        let mut ranges = [[f32::INFINITY, f32::NEG_INFINITY]; 5];
        for (u, &p) in self.velocity.iter().zip(&self.pressure) {
            if p.is_nan() {
                continue;
            }
            for ([lo, hi], v) in ranges.iter_mut().zip([u[0], u[1], u[2], speed(u), p]) {
                *lo = lo.min(v);
                *hi = hi.max(v);
            }
        }
        self.ranges = ranges;
        self
    }

    fn value(&self, quantity: Quantity, k: usize) -> f32 {
        let u = self.velocity[k];
        if self.pressure[k].is_nan() {
            return f32::NAN;
        }
        match quantity {
            Quantity::Speed => speed(&u),
            Quantity::Velocity(d) => u[d.min(2)],
            Quantity::Pressure => self.pressure[k],
        }
    }
}

fn speed(u: &[f32; 3]) -> f32 {
    (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_pick_the_right_cells() {
        let size = [2, 3, 4];
        let frame = Frame {
            step: 0,
            time: 0.0,
            size,
            spacing: 1.0,
            origin: [0.0; 3],
            velocity: vec![[3.0, 4.0, 0.0]; 24],
            pressure: (0..24).map(|k| k as f32).collect(),
            liquid: Vec::new(),
            ranges: Default::default(),
        }
        .with_ranges();
        let p = |axis, index| frame.slice(Quantity::Pressure, axis, index).unwrap();
        assert_eq!(p(0, 1).size, [3, 4]);
        assert_eq!(p(0, 1).values[..4], [1.0, 3.0, 5.0, 7.0]);
        assert_eq!(p(1, 2).values[..3], [4.0, 5.0, 10.0]);
        assert_eq!(p(2, 3).values, [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]);
        assert_eq!(frame.slice(Quantity::Speed, 2, 0).unwrap().values, [5.0; 6]);
        assert!(frame.slice(Quantity::Speed, 2, 4).is_none());
        assert!(frame.slice(Quantity::Speed, 3, 0).is_none());
        assert_eq!(frame.range(Quantity::Pressure), [0.0, 23.0]);
        assert_eq!(frame.range(Quantity::Speed), [5.0, 5.0]);
        assert_eq!(frame.range(Quantity::Velocity(1)), [4.0, 4.0]);
        let bytes = frame.to_bytes();
        assert_eq!(bytes.len(), 68 + 16 * 24);
        assert_eq!(bytes[8..12], 2u32.to_le_bytes());
        assert_eq!(bytes[36..44], 1f64.to_le_bytes());
        assert_eq!(bytes[68 + 4 * 23..68 + 4 * 24], 23f32.to_le_bytes());
        assert_eq!(bytes[68 + 4 * 24 + 4..][..4], 4f32.to_le_bytes());
    }
}
