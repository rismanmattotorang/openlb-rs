// SPDX-License-Identifier: GPL-3.0-or-later
//! What the pulse does to the wall of a vessel.

use olb_core::units::{Pressure, Time};

/// The wall shear stress of many points, added up over a pulse.
///
/// Definitions: X. He and D. N. Ku, J. Biomech. Eng. 118 (1996), 74-82 (oscillatory shear
/// index); H. A. Himburg et al., Am. J. Physiol. Heart 286 (2004), H1916 (residence time).
#[derive(Clone, Debug)]
pub struct WallShearHistory {
    vector: Vec<[f64; 3]>,
    magnitude: Vec<f64>,
    time: f64,
}

impl WallShearHistory {
    /// A history of so many points, without samples.
    pub fn new(points: usize) -> Self {
        Self {
            vector: vec![[0.0; 3]; points],
            magnitude: vec![0.0; points],
            time: 0.0,
        }
    }

    /// Add the stress that acted for `duration`. `None` if the number of points differs.
    pub fn add(&mut self, stress: &[[Pressure; 3]], duration: Time) -> Option<()> {
        if stress.len() != self.vector.len() {
            return None;
        }
        let dt = duration.si();
        for ((v, m), s) in self.vector.iter_mut().zip(&mut self.magnitude).zip(stress) {
            let s = s.map(Pressure::si);
            (0..3).for_each(|d| v[d] += dt * s[d]);
            *m += dt * norm(&s);
        }
        self.time += dt;
        Some(())
    }

    /// Time-averaged wall shear stress of every point.
    pub fn average(&self) -> Vec<Pressure> {
        let of = |m: &f64| Pressure::new(if self.time > 0.0 { m / self.time } else { 0.0 });
        self.magnitude.iter().map(of).collect()
    }

    /// Oscillatory shear index: 0 where the stress keeps its direction, 1/2 where it swings
    /// back and forth in equal parts. 0 where there is no stress.
    pub fn oscillatory_index(&self) -> Vec<f64> {
        let points = self.vector.iter().zip(&self.magnitude);
        let of = |(v, &m): (&[f64; 3], &f64)| {
            if m > 0.0 {
                (0.5 * (1.0 - norm(v) / m)).max(0.0)
            } else {
                0.0
            }
        };
        points.map(of).collect()
    }

    /// Relative residence time in 1/Pa: `1 / ((1 − 2 OSI) TAWSS)`, the inverse of the length
    /// of the mean stress. Infinite where that vanishes.
    pub fn residence_time(&self) -> Vec<f64> {
        self.vector.iter().map(|v| self.time / norm(v)).collect()
    }
}

fn norm(v: &[f64; 3]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_swinging_and_turning_stress() {
        let mut h = WallShearHistory::new(3);
        const N: usize = 1000;
        for k in 0..N {
            let phase = std::f64::consts::TAU * k as f64 / N as f64;
            let now = [
                [2.0, 0.0, 0.0],
                [3.0 * phase.sin(), 0.0, 0.0],
                // a mean stress of 1 with a swing of 2
                [0.0, 1.0 + 2.0 * phase.cos(), 0.0],
            ];
            let now = now.map(|v| v.map(Pressure::new));
            h.add(&now, Time::new(1.0 / N as f64)).unwrap();
        }
        let (mean, osi, rrt) = (h.average(), h.oscillatory_index(), h.residence_time());
        assert!((mean[0].si() - 2.0).abs() < 1e-12 && osi[0] < 1e-12);
        assert!((rrt[0] - 0.5).abs() < 1e-12);
        assert!((mean[1].si() - 6.0 / std::f64::consts::PI).abs() < 1e-4);
        assert!((osi[1] - 0.5).abs() < 1e-9 && rrt[1] > 1e9);
        // mean of |1 + 2 cos| over a turn: 1/3 + 2 √3/π
        let exact = 1.0 / 3.0 + 2.0 * 3f64.sqrt() / std::f64::consts::PI;
        assert!((mean[2].si() - exact).abs() < 1e-4);
        assert!((osi[2] - 0.5 * (1.0 - 1.0 / exact)).abs() < 1e-4);
        assert!((rrt[2] - 1.0).abs() < 1e-9);
        assert!(h.add(&[], Time::new(1.0)).is_none());
    }
}
