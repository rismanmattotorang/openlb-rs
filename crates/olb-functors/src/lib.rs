// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytical solutions, reference data and error norms.
#![forbid(unsafe_code)]

mod channel;
mod force;
mod signal;
mod wall_shear;

pub use channel::{Channel, natural_convection};
pub use force::{MomentumExchange, coefficients};
pub use signal::Oscillation;
pub use wall_shear::WallShear;

use olb_core::units::{Acceleration, Length, Time, Velocity, Viscosity};

/// Relative errors of a field against a reference.
///
/// Upstream: src/functors/lattice/integral/superLpNorm*.h @ 11b5b76e
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorNorms {
    /// Mean absolute error over mean absolute reference.
    pub l1: f64,
    /// Root-mean-square error over root-mean-square reference.
    pub l2: f64,
    /// Largest error over largest reference value.
    pub linf: f64,
    /// Number of samples.
    pub samples: usize,
}

impl ErrorNorms {
    /// Compare pairs of (computed, reference) vectors. `None` without samples or if the
    /// reference vanishes everywhere.
    pub fn relative<const N: usize>(
        pairs: impl IntoIterator<Item = ([f64; N], [f64; N])>,
    ) -> Option<Self> {
        let (mut e, mut r, mut samples) = ([0.0f64; 3], [0.0f64; 3], 0);
        let add = |s: &mut [f64; 3], sqr: f64| {
            s[0] += sqr.sqrt();
            s[1] += sqr;
            // f64::max would drop a NaN
            if !s[2].is_nan() && (sqr.is_nan() || sqr.sqrt() > s[2]) {
                s[2] = sqr.sqrt();
            }
        };
        for (a, b) in pairs {
            add(&mut e, (0..N).map(|k| (a[k] - b[k]).powi(2)).sum());
            add(&mut r, (0..N).map(|k| b[k].powi(2)).sum());
            samples += 1;
        }
        (r[2] > 0.0).then(|| Self {
            l1: e[0] / r[0],
            l2: (e[1] / r[1]).sqrt(),
            linf: e[2] / r[2],
            samples,
        })
    }
}

/// Observed order of convergence from errors on two grids whose cell sizes differ by `ratio`.
pub fn order_of_convergence(coarse: f64, fine: f64, ratio: f64) -> f64 {
    (coarse / fine).ln() / ratio.ln()
}

/// Plane Poiseuille flow between walls at `0` and `height`, driven by a constant
/// acceleration.
pub fn poiseuille_plane(y: Length, height: Length, a: Acceleration, nu: Viscosity) -> Velocity {
    let (y, h) = (y.si(), height.si());
    Velocity::new(a.si() / (2.0 * nu.si()) * y * (h - y))
}

/// Poiseuille flow in a circular pipe at distance `r` from the axis.
pub fn poiseuille_pipe(r: Length, radius: Length, a: Acceleration, nu: Viscosity) -> Velocity {
    let (r, big) = (r.si(), radius.si());
    Velocity::new((a.si() / (4.0 * nu.si()) * (big * big - r * r)).max(0.0))
}

/// Decaying Taylor–Green vortex in the periodic square `[0, length]²` with one vortex pair
/// per direction.
pub fn taylor_green(
    p: [Length; 2],
    length: Length,
    u0: Velocity,
    nu: Viscosity,
    t: Time,
) -> [Velocity; 2] {
    let k = std::f64::consts::TAU / length.si();
    let [x, y] = p.map(|v| k * v.si());
    let decay = u0 * (-2.0 * nu.si() * k * k * t.si()).exp();
    [decay * (-x.cos() * y.sin()), decay * (x.sin() * y.cos())]
}

/// Horizontal velocity on the vertical centre line of the lid-driven cavity at Re = 100, as
/// `(y / H, u / U)`. Source: Ghia, Ghia and Shin, J. Comput. Phys. 48 (1982), table I.
pub const GHIA_RE100: [(f64, f64); 17] = [
    (1.0, 1.0),
    (125.0 / 128.0, 0.84123),
    (124.0 / 128.0, 0.78871),
    (123.0 / 128.0, 0.73722),
    (122.0 / 128.0, 0.68717),
    (109.0 / 128.0, 0.23151),
    (94.0 / 128.0, 0.00332),
    (79.0 / 128.0, -0.13641),
    (64.0 / 128.0, -0.20581),
    (58.0 / 128.0, -0.21090),
    (36.0 / 128.0, -0.15662),
    (22.0 / 128.0, -0.10150),
    (13.0 / 128.0, -0.06434),
    (9.0 / 128.0, -0.04775),
    (8.0 / 128.0, -0.04192),
    (7.0 / 128.0, -0.03717),
    (0.0, 0.0),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norms_of_a_scaled_field() {
        let e = ErrorNorms::relative([([1.1, 0.0], [1.0, 0.0]), ([2.2, 0.0], [2.0, 0.0])]).unwrap();
        for v in [e.l1, e.l2, e.linf] {
            assert!((v - 0.1).abs() < 1e-12);
        }
        assert_eq!(ErrorNorms::relative([([1.0], [0.0])]), None);
        let nan = ErrorNorms::relative([([f64::NAN], [1.0]), ([1.0], [1.0])]).unwrap();
        assert!(nan.linf.is_nan() && nan.l2.is_nan());
        assert!((order_of_convergence(4.0, 1.0, 2.0) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn poiseuille_flows_vanish_at_the_wall_and_peak_in_the_middle() {
        let (a, nu, h) = (
            Acceleration::new(8.0),
            Viscosity::new(1.0),
            Length::new(1.0),
        );
        assert_eq!(poiseuille_plane(h, h, a, nu).si(), 0.0);
        assert_eq!(poiseuille_plane(h * 0.5, h, a, nu).si(), 1.0);
        assert_eq!(poiseuille_pipe(Length::new(0.0), h, a, nu).si(), 2.0);
    }

    /// The vortex is divergence free and decays with the viscous rate.
    #[test]
    fn taylor_green_is_a_solution() {
        let (l, u0, nu) = (Length::new(1.0), Velocity::new(1.0), Viscosity::new(0.01));
        let u = |x: f64, y: f64, t: f64| {
            taylor_green([Length::new(x), Length::new(y)], l, u0, nu, Time::new(t))
                .map(Velocity::si)
        };
        let e = 1e-5;
        let div = (u(0.3 + e, 0.2, 0.0)[0] - u(0.3 - e, 0.2, 0.0)[0] + u(0.3, 0.2 + e, 0.0)[1]
            - u(0.3, 0.2 - e, 0.0)[1])
            / (2.0 * e);
        assert!(div.abs() < 1e-8);
        let k2 = (2.0 * std::f64::consts::PI).powi(2);
        assert!((u(0.3, 0.2, 1.0)[0] / u(0.3, 0.2, 0.0)[0] - (-0.02 * k2).exp()).abs() < 1e-12);
    }
}
