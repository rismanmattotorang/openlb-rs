// SPDX-License-Identifier: GPL-3.0-or-later
//! Steady flow of a generalised Newtonian fluid between plates and in pipes.

use olb_core::units::{Acceleration, Length, Velocity};

/// A channel with a constant driving acceleration. The shear stress over the density grows
/// linearly from the middle to the wall, whatever the fluid is; the viscosity law turns it
/// into a shear rate, and the shear rate adds up to the velocity.
#[derive(Clone, Copy, Debug)]
pub enum Channel {
    /// Between plates, half the distance apart.
    Plates(Length),
    /// Pipe of this radius.
    Pipe(Length),
}

impl Channel {
    /// Velocity at `distance` from the middle. `viscosity` maps a shear rate in 1/s to a
    /// kinematic viscosity in m²/s; the stress `viscosity(γ) γ` must grow with `γ`. Below
    /// its yield stress a fluid moves as a plug, with shear rate zero.
    pub fn velocity(
        self,
        distance: Length,
        a: Acceleration,
        viscosity: impl Fn(f64) -> f64,
    ) -> Velocity {
        let (Self::Plates(wall) | Self::Pipe(wall)) = self;
        let share = if matches!(self, Self::Pipe(_)) {
            0.5
        } else {
            1.0
        };
        let (wall, slope) = (wall.si(), a.si().abs() * share);
        let from = distance.si().abs();
        if from >= wall || slope == 0.0 {
            return Velocity::new(0.0);
        }
        let shear_rate = |r: f64| {
            let stress = slope * r;
            let too_much = |g: f64| viscosity(g) * g > stress;
            // the smallest rate stands for a rigid fluid
            const REST: f64 = 1e-12;
            if too_much(REST) {
                return 0.0;
            }
            let (mut low, mut high) = (REST, 1.0);
            while !too_much(high) && high < 1e18 {
                (low, high) = (high, 2.0 * high);
            }
            // halving the exponent first finds small rates quickly
            for _ in 0..200 {
                let middle = if high > 2.0 * low {
                    (low * high).sqrt()
                } else {
                    0.5 * (low + high)
                };
                if too_much(middle) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            0.5 * (low + high)
        };
        // Simpson's rule; the kink at a yield surface costs little on this many intervals
        const N: usize = 400;
        let h = (wall - from) / N as f64;
        let weight = |k: usize| match k {
            0 | N => 1.0,
            k if k % 2 == 1 => 4.0,
            _ => 2.0,
        };
        let sum: f64 = (0..=N)
            .map(|k| weight(k) * shear_rate(from + k as f64 * h))
            .sum();
        Velocity::new(a.si().signum() * sum * h / 3.0)
    }
}

/// Buoyant flow in a square cavity with a hot and a cold side wall, Pr = 0.71: the largest
/// horizontal velocity on the vertical centre line, the largest vertical velocity on the
/// horizontal centre line, both times `length / diffusivity`, and the mean Nusselt number.
///
/// Source: G. de Vahl Davis, Int. J. Numer. Methods Fluids 3 (1983), 249-264.
pub fn natural_convection(rayleigh: f64) -> Option<[f64; 3]> {
    let table = [
        (1e3, [3.649, 3.697, 1.118]),
        (1e4, [16.178, 19.617, 2.243]),
        (1e5, [34.73, 68.59, 4.519]),
        (1e6, [64.63, 219.36, 8.800]),
    ];
    let near = |r: f64| (rayleigh / r - 1.0).abs() < 1e-6;
    table.iter().find(|(r, _)| near(*r)).map(|(_, v)| *v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{poiseuille_pipe, poiseuille_plane};
    use olb_core::units::Viscosity;

    #[test]
    fn a_newtonian_fluid_gives_the_parabolas() {
        let (h, a, nu) = (
            Length::new(0.01),
            Acceleration::new(2.0),
            Viscosity::new(1e-4),
        );
        for r in [0.0, 0.004, 0.0099] {
            let at = Length::new(r);
            let u = Channel::Plates(h).velocity(at, a, |_| 1e-4).si();
            let exact = poiseuille_plane(at + h, h * 2.0, a, nu).si();
            assert!((u / exact - 1.0).abs() < 1e-9, "{u} {exact}");
            let u = Channel::Pipe(h).velocity(at, a, |_| 1e-4).si();
            assert!((u / poiseuille_pipe(at, h, a, nu).si() - 1.0).abs() < 1e-9);
        }
    }

    /// R. P. Chhabra and J. F. Richardson, Non-Newtonian Flow and Applied Rheology, eq. 3.18.
    #[test]
    fn a_herschel_bulkley_fluid_has_a_plug() {
        let (radius, a, yield_stress, m, n) = (0.02, 5.0, 0.02, 1e-3, 0.5);
        let law = |g: f64| m * f64::powf(g, n - 1.0) + yield_stress / g;
        let wall = 0.5 * a * radius;
        let phi = yield_stress / wall;
        let exact = |r: f64| {
            let e = (n + 1.0) / n;
            let factor = radius * n / (n + 1.0) * (wall / m).powf(1.0 / n);
            factor * ((1.0 - phi).powf(e) - (r / radius - phi).max(0.0).powf(e))
        };
        for r in [0.0, 0.3 * radius, 0.6 * radius, 0.9 * radius] {
            let u = Channel::Pipe(Length::new(radius)).velocity(
                Length::new(r),
                Acceleration::new(a),
                law,
            );
            assert!(
                (u.si() / exact(r) - 1.0).abs() < 1e-4,
                "{} {}",
                u.si(),
                exact(r)
            );
        }
    }
}
