// SPDX-License-Identifier: GPL-3.0-or-later
//! Pulsating flow of a Newtonian fluid in a rigid pipe or between plates.

use olb_core::units::{Acceleration, Length, Time, Velocity, Viscosity};
use olb_functors::Channel;

/// Flow driven by the acceleration `amplitude cos(2π t / period)`, long after its start.
///
/// J. R. Womersley, J. Physiol. 127 (1955), 553-563. Reliable up to a Womersley number of
/// about 40; the aorta has 20.
#[derive(Clone, Copy, Debug)]
pub struct Womersley {
    /// Cross-section.
    pub channel: Channel,
    /// Kinematic viscosity.
    pub viscosity: Viscosity,
    /// Duration of a pulse.
    pub period: Time,
    /// Largest acceleration.
    pub amplitude: Acceleration,
}

type Complex = [f64; 2];
fn mul(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}
fn div(a: Complex, b: Complex) -> Complex {
    let n = b[0] * b[0] + b[1] * b[1];
    let c = mul(a, [b[0], -b[1]]);
    [c[0] / n, c[1] / n]
}

impl Womersley {
    fn angular(&self) -> f64 {
        std::f64::consts::TAU / self.period.si()
    }

    /// Womersley number: half the width over the depth to which the pulse reaches.
    pub fn number(&self) -> f64 {
        let (Channel::Plates(r) | Channel::Pipe(r)) = self.channel;
        r.si() * (self.angular() / self.viscosity.si()).sqrt()
    }

    /// `Σ zᵏ / d(k)` with `z = i s²`: `cosh(√i s)` between plates, `J₀(i^{3/2} s)` in a pipe.
    fn shape(&self, s: f64) -> Complex {
        let (mut sum, mut term) = ([1.0, 0.0], [1.0, 0.0]);
        for k in 1..400 {
            let k = f64::from(k);
            let divisor = match self.channel {
                Channel::Plates(_) => (2.0 * k - 1.0) * 2.0 * k,
                Channel::Pipe(_) => 4.0 * k * k,
            };
            term = mul(term, [0.0, s * s / divisor]);
            sum = [sum[0] + term[0], sum[1] + term[1]];
            if term[0].hypot(term[1]) < 1e-17 * sum[0].hypot(sum[1]) {
                break;
            }
        }
        sum
    }

    /// Velocity at `distance` from the middle.
    pub fn velocity(&self, distance: Length, time: Time) -> Velocity {
        let (Channel::Plates(r) | Channel::Pipe(r)) = self.channel;
        let (alpha, share) = (self.number(), (distance / r).abs());
        if share >= 1.0 {
            return Velocity::new(0.0);
        }
        let ratio = div(self.shape(alpha * share), self.shape(alpha));
        let phase = self.angular() * time.si();
        // the real part of a/(iω) e^{iωt} (1 − ratio)
        let turned = mul([phase.sin(), -phase.cos()], [1.0 - ratio[0], -ratio[1]]);
        Velocity::new(self.amplitude.si() / self.angular() * turned[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The momentum equation, by finite differences.
    #[test]
    fn the_solution_satisfies_the_equation() {
        let r = Length::new(0.01);
        for channel in [Channel::Plates(r), Channel::Pipe(r)] {
            for nu in [1e-3, 4e-6, 1e-6] {
                let w = Womersley {
                    channel,
                    viscosity: Viscosity::new(nu),
                    period: Time::new(0.8),
                    amplitude: Acceleration::new(2.0),
                };
                let u = |x: f64, t: f64| w.velocity(Length::new(x), Time::new(t)).si();
                assert_eq!(u(0.01, 0.3), 0.0);
                assert!(u(0.01 * (1.0 - 1e-9), 0.3).abs() < 1e-6);
                for (x, t) in [(0.002, 0.1), (0.007, 0.5), (0.0095, 0.35)] {
                    let (dx, dt) = (2e-6, 1e-4);
                    let rate = (u(x, t + dt) - u(x, t - dt)) / (2.0 * dt);
                    let curve = (u(x + dx, t) - 2.0 * u(x, t) + u(x - dx, t)) / (dx * dx);
                    let slope = (u(x + dx, t) - u(x - dx, t)) / (2.0 * dx);
                    let round = if matches!(channel, Channel::Pipe(_)) {
                        slope / x
                    } else {
                        0.0
                    };
                    let push = 2.0 * (std::f64::consts::TAU * t / 0.8).cos();
                    let off = rate - push - nu * (curve + round);
                    assert!(off.abs() < 2e-3, "{channel:?} {nu} {x}: {off:e}");
                }
            }
        }
    }
}
