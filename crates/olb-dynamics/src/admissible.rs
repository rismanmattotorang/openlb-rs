// SPDX-License-Identifier: GPL-3.0-or-later
//! Makes a state that a lattice can continue from density, velocity and stress of any origin.

use crate::equilibrium::{from_pi, second_order_all};
use olb_core::Float;
use olb_descriptor::NavierStokes;

/// Populations that are safe to start from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Admitted<P> {
    /// Populations as deviations `f − t`.
    pub pops: P,
    /// Was the velocity shortened to the largest Mach number?
    pub shortened: bool,
    /// Share of the stress that was kept, 0 to 1.
    pub kept: f64,
}

/// The projection of proposition 16: the populations have the density `rho` and the velocity
/// `u`, shortened to `max_mach` where it is longer, carry as much of the non-equilibrium
/// stress as possible, and none of them is negative. `None` if the density is not positive or
/// a value is not finite. `max_mach` must be at most 1.
pub fn admit<R: Float, D: NavierStokes>(
    rho: f64,
    u: [f64; 3],
    stress: &[f64; 6],
    max_mach: f64,
) -> Option<Admitted<D::Pops<R>>> {
    let finite = u.iter().chain(stress).all(|v| v.is_finite());
    if !(finite && rho.is_finite() && rho > 0.0) {
        return None;
    }
    let speed = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    let limit = max_mach.clamp(0.0, 1.0) / D::inv_cs2::<f64>().sqrt();
    let shortened = speed > limit;
    let u = if shortened {
        u.map(|v| v * limit / speed)
    } else {
        u
    };
    let equilibrium = second_order_all::<f64, D>(rho, &u);
    let mut kept = 1.0f64;
    for (i, &f) in equilibrium.as_ref().iter().enumerate() {
        let part = from_pi::<f64, D>(i, stress);
        if part < 0.0 {
            // a little less than the largest share, for rounding
            kept = kept.min((f + D::t::<f64>(i)).max(0.0) / -part * (1.0 - 1e-9));
        }
    }
    let equilibrium = equilibrium.as_ref();
    Some(Admitted {
        pops: D::pops(|i| R::from_f64(equilibrium[i] + kept * from_pi::<f64, D>(i, stress))),
        shortened,
        kept,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use olb_descriptor::{D2Q9, D3Q15, D3Q19, D3Q27};

    fn holds<D: NavierStokes>() {
        // deterministic noise between -1 and 1
        let noise = |k: usize| {
            let z = (k as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let mut limited = [0, 0];
        for n in 0..2000 {
            let v = |k: usize| noise(31 * n + k);
            let rho = 1.0 + 0.5 * v(0);
            let u = std::array::from_fn(|d| if d < D::D { 0.4 * v(1 + d) } else { 0.0 });
            let stress = std::array::from_fn(|k| {
                if k < 3 || D::D == 3 {
                    0.05 * v(0).abs() * v(4 + k)
                } else {
                    0.0
                }
            });
            let a = admit::<f64, D>(rho, u, &stress, 0.8).unwrap();
            let f = a.pops.as_ref();
            let sum = |g: &dyn Fn(usize) -> f64| (0..D::Q).map(|i| g(i) * f[i]).sum::<f64>();
            assert!((1.0 + sum(&|_| 1.0) - rho).abs() < 1e-13);
            let got: [f64; 3] = std::array::from_fn(|d| sum(&|i| f64::from(D::C[i][d])) / rho);
            let speed = |u: [f64; 3]| u.iter().map(|v| v * v).sum::<f64>().sqrt();
            let limit = 0.8 / 3f64.sqrt();
            assert!(speed(got) <= limit * (1.0 + 1e-12));
            assert_eq!(a.shortened, speed(u) > limit);
            if !a.shortened {
                assert!((0..3).all(|d| (got[d] - u[d]).abs() < 1e-13));
                // the stress is there, but for the limiter
                let mut k = 0;
                for a_ in 0..D::D {
                    for b in a_..D::D {
                        let c = |i: usize| f64::from(D::C[i][a_]) * f64::from(D::C[i][b]);
                        let rest = if a_ == b { (rho - 1.0) / 3.0 } else { 0.0 };
                        let got = sum(&c) - rest - rho * u[a_] * u[b];
                        assert!((got - a.kept * stress[k]).abs() < 1e-13, "{n} {a_}{b}");
                        k += 1;
                    }
                }
            }
            assert!((0..D::Q).all(|i| f[i] + D::t::<f64>(i) >= 0.0), "{n}");
            limited[0] += usize::from(a.shortened);
            limited[1] += usize::from(a.kept < 1.0);
        }
        // the samples reach both limits, and not always
        assert!(
            limited.iter().all(|n| (20..1980).contains(n)),
            "{limited:?}"
        );
    }

    /// Proposition 16, statements (a) to (c).
    #[test]
    fn mass_momentum_and_sign() {
        holds::<D2Q9>();
        holds::<D3Q15>();
        holds::<D3Q19>();
        holds::<D3Q27>();
        for (rho, x) in [
            (0.0, 0.0),
            (-1.0, 0.0),
            (f64::NAN, 0.0),
            (1.0, f64::INFINITY),
        ] {
            assert!(admit::<f64, D2Q9>(rho, [x, 0.0, 0.0], &[0.0; 6], 0.5).is_none());
        }
    }
}
