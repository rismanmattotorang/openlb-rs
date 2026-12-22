// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2006, 2007 Jonas Latt
//   Copyright (C) 2021 Adrian Kummerlaender, Louis Kronberg, Julius Woerner
//! Moments of a cell. Boundary cells differ from bulk cells only in how density, velocity
//! and stress are obtained.
//!
//! Upstream: src/dynamics/momenta/{elements,aliases}.h, src/boundary/helper.h @ 11b5b76e

use crate::equilibrium::{norm_sqr, second_order};
use olb_cell::Cell;
use olb_core::Real;
use olb_descriptor::Descriptor;

/// Density, velocity and non-equilibrium stress of a cell.
pub trait Momenta<R: Real, D: Descriptor>: Copy {
    /// Density.
    fn rho<C: Cell<R, D>>(&self, cell: &C) -> R;
    /// Velocity.
    fn u<C: Cell<R, D>>(&self, cell: &C) -> [R; 3];
    /// Density and velocity.
    #[inline(always)]
    fn rho_u<C: Cell<R, D>>(&self, cell: &C) -> (R, [R; 3]) {
        (self.rho(cell), self.u(cell))
    }
    /// Non-equilibrium stress for given density and velocity.
    #[inline(always)]
    fn stress<C: Cell<R, D>>(&self, cell: &C, rho: R, u: &[R; 3]) -> [R; 6] {
        bulk_stress::<R, D>(|i| cell.pop(i), rho, u)
    }
}

/// Second moment of the populations minus the equilibrium stress.
#[inline(always)]
fn bulk_stress<R: Real, D: Descriptor>(pop: impl Fn(usize) -> R, rho: R, u: &[R; 3]) -> [R; 6] {
    let mut pi = [R::zero(); 6];
    let mut k = 0;
    for a in 0..D::D {
        for b in a..D::D {
            let mut s = R::zero();
            for i in 0..D::Q {
                s = s + R::int(i64::from(D::C[i][a]) * i64::from(D::C[i][b])) * pop(i);
            }
            s = s - rho * u[a] * u[b];
            if a == b {
                s = s - R::one() / D::inv_cs2::<R>() * (rho - R::one());
            }
            pi[k] = s;
            k += 1;
        }
    }
    pi
}

/// Moments summed from the populations.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bulk;

impl<R: Real, D: Descriptor> Momenta<R, D> for Bulk {
    #[inline(always)]
    fn rho<C: Cell<R, D>>(&self, cell: &C) -> R {
        let mut s = R::zero();
        for i in 0..D::Q {
            s = s + cell.pop(i);
        }
        s + R::one()
    }
    #[inline(always)]
    fn u<C: Cell<R, D>>(&self, cell: &C) -> [R; 3] {
        self.rho_u(cell).1
    }
    #[inline(always)]
    fn rho_u<C: Cell<R, D>>(&self, cell: &C) -> (R, [R; 3]) {
        let rho = self.rho(cell);
        let mut u = [R::zero(); 3];
        for d in 0..D::D {
            let mut j = R::zero();
            for i in 0..D::Q {
                j = j + cell.pop(i) * D::c::<R>(i, d);
            }
            u[d] = j / rho;
        }
        (rho, u)
    }
}

/// Moments shifted by a body force: `u + F/2`, and the matching stress correction.
#[derive(Clone, Copy, Debug)]
pub struct Forced<M>(pub M);

impl<R: Real, D: Descriptor, M: Momenta<R, D>> Momenta<R, D> for Forced<M> {
    #[inline(always)]
    fn rho<C: Cell<R, D>>(&self, cell: &C) -> R {
        self.0.rho(cell)
    }
    #[inline(always)]
    fn u<C: Cell<R, D>>(&self, cell: &C) -> [R; 3] {
        self.rho_u(cell).1
    }
    #[inline(always)]
    fn rho_u<C: Cell<R, D>>(&self, cell: &C) -> (R, [R; 3]) {
        let (rho, mut u) = self.0.rho_u(cell);
        let f = cell.force();
        for d in 0..D::D {
            u[d] = u[d] + f[d] * R::from_ratio(1, 2);
        }
        (rho, u)
    }
    #[inline(always)]
    fn stress<C: Cell<R, D>>(&self, cell: &C, rho: R, u: &[R; 3]) -> [R; 6] {
        let half = R::from_ratio(1, 2);
        let f = cell.force();
        let mut v = *u;
        for d in 0..D::D {
            v[d] = u[d] - half * f[d];
        }
        let mut pi = self.0.stress(cell, rho, &v);
        let mut k = 0;
        for a in 0..D::D {
            for b in a..D::D {
                pi[k] = pi[k] + half * rho * (f[a] * v[b] + v[a] * f[b]);
                k += 1;
            }
        }
        pi
    }
}

/// How a boundary cell obtains its moments.
///
/// Orientations are run-time values that are constant per cell, so they never become a
/// data-dependent branch of a traced kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wall {
    /// Prescribed velocity, density from the wall-parallel and outgoing populations, bulk stress.
    Velocity {
        /// Axis of the wall normal.
        axis: usize,
        /// Sign of the outward normal.
        side: i8,
    },
    /// As `Velocity`, with the stress built from known populations only.
    RegularizedVelocity {
        /// Axis of the wall normal.
        axis: usize,
        /// Sign of the outward normal.
        side: i8,
    },
    /// Prescribed density, normal velocity from the populations, bulk stress.
    Pressure {
        /// Axis of the wall normal.
        axis: usize,
        /// Sign of the outward normal.
        side: i8,
    },
    /// As `Pressure`, with the stress built from known populations only.
    RegularizedPressure {
        /// Axis of the wall normal.
        axis: usize,
        /// Sign of the outward normal.
        side: i8,
    },
    /// Prescribed velocity, bulk density and stress. Used at external corners and edges.
    FixedVelocity,
    /// Re-entrant corner or edge. Zero components of the normal mark the edge direction.
    Inner {
        /// Discrete outward normal.
        normal: [i8; 3],
    },
}

/// `2 Σ_outgoing + Σ_parallel + 1` for a wall.
#[inline(always)]
fn half_space<R: Real, D: Descriptor, C: Cell<R, D>>(cell: &C, axis: usize, side: i8) -> R {
    let (mut parallel, mut outgoing) = (R::zero(), R::zero());
    for i in 0..D::Q {
        let c = D::C[i][axis];
        if c == 0 {
            parallel = parallel + cell.pop(i);
        } else if c == side {
            outgoing = outgoing + cell.pop(i);
        }
    }
    R::int(2) * outgoing + parallel + R::one()
}

/// Density at a wall that moves with velocity `u` (Zou and He).
#[inline(always)]
fn velocity_rho<R: Real, D: Descriptor, C: Cell<R, D>>(cell: &C, axis: usize, side: i8) -> R {
    half_space::<R, D, C>(cell, axis, side)
        / (R::one() + R::int(side.into()) * cell.velocity()[axis])
}

#[inline(always)]
fn regularized_stress<R: Real, D: Descriptor, C: Cell<R, D>>(
    cell: &C,
    axis: usize,
    side: i8,
    rho: R,
    u: &[R; 3],
) -> [R; 6] {
    let u_sqr = norm_sqr::<R, D>(u);
    // the rest population never contributes to the second moment
    let neq = D::pops(|i| {
        if i == 0 {
            R::zero()
        } else {
            cell.pop(i) - second_order::<R, D>(i, rho, u, u_sqr)
        }
    });
    let mut pi = [R::zero(); 6];
    let mut k = 0;
    for a in 0..D::D {
        for b in a..D::D {
            let mut s = R::zero();
            for (group, factor) in [(0, 1), (side, 2)] {
                for i in 0..D::Q {
                    if D::C[i][axis] == group {
                        let cc = i64::from(D::C[i][a]) * i64::from(D::C[i][b]);
                        s = s + R::int(factor * cc) * neq.as_ref()[i];
                    }
                }
            }
            pi[k] = s;
            k += 1;
        }
    }
    pi
}

impl<R: Real, D: Descriptor> Momenta<R, D> for Wall {
    #[inline]
    fn rho<C: Cell<R, D>>(&self, cell: &C) -> R {
        match *self {
            Self::Velocity { axis, side } | Self::RegularizedVelocity { axis, side } => {
                velocity_rho::<R, D, C>(cell, axis, side)
            }
            Self::Pressure { .. } | Self::RegularizedPressure { .. } => cell.density(),
            Self::FixedVelocity => Bulk.rho(cell),
            Self::Inner { normal } => {
                let at = |axis: usize| velocity_rho::<R, D, C>(cell, axis, normal[axis]);
                if D::D == 2 {
                    return (at(0) + at(1)) / R::int(2);
                }
                match normal.iter().position(|&n| n == 0) {
                    None => (at(0) + at(1) + at(2)) / R::int(3),
                    Some(edge) => (at((edge + 1) % 3) + at((edge + 2) % 3)) / R::int(2),
                }
            }
        }
    }

    #[inline]
    fn u<C: Cell<R, D>>(&self, cell: &C) -> [R; 3] {
        let mut u = cell.velocity();
        if let Self::Pressure { axis, side } | Self::RegularizedPressure { axis, side } = *self {
            u[axis] = R::int(side.into())
                * (half_space::<R, D, C>(cell, axis, side) / cell.density() - R::one());
        }
        u
    }

    #[inline]
    fn stress<C: Cell<R, D>>(&self, cell: &C, rho: R, u: &[R; 3]) -> [R; 6] {
        match *self {
            Self::RegularizedVelocity { axis, side } | Self::RegularizedPressure { axis, side } => {
                regularized_stress::<R, D, C>(cell, axis, side, rho, u)
            }
            Self::Inner { normal } => {
                // populations entering from inside the solid are rebuilt by bounce-back of
                // their non-equilibrium part
                let u_sqr = norm_sqr::<R, D>(u);
                let pops: D::Pops<R> = D::pops(|i| {
                    let unknown = (0..D::D).all(|d| normal[d] == 0 || D::C[i][d] == -normal[d]);
                    if unknown {
                        let o = usize::from(D::OPPOSITE[i]);
                        cell.pop(o) - second_order::<R, D>(o, rho, u, u_sqr)
                            + second_order::<R, D>(i, rho, u, u_sqr)
                    } else {
                        cell.pop(i)
                    }
                });
                bulk_stress::<R, D>(|i| pops.as_ref()[i], rho, u)
            }
            _ => bulk_stress::<R, D>(|i| cell.pop(i), rho, u),
        }
    }
}
