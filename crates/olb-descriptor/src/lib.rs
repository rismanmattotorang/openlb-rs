// SPDX-License-Identifier: GPL-3.0-or-later
// Velocity sets and weights from OpenLB:
//   Copyright (C) 2006-2018 Jonas Latt, Mathias J. Krause, Adrian Kummerlaender
//! Lattice velocity sets and weights as exact compile-time tables.
//!
//! The tables are identical to OpenLB, including the order of the populations.
//! Every descriptor is checked when the crate is compiled: unit weight sum, opposite
//! directions, half-split ordering and moment isotropy in exact integer arithmetic. A wrong table entry is a
//! compile error (SPECS.md, decision D1).
//!
//! Upstream: src/descriptor/definition/common.h @ 11b5b76e
#![forbid(unsafe_code)]

use olb_core::{Rational, Real};

mod check;

/// A lattice: velocity set, weights and speed of sound.
pub trait Descriptor: Copy + Send + Sync + 'static {
    /// Spatial dimension.
    const D: usize;
    /// Number of populations.
    const Q: usize;
    /// Name as used in case files and golden data.
    const NAME: &'static str;
    /// Velocities; the third component is zero in two dimensions.
    const C: &'static [[i8; 3]];
    /// Exact weights as (numerator, denominator).
    const W: &'static [(i64, i64)];
    /// Index of the opposite velocity.
    const OPPOSITE: &'static [u8];
    /// Squared speed of sound.
    const CS2: Rational;
    /// Highest order up to which the discrete moments equal the Maxwellian ones.
    const ISOTROPY: u32;
    /// Independent components of a symmetric tensor.
    const PI: usize = Self::D * (Self::D + 1) / 2;

    /// One value per population: `[R; Q]`.
    type Pops<R: Real>: Copy + AsRef<[R]> + AsMut<[R]> + Send + Sync;

    /// Build a population array from a function of the index.
    fn pops<R: Real>(f: impl FnMut(usize) -> R) -> Self::Pops<R>;

    /// Velocity component as a scalar.
    #[inline(always)]
    fn c<R: Real>(i: usize, d: usize) -> R {
        R::int(i64::from(Self::C[i][d]))
    }
    /// Weight as a scalar.
    #[inline(always)]
    fn t<R: Real>(i: usize) -> R {
        R::from_ratio(Self::W[i].0, Self::W[i].1)
    }
    /// `1 / cs²`, evaluated as denominator over numerator like OpenLB does.
    #[inline(always)]
    fn inv_cs2<R: Real>() -> R {
        R::from_ratio(Self::CS2.den() as i64, Self::CS2.num() as i64)
    }
    /// Index of the velocity `c`, if the lattice has it.
    fn find(c: [i8; 3]) -> Option<usize> {
        Self::C.iter().position(|&v| v == c)
    }
}

/// Marker: lattices with enough isotropy for the Navier-Stokes equations.
///
/// Fluid collision operators are only offered on these lattices, so running a fluid model
/// on an advection-diffusion lattice does not compile.
pub trait NavierStokes: Descriptor {}

macro_rules! descriptor {
    ($name:ident, $text:literal, $d:literal, $q:literal, cs2 $n:literal / $m:literal, isotropy $iso:literal,
     $c:expr, $opp:expr, $w:expr) => {
        #[doc = concat!("The ", $text, " lattice.")]
        #[derive(Clone, Copy, Debug)]
        pub struct $name;
        impl Descriptor for $name {
            const D: usize = $d;
            const Q: usize = $q;
            const NAME: &'static str = $text;
            const C: &'static [[i8; 3]] = &$c;
            const W: &'static [(i64, i64)] = &$w;
            const OPPOSITE: &'static [u8] = &$opp;
            const CS2: Rational = Rational::new($n, $m);
            const ISOTROPY: u32 = $iso;
            type Pops<R: Real> = [R; $q];
            #[inline(always)]
            fn pops<R: Real>(f: impl FnMut(usize) -> R) -> [R; $q] {
                std::array::from_fn(f)
            }
        }
        const _: () = check::descriptor(
            $d,
            $q,
            $name::C,
            $name::W,
            $name::OPPOSITE,
            $name::CS2,
            $name::ISOTROPY,
        );
    };
}

descriptor!(D2Q5, "d2q5", 2, 5, cs2 1 / 3, isotropy 3,
    [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0], [0, 1, 0]],
    [0, 3, 4, 1, 2],
    [(1, 3), (1, 6), (1, 6), (1, 6), (1, 6)]);
descriptor!(D2Q9, "d2q9", 2, 9, cs2 1 / 3, isotropy 5,
    [[0, 0, 0], [-1, 1, 0], [-1, 0, 0], [-1, -1, 0], [0, -1, 0], [1, -1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    [0, 5, 6, 7, 8, 1, 2, 3, 4],
    [(4, 9), (1, 36), (1, 9), (1, 36), (1, 9), (1, 36), (1, 9), (1, 36), (1, 9)]);
descriptor!(D3Q7, "d3q7", 3, 7, cs2 1 / 4, isotropy 3,
    [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [0, 4, 5, 6, 1, 2, 3],
    [(1, 4), (1, 8), (1, 8), (1, 8), (1, 8), (1, 8), (1, 8)]);
descriptor!(D3Q13, "d3q13", 3, 13, cs2 1 / 3, isotropy 3,
    [[0, 0, 0], [-1, -1, 0], [-1, 1, 0], [-1, 0, -1], [-1, 0, 1], [0, -1, -1], [0, -1, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]],
    [0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6],
    [(1, 2), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24), (1, 24)]);
descriptor!(D3Q15, "d3q15", 3, 15, cs2 1 / 3, isotropy 5,
    [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]],
    [0, 8, 9, 10, 11, 12, 13, 14, 1, 2, 3, 4, 5, 6, 7],
    [(2, 9), (1, 9), (1, 9), (1, 9), (1, 72), (1, 72), (1, 72), (1, 72), (1, 9), (1, 9), (1, 9), (1, 72), (1, 72), (1, 72), (1, 72)]);
descriptor!(D3Q19, "d3q19", 3, 19, cs2 1 / 3, isotropy 5,
    [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, -1, 0], [-1, 1, 0], [-1, 0, -1], [-1, 0, 1], [0, -1, -1], [0, -1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]],
    [0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [(1, 3), (1, 18), (1, 18), (1, 18), (1, 36), (1, 36), (1, 36), (1, 36), (1, 36), (1, 36), (1, 18), (1, 18), (1, 18), (1, 36), (1, 36), (1, 36), (1, 36), (1, 36), (1, 36)]);
descriptor!(D3Q27, "d3q27", 3, 27, cs2 1 / 3, isotropy 5,
    [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, -1, 0], [-1, 1, 0], [-1, 0, -1], [-1, 0, 1], [0, -1, -1], [0, -1, 1], [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]],
    [0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    [(8, 27), (2, 27), (2, 27), (2, 27), (1, 54), (1, 54), (1, 54), (1, 54), (1, 54), (1, 54), (1, 216), (1, 216), (1, 216), (1, 216), (2, 27), (2, 27), (2, 27), (1, 54), (1, 54), (1, 54), (1, 54), (1, 54), (1, 54), (1, 216), (1, 216), (1, 216), (1, 216)]);

impl NavierStokes for D2Q9 {}
impl NavierStokes for D3Q15 {}
impl NavierStokes for D3Q19 {}
impl NavierStokes for D3Q27 {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_weight_is_detected() {
        let mut w = D2Q9::W.to_vec();
        w[1] = (1, 35);
        assert!(!check::isotropic(2, D2Q9::C, &w, D2Q9::CS2, 5));
        assert!(check::isotropic(2, D2Q9::C, D2Q9::W, D2Q9::CS2, 5));
    }

    #[test]
    fn find_inverts_the_table() {
        for (i, &c) in D3Q19::C.iter().enumerate() {
            assert_eq!(D3Q19::find(c), Some(i));
        }
        assert_eq!(D3Q19::find([1, 1, 1]), None);
    }
}
