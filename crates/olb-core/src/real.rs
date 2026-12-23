// SPDX-License-Identifier: GPL-3.0-or-later
//! The scalar traits.

use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Scalar of a traceable kernel.
///
/// The trait deliberately offers no ordering that yields `bool`: a kernel cannot branch
/// on data, it can only [`select`](Real::select). This is what makes tracing sound
/// (SPECS.md, decision D11).
pub trait Real:
    Copy
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Send
    + Sync
    + 'static
{
    /// Result of an elementwise comparison.
    type Mask: Copy;

    /// The value nearest to `num / den`. Exact for [`crate::Rational`].
    fn from_ratio(num: i64, den: i64) -> Self;
    /// `self < other`, elementwise.
    fn lt(self, other: Self) -> Self::Mask;
    /// `a` where the mask holds, `b` elsewhere. Both sides are evaluated.
    fn select(mask: Self::Mask, a: Self, b: Self) -> Self;

    /// `self * b + c`, with one rounding on SIMD hardware that has the instruction and with
    /// two everywhere else. Only kernels in fast mode use it.
    #[inline(always)]
    fn mul_add(self, b: Self, c: Self) -> Self {
        self * b + c
    }
    /// The integer `v`.
    #[inline(always)]
    fn int(v: i64) -> Self {
        Self::from_ratio(v, 1)
    }
    /// Zero.
    #[inline(always)]
    fn zero() -> Self {
        Self::int(0)
    }
    /// One.
    #[inline(always)]
    fn one() -> Self {
        Self::int(1)
    }
}

/// Scalars with a square root. [`crate::Rational`] is not one of them.
pub trait Sqrt: Real {
    /// Correctly rounded square root.
    fn sqrt(self) -> Self;
}

/// Floating-point scalars that a lattice can store.
pub trait Float: Sqrt + PartialOrd + Default {
    /// `"f32"` or `"f64"`.
    const NAME: &'static str;
    /// VTK type name.
    const VTK: &'static str;
    /// Distance between 1 and the next larger value.
    const EPSILON: Self;
    /// Size in bytes.
    const BYTES: usize;
    /// `self` to the power `e`. The last bit depends on the mathematics library of the
    /// system, unlike everything else here.
    fn powf(self, e: Self) -> Self;
    /// Nearest representable value.
    fn from_f64(v: f64) -> Self;
    /// Lossless widening.
    fn to_f64(self) -> f64;
    /// Append the little-endian bytes.
    fn write_le(self, out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + Self::BYTES, 0);
        self.put_le(&mut out[start..]);
    }
    /// Write the little-endian bytes to a slice of [`BYTES`](Self::BYTES) bytes.
    fn put_le(self, out: &mut [u8]);
    /// Read from little-endian bytes; `None` if `b` has the wrong length.
    fn read_le(b: &[u8]) -> Option<Self>;
}

macro_rules! float {
    ($t:ident, $vtk:literal) => {
        impl Real for $t {
            type Mask = bool;
            #[inline(always)]
            fn from_ratio(num: i64, den: i64) -> Self {
                num as $t / den as $t
            }
            #[inline(always)]
            fn lt(self, other: Self) -> bool {
                self < other
            }
            #[inline(always)]
            fn select(mask: bool, a: Self, b: Self) -> Self {
                if mask { a } else { b }
            }
        }
        impl Sqrt for $t {
            #[inline(always)]
            fn sqrt(self) -> Self {
                $t::sqrt(self)
            }
        }
        impl Float for $t {
            const NAME: &'static str = stringify!($t);
            const VTK: &'static str = $vtk;
            const EPSILON: Self = $t::EPSILON;
            const BYTES: usize = size_of::<$t>();
            fn powf(self, e: Self) -> Self {
                $t::powf(self, e)
            }
            #[inline(always)]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                f64::from(self)
            }
            #[inline(always)]
            fn put_le(self, out: &mut [u8]) {
                out.copy_from_slice(&self.to_le_bytes());
            }
            #[inline(always)]
            fn read_le(b: &[u8]) -> Option<Self> {
                b.try_into().ok().map($t::from_le_bytes)
            }
        }
    };
}
float!(f32, "Float32");
float!(f64, "Float64");
