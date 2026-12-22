// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact rational numbers for tests and compile-time assertions.

use crate::real::Real;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Exact fraction in lowest terms with a positive denominator.
///
/// Arithmetic panics on overflow instead of rounding: an exact test that silently lost
/// digits would be worthless. This type is meant for tests, not for simulations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    num: i128,
    den: i128,
}

const fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn ck(v: Option<i128>) -> i128 {
    match v {
        Some(v) => v,
        None => panic!("Rational overflow"),
    }
}

impl Rational {
    /// `num / den` reduced to lowest terms. Panics if `den` is zero.
    pub const fn new(num: i128, den: i128) -> Self {
        assert!(den != 0, "Rational with zero denominator");
        let g = gcd(num, den);
        let s = if den < 0 { -1 } else { 1 };
        Self {
            num: s * num / g,
            den: s * den / g,
        }
    }
    /// Numerator.
    pub const fn num(self) -> i128 {
        self.num
    }
    /// Denominator, always positive.
    pub const fn den(self) -> i128 {
        self.den
    }
    /// Sum, usable in constants.
    pub const fn plus(self, o: Self) -> Self {
        let g = gcd(self.den, o.den);
        let (l, r) = (o.den / g, self.den / g);
        Self::new(
            ck(ck(self.num.checked_mul(l)).checked_add(ck(o.num.checked_mul(r)))),
            ck(self.den.checked_mul(l)),
        )
    }
    /// Product, usable in constants.
    pub const fn times(self, o: Self) -> Self {
        // cross-reduce first to postpone overflow
        let (a, b) = (Self::new(self.num, o.den), Self::new(o.num, self.den));
        Self {
            num: ck(a.num.checked_mul(b.num)),
            den: ck(a.den.checked_mul(b.den)),
        }
    }
    /// Equality, usable in constants.
    pub const fn same(self, o: Self) -> bool {
        self.num == o.num && self.den == o.den
    }
}

impl Add for Rational {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        self.plus(o)
    }
}
impl Neg for Rational {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}
impl Sub for Rational {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self.plus(-o)
    }
}
impl Mul for Rational {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.times(o)
    }
}
impl Div for Rational {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        self.times(Self::new(o.den, o.num))
    }
}

impl Real for Rational {
    type Mask = bool;
    fn from_ratio(num: i64, den: i64) -> Self {
        Self::new(num.into(), den.into())
    }
    fn lt(self, o: Self) -> bool {
        (self - o).num < 0
    }
    fn select(mask: bool, a: Self, b: Self) -> Self {
        if mask { a } else { b }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_axioms_hold_on_a_grid() {
        let v: Vec<Rational> = (-4..=4)
            .flat_map(|n| (1..=5).map(move |d| Rational::new(n, d)))
            .collect();
        for &a in &v {
            assert_eq!(a - a, Rational::zero());
            for &b in &v {
                assert_eq!(a + b, b + a);
                if b.num() != 0 {
                    assert_eq!(a / b * b, a);
                }
                for &c in &v {
                    assert_eq!(a * (b + c), a * b + a * c);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn overflow_is_loud() {
        let big = Rational::new(i128::MAX / 2, 1);
        let _ = big * big;
    }
}
