// SPDX-License-Identifier: GPL-3.0-or-later
//! Forward mode: numbers with derivatives.

use olb_cell::{CellStatistic, LocalCell, Params};
use olb_core::{Float, Real, Sqrt};
use olb_descriptor::NavierStokes;
use olb_dynamics::{Bulk, Collision};
use olb_platform_simd::{Backend, BulkKernel, Rows};
use std::cmp::Ordering;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A value and its derivatives with respect to `N` parameters.
///
/// Comparisons look at the value only. At a branch the derivative is that of the side taken.
///
/// Upstream: ADf in src/utilities/aDiff.h @ 11b5b76e
#[derive(Clone, Copy, Debug)]
pub struct Dual<const N: usize> {
    /// The value.
    pub value: f64,
    /// Its derivatives.
    pub slope: [f64; N],
}

impl<const N: usize> Dual<N> {
    /// A number that depends on nothing.
    pub fn constant(value: f64) -> Self {
        Self {
            value,
            slope: [0.0; N],
        }
    }
    /// The parameter number `k` with this value.
    ///
    /// # Panics
    /// If `k` is not below `N`.
    pub fn parameter(value: f64, k: usize) -> Self {
        let mut x = Self::constant(value);
        x.slope[k] = 1.0;
        x
    }
    /// A function of this number, from its value and its derivative.
    fn map(self, value: f64, derivative: f64) -> Self {
        Self {
            value,
            slope: self.slope.map(|s| s * derivative),
        }
    }
    fn with(self, o: Self, value: f64, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            value,
            slope: std::array::from_fn(|k| f(self.slope[k], o.slope[k])),
        }
    }
}

impl<const N: usize> Default for Dual<N> {
    fn default() -> Self {
        Self::constant(0.0)
    }
}
impl<const N: usize> PartialEq for Dual<N> {
    fn eq(&self, o: &Self) -> bool {
        self.value == o.value
    }
}
impl<const N: usize> PartialOrd for Dual<N> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        self.value.partial_cmp(&o.value)
    }
}
impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        self.with(o, self.value + o.value, |a, b| a + b)
    }
}
impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self.with(o, self.value - o.value, |a, b| a - b)
    }
}
#[allow(clippy::suspicious_arithmetic_impl)] // the product and quotient rules
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.with(o, self.value * o.value, |a, b| a * o.value + self.value * b)
    }
}
#[allow(clippy::suspicious_arithmetic_impl)] // the product and quotient rules
impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let q = self.value / o.value;
        self.with(o, q, |a, b| (a - q * b) / o.value)
    }
}
impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.map(-self.value, -1.0)
    }
}
impl<const N: usize> Real for Dual<N> {
    type Mask = bool;
    fn from_ratio(num: i64, den: i64) -> Self {
        Self::constant(f64::from_ratio(num, den))
    }
    fn lt(self, o: Self) -> bool {
        self.value < o.value
    }
    fn select(mask: bool, a: Self, b: Self) -> Self {
        if mask { a } else { b }
    }
}
impl<const N: usize> Sqrt for Dual<N> {
    fn sqrt(self) -> Self {
        let root = self.value.sqrt();
        // at zero the square root has no derivative; for the norms of the turbulence models,
        // which are the only ones that get there, zero is the right choice
        self.map(root, if root > 0.0 { 0.5 / root } else { 0.0 })
    }
}
impl<const N: usize> Float for Dual<N> {
    const NAME: &'static str = "dual";
    /// The value; the derivatives are lost in an image.
    const VTK: &'static str = "Float64";
    const EPSILON: Self = Self {
        value: f64::EPSILON,
        slope: [0.0; N],
    };
    const BYTES: usize = 8 * (N + 1);
    fn powf(self, e: Self) -> Self {
        let value = self.value.powf(e.value);
        let base = if self.value > 0.0 {
            e.value * self.value.powf(e.value - 1.0)
        } else {
            0.0
        };
        let exponent = if self.value > 0.0 {
            value * self.value.ln()
        } else {
            0.0
        };
        self.with(e, value, |a, b| a * base + b * exponent)
    }
    fn from_f64(v: f64) -> Self {
        Self::constant(v)
    }
    fn to_f64(self) -> f64 {
        self.value
    }
    fn put_le(self, out: &mut [u8]) {
        let values = std::iter::once(self.value).chain(self.slope);
        let (places, _) = out.as_chunks_mut::<{ f64::BYTES }>();
        let pairs = places.iter_mut().zip(values);
        pairs.for_each(|(place, v)| v.put_le(place));
    }
    fn read_le(b: &[u8]) -> Option<Self> {
        if b.len() != Self::BYTES {
            return None;
        }
        let at = |k: usize| f64::read_le(&b[8 * k..8 * k + 8]);
        let mut x = Self::constant(at(0)?);
        for k in 0..N {
            x.slope[k] = at(k + 1)?;
        }
        Some(x)
    }
}

struct Plain<K>(PhantomData<K>);

/// The kernel of a collision model as it is written, for any scalar. Slow: for scalars that
/// have no generated kernels, such as [`Dual`].
pub fn plain<K, R, D>(_: K) -> Box<dyn BulkKernel<R, D>>
where
    R: Float,
    D: NavierStokes,
    K: Collision<R>,
{
    Box::new(Plain::<K>(PhantomData))
}

impl<R: Float, D: NavierStokes, K: Collision<R>> BulkKernel<R, D> for Plain<K> {
    fn needs_average_rho(&self) -> bool {
        K::AVERAGE_RHO
    }
    fn collide(&self, _: Backend, rows: Rows<'_, '_, R>, params: &Params<R>) {
        let [rho, u_sqr] = rows.statistic;
        for k in 0..rows.pops.first().map_or(0, |r| r.len()) {
            let mut cell = LocalCell::<R, D>::new(D::pops(|i| rows.pops[i][k]));
            cell.force = rows.force.map(|f| f.get(k).copied().unwrap_or(R::zero()));
            // a turbulence model changes it
            let mut p = *params;
            let stat: CellStatistic<R> = K::collide::<D, _, _>(Bulk, &mut cell, &mut p);
            for (row, &v) in rows.pops.iter_mut().zip(cell.pops.as_ref()) {
                row[k] = v;
            }
            if !rho.is_empty() {
                rho[k] = stat.rho.to_f64();
                u_sqr[k] = stat.u_sqr.to_f64();
            }
        }
    }
    fn rho_u(&self, cell: &LocalCell<R, D>) -> (R, [R; 3]) {
        K::rho_u::<D, _, _>(Bulk, cell)
    }
    fn stress(&self, cell: &LocalCell<R, D>) -> [R; 6] {
        K::stress::<D, _, _>(Bulk, cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_operation_has_its_derivative() {
        type D = Dual<2>;
        let f = |x: D, y: D| {
            let a = (x * y + D::int(3)).sqrt() / (x - y * y);
            D::select(x.lt(y), a.powf(D::from_f64(1.5)), -a * x.powf(y))
        };
        for (x, y) in [(2.0, 0.7), (4.0, 1.5), (0.5, 0.6)] {
            let got = f(D::parameter(x, 0), D::parameter(y, 1));
            let at = |x, y| f(D::constant(x), D::constant(y)).value;
            let h = 1e-6;
            let slope = [
                (at(x + h, y) - at(x - h, y)) / (2.0 * h),
                (at(x, y + h) - at(x, y - h)) / (2.0 * h),
            ];
            for k in 0..2 {
                let off = (got.slope[k] - slope[k]).abs();
                assert!(off < 1e-7 * (1.0 + slope[k].abs()), "{x} {y} {k}: {off:e}");
            }
        }
        let zero = D::parameter(0.0, 0).sqrt();
        assert_eq!((zero.value, zero.slope), (0.0, [0.0; 2]));
    }

    #[test]
    fn bytes_there_and_back() {
        let x = Dual::<3> {
            value: 1.5,
            slope: [0.1, -2.0, 1e-300],
        };
        let mut bytes = Vec::new();
        x.write_le(&mut bytes);
        assert_eq!(bytes.len(), Dual::<3>::BYTES);
        let y = Dual::<3>::read_le(&bytes).unwrap();
        assert_eq!((x.value, x.slope), (y.value, y.slope));
        assert!(Dual::<3>::read_le(&bytes[1..]).is_none());
    }
}
