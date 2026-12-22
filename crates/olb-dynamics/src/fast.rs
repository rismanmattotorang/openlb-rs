// SPDX-License-Identifier: GPL-3.0-or-later
//! Bulk collisions written for few operations.
//!
//! Every function here equals its counterpart in [`crate::collision`] in exact arithmetic;
//! `tests/properties.rs` proves that with fractions. The rounding differs, so results agree
//! within tolerance class T1′ and not bitwise.
//!
//! Three ideas remove the work. Opposite directions share the even part of the equilibrium
//! and differ in the sign of the odd part. The momentum `m = ρu` replaces the velocity, which
//! leaves a single division. A body force enters through the vectors that are contracted with
//! the lattice velocity, not as a separate term per population:
//!
//! ```text
//! f'(±c) = relaxed f(±c) + t · (base + (c·m)(c·z) ± c·w)
//! ```

use olb_cell::{Cell, CellStatistic, Params};
use olb_core::{Real, Sqrt};
use olb_descriptor::Descriptor;

type Vector<R> = [R; 3];

#[inline(always)]
fn dot<R: Real, D: Descriptor>(a: &Vector<R>, b: &Vector<R>) -> R {
    (1..D::D).fold(a[0] * b[0], |s, d| s + a[d] * b[d])
}
#[inline(always)]
fn along<R: Real, D: Descriptor>(i: usize, v: &Vector<R>) -> R {
    (0..D::D).fold(R::zero(), |s, d| s + D::c::<R>(i, d) * v[d])
}
#[inline(always)]
fn combine<R: Real, D: Descriptor>(a: R, x: &Vector<R>, b: R, y: &Vector<R>) -> Vector<R> {
    std::array::from_fn(|d| {
        if d < D::D {
            a * x[d] + b * y[d]
        } else {
            R::zero()
        }
    })
}
#[inline(always)]
fn scaled<R: Real, D: Descriptor>(a: R, x: &Vector<R>) -> Vector<R> {
    std::array::from_fn(|d| if d < D::D { a * x[d] } else { R::zero() })
}
#[inline(always)]
fn half<R: Real>() -> R {
    R::from_ratio(1, 2)
}

/// A cell in terms of pairs of opposite directions. Pair `k` in `1..=Q/2` consists of the
/// populations `k` and `k + Q/2`; its direction is that of the second one.
struct Pairs<R: Real, D: Descriptor> {
    f: D::Pops<R>,
    sum: D::Pops<R>,
    diff: D::Pops<R>,
    /// Density minus one.
    delta: R,
    rho: R,
    /// First moment of the populations.
    j: Vector<R>,
}

impl<R: Real, D: Descriptor> Pairs<R, D> {
    const H: usize = D::Q / 2;

    #[inline(always)]
    fn new<C: Cell<R, D>>(cell: &C) -> Self {
        let f: D::Pops<R> = D::pops(|i| cell.pop(i));
        let pair = |k: usize| (f.as_ref()[k], f.as_ref()[k + Self::H]);
        let is_pair = |k: usize| (1..=Self::H).contains(&k);
        let sum: D::Pops<R> = D::pops(|k| {
            if is_pair(k) {
                pair(k).1 + pair(k).0
            } else {
                R::zero()
            }
        });
        let diff: D::Pops<R> = D::pops(|k| {
            if is_pair(k) {
                pair(k).1 - pair(k).0
            } else {
                R::zero()
            }
        });
        let delta = (1..=Self::H).fold(f.as_ref()[0], |s, k| s + sum.as_ref()[k]);
        let j = std::array::from_fn(|d| {
            (1..=Self::H).fold(R::zero(), |s, k| {
                s + D::c::<R>(k + Self::H, d) * diff.as_ref()[k]
            })
        });
        Self {
            f,
            sum,
            diff,
            delta,
            rho: R::one() + delta,
            j,
        }
    }

    /// Second moment of the non-equilibrium part, `xx, xy, (xz), yy, (yz, zz)`. `r` is the
    /// inverse density.
    #[inline(always)]
    fn stress(&self, r: R, force: Option<&Vector<R>>) -> [R; 6] {
        let mut pi = [R::zero(); 6];
        let pressure = self.delta / D::inv_cs2::<R>();
        let mut n = 0;
        for a in 0..D::D {
            for b in a..D::D {
                let mut s = R::zero();
                for k in 1..=Self::H {
                    let cc = i64::from(D::C[k][a]) * i64::from(D::C[k][b]);
                    s = s + R::int(cc) * self.sum.as_ref()[k];
                }
                s = s - r * self.j[a] * self.j[b];
                if a == b {
                    s = s - pressure;
                }
                if let Some(f) = force {
                    s = s + half::<R>() * (f[a] * self.j[b] + self.j[a] * f[b]);
                }
                pi[n] = s;
                n += 1;
            }
        }
        pi
    }

    /// Write `relaxed + t · (base + quadratic(c) ± odd(c))`.
    #[inline(always)]
    fn write<C: Cell<R, D>>(
        &self,
        cell: &mut C,
        relaxed: impl Fn(&Self, usize) -> (R, R),
        rest: R,
        base: R,
        quadratic: impl Fn(usize) -> R,
        w: &Vector<R>,
    ) {
        cell.set_pop(0, rest + D::t::<R>(0) * base);
        for k in 1..=Self::H {
            let i = k + Self::H;
            let t = D::t::<R>(k);
            let even = t * base + t * quadratic(i);
            let odd = along::<R, D>(i, w) * t;
            let (minus, plus) = relaxed(self, k);
            cell.set_pop(k, (minus + even) - odd);
            cell.set_pop(i, (plus + even) + odd);
        }
    }

    /// `(1 − ω) f`, the relaxed populations of BGK.
    #[inline(always)]
    fn bgk(keep: R) -> impl Fn(&Self, usize) -> (R, R) {
        move |s, k| (keep * s.f.as_ref()[k], keep * s.f.as_ref()[k + Self::H])
    }

    /// Relaxed populations of TRT: each parity with its own frequency.
    #[inline(always)]
    fn trt(even: R, odd: R) -> impl Fn(&Self, usize) -> (R, R) {
        let (even, odd) = (half::<R>() * even, half::<R>() * odd);
        move |s, k| {
            let f = s.f.as_ref();
            let (e, o) = (even * s.sum.as_ref()[k], odd * s.diff.as_ref()[k]);
            ((f[k] - e) + o, (f[k + Self::H] - e) - o)
        }
    }

    #[inline(always)]
    fn statistic(&self, r: R, m_sqr: R) -> CellStatistic<R> {
        CellStatistic {
            rho: self.rho,
            u_sqr: m_sqr * r * r,
        }
    }

    /// Unforced relaxation towards equilibrium with frequency `even` and `odd`.
    #[inline(always)]
    fn relax<C: Cell<R, D>>(
        &self,
        cell: &mut C,
        relaxed: impl Fn(&Self, usize) -> (R, R),
        keep: R,
        r: R,
        (even, odd, shift): (R, R, R),
    ) -> CellStatistic<R> {
        let inv = D::inv_cs2::<R>();
        let m_sqr = dot::<R, D>(&self.j, &self.j);
        let base = even * (self.delta - half::<R>() * inv * (r * m_sqr)) + shift;
        let k = even * r * (half::<R>() * inv * inv);
        let quadratic = |i| {
            let cm = along::<R, D>(i, &self.j);
            k * (cm * cm)
        };
        let w = scaled::<R, D>(inv * odd, &self.j);
        let rest = keep * self.f.as_ref()[0];
        self.write(cell, relaxed, rest, base, quadratic, &w);
        self.statistic(r, m_sqr)
    }

    /// Relaxation with a body force; `source` is the frequency that scales the odd part of
    /// the force term.
    #[inline(always)]
    fn relax_forced<C: Cell<R, D>>(
        &self,
        cell: &mut C,
        relaxed: impl Fn(&Self, usize) -> (R, R),
        r: R,
        (even, odd, source): (R, R, R),
    ) -> CellStatistic<R> {
        let inv = D::inv_cs2::<R>();
        let force = cell.force();
        let m = combine::<R, D>(R::one(), &self.j, half::<R>() * self.rho, &force);
        let m_sqr = dot::<R, D>(&m, &m);
        let scale = R::one() - half::<R>() * even;
        let base = even * (self.delta - half::<R>() * inv * (r * m_sqr))
            - inv * scale * dot::<R, D>(&m, &force);
        let z = combine::<R, D>(
            even * r * (half::<R>() * inv * inv),
            &m,
            inv * inv * scale,
            &force,
        );
        let quadratic = |i| along::<R, D>(i, &m) * along::<R, D>(i, &z);
        let w = combine::<R, D>(
            inv * odd,
            &m,
            inv * (self.rho * (R::one() - half::<R>() * source)),
            &force,
        );
        let rest = self.f.as_ref()[0] * (R::one() - even);
        self.write(cell, relaxed, rest, base, quadratic, &w);
        self.statistic(r, m_sqr)
    }
}

/// Counterpart of [`crate::Bgk`].
#[inline(always)]
pub fn bgk<R: Real, D: Descriptor, C: Cell<R, D>>(cell: &mut C, omega: R) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let (r, keep) = (R::one() / s.rho, R::one() - omega);
    s.relax(cell, Pairs::bgk(keep), keep, r, (omega, omega, R::zero()))
}

/// Counterpart of [`crate::ConstRhoBgk`].
#[inline(always)]
pub fn const_rho_bgk<R: Real, D: Descriptor, C: Cell<R, D>>(
    cell: &mut C,
    p: &Params<R>,
) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let (r, keep) = (R::one() / s.rho, R::one() - p.omega);
    let missing = R::one() - p.average_rho;
    let shift = missing * r;
    let gain = p.omega + shift;
    let stat = s.relax(cell, Pairs::bgk(keep), keep, r, (gain, gain, shift));
    CellStatistic {
        rho: stat.rho + missing,
        u_sqr: stat.u_sqr,
    }
}

/// Counterpart of [`crate::Trt`].
#[inline(always)]
pub fn trt<R: Real, D: Descriptor, C: Cell<R, D>>(
    cell: &mut C,
    even: R,
    odd: R,
) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let r = R::one() / s.rho;
    let keep = R::one() - even;
    s.relax(cell, Pairs::trt(even, odd), keep, r, (even, odd, R::zero()))
}

/// Counterpart of [`crate::Rlb`].
#[inline(always)]
pub fn rlb<R: Real, D: Descriptor, C: Cell<R, D>>(cell: &mut C, omega: R) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let r = R::one() / s.rho;
    let inv = D::inv_cs2::<R>();
    let m_sqr = dot::<R, D>(&s.j, &s.j);
    // c·(m m r + (1 − ω) π)·c with the trace removed; both tensors share their prefactor
    let keep = R::one() - omega;
    let pi = s.stress(r, None);
    let scale = half::<R>() * inv * inv;
    let mut tensor = [R::zero(); 6];
    let mut trace = R::zero();
    let mut n = 0;
    for a in 0..D::D {
        for b in a..D::D {
            tensor[n] = scale * (keep * pi[n] + r * s.j[a] * s.j[b]);
            if a == b {
                trace = trace + tensor[n];
            } else {
                tensor[n] = R::int(2) * tensor[n];
            }
            n += 1;
        }
    }
    let base = s.delta - trace / inv;
    let quadratic = |i: usize| {
        let (mut even, mut n) = (R::zero(), 0);
        for a in 0..D::D {
            for b in a..D::D {
                let cc = i64::from(D::C[i][a]) * i64::from(D::C[i][b]);
                even = even + R::int(cc) * tensor[n];
                n += 1;
            }
        }
        even
    };
    let w = scaled::<R, D>(inv, &s.j);
    let zero = |_: &Pairs<R, D>, _| (R::zero(), R::zero());
    s.write(cell, zero, R::zero(), base, quadratic, &w);
    s.statistic(r, m_sqr)
}

/// Relaxation frequency with the Smagorinsky eddy viscosity.
#[inline(always)]
fn effective_omega<R: Sqrt, D: Descriptor>(p: &Params<R>, r: R, pi: &[R; 6]) -> R {
    let two = R::int(2);
    let (mut diagonal, mut mixed) = (R::zero(), R::zero());
    let mut n = 0;
    for a in 0..D::D {
        for b in a..D::D {
            if a == b {
                diagonal = diagonal + pi[n] * pi[n];
            } else {
                mixed = mixed + pi[n] * pi[n];
            }
            n += 1;
        }
    }
    let inv = D::inv_cs2::<R>();
    let factor = p.smagorinsky * p.smagorinsky * (inv * inv * two * two.sqrt());
    let tau = R::one() / p.omega;
    two / (tau + (tau * tau + factor * r * (diagonal + two * mixed).sqrt()).sqrt())
}

/// Counterpart of [`crate::SmagorinskyBgk`].
#[inline(always)]
pub fn smagorinsky_bgk<R: Sqrt, D: Descriptor, C: Cell<R, D>>(
    cell: &mut C,
    p: &Params<R>,
) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let r = R::one() / s.rho;
    let omega = effective_omega::<R, D>(p, r, &s.stress(r, None));
    let keep = R::one() - omega;
    s.relax(cell, Pairs::bgk(keep), keep, r, (omega, omega, R::zero()))
}

/// Counterpart of [`crate::Guo`] around BGK.
#[inline(always)]
pub fn forced_bgk<R: Real, D: Descriptor, C: Cell<R, D>>(
    cell: &mut C,
    omega: R,
) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let r = R::one() / s.rho;
    s.relax_forced(cell, Pairs::bgk(R::one() - omega), r, (omega, omega, omega))
}

/// Counterpart of [`crate::Guo`] around [`crate::SmagorinskyBgk`].
#[inline(always)]
pub fn smagorinsky_forced_bgk<R: Sqrt, D: Descriptor, C: Cell<R, D>>(
    cell: &mut C,
    p: &Params<R>,
) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let r = R::one() / s.rho;
    let omega = effective_omega::<R, D>(p, r, &s.stress(r, Some(&cell.force())));
    s.relax_forced(cell, Pairs::bgk(R::one() - omega), r, (omega, omega, omega))
}

/// Counterpart of [`crate::ForcedTrt`] with `source = odd`, and of [`crate::Guo`] around
/// [`crate::Trt`] with `source = even`.
#[inline(always)]
pub fn forced_trt<R: Real, D: Descriptor, C: Cell<R, D>>(
    cell: &mut C,
    even: R,
    odd: R,
    source: R,
) -> CellStatistic<R> {
    let s = Pairs::<R, D>::new(cell);
    let r = R::one() / s.rho;
    s.relax_forced(cell, Pairs::trt(even, odd), r, (even, odd, source))
}
