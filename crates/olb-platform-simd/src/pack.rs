// SPDX-License-Identifier: GPL-3.0-or-later
// The operations follow OpenLB's src/core/platform/cpu/simd/{256,512}.h:
//   Copyright (C) 2021 Adrian Kummerlaender
//! SIMD registers as scalars.
//!
//! The register types are private to this crate. A value of such a type exists only while
//! code runs below the `#[target_feature]` function of its instruction set in `lib.rs`,
//! which is entered after run-time detection. That is the invariant behind every `unsafe`
//! block in this file.

use olb_core::{Float, Real, Sqrt};

/// A register of [`LANES`](Self::LANES) scalars of type `R`.
pub(crate) trait Pack<R: Float>: Sqrt {
    const LANES: usize;
    fn splat(v: R) -> Self;
    /// # Safety
    /// `p` must be valid for reading `LANES` scalars.
    unsafe fn load(p: *const R) -> Self;
    /// # Safety
    /// `p` must be valid for writing `LANES` scalars.
    unsafe fn store(self, p: *mut R);
}

/// One scalar: the portable fallback.
impl<R: Float> Pack<R> for R {
    const LANES: usize = 1;
    #[inline(always)]
    fn splat(v: R) -> Self {
        v
    }
    #[inline(always)]
    unsafe fn load(p: *const R) -> Self {
        // SAFETY: guaranteed by the caller
        unsafe { p.read() }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut R) {
        // SAFETY: guaranteed by the caller
        unsafe { p.write(self) }
    }
}

/// Define a register type. The operations are the instruction set's intrinsics.
macro_rules! pack {
    ($name:ident: $lanes:literal x $r:ident in $raw:ty, mask $mask:ty,
     load $load:ident, store $store:ident, splat $splat:ident,
     $add:ident, $sub:ident, $mul:ident, $div:ident, $sqrt:ident,
     neg $neg:expr, lt $lt:expr, select $select:expr, fma $fma:expr) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct $name($raw);
        pack!(@binary $name, Add, add, $add);
        pack!(@binary $name, Sub, sub, $sub);
        pack!(@binary $name, Mul, mul, $mul);
        pack!(@binary $name, Div, div, $div);
        impl std::ops::Neg for $name {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                // SAFETY: the instruction set was detected (module invariant)
                Self(unsafe { $neg(self.0) })
            }
        }
        impl Real for $name {
            type Mask = $mask;
            #[inline(always)]
            fn from_ratio(num: i64, den: i64) -> Self {
                Self::splat($r::from_ratio(num, den))
            }
            #[inline(always)]
            fn lt(self, o: Self) -> $mask {
                // SAFETY: the instruction set was detected (module invariant)
                unsafe { $lt(self.0, o.0) }
            }
            #[inline(always)]
            fn select(m: $mask, a: Self, b: Self) -> Self {
                // SAFETY: the instruction set was detected (module invariant)
                Self(unsafe { $select(m, a.0, b.0) })
            }
            #[inline(always)]
            fn mul_add(self, b: Self, c: Self) -> Self {
                // SAFETY: the instruction set was detected (module invariant)
                Self(unsafe { $fma(self.0, b.0, c.0) })
            }
        }
        impl Sqrt for $name {
            #[inline(always)]
            fn sqrt(self) -> Self {
                // SAFETY: the instruction set was detected (module invariant)
                Self(unsafe { $sqrt(self.0) })
            }
        }
        impl Pack<$r> for $name {
            const LANES: usize = $lanes;
            #[inline(always)]
            fn splat(v: $r) -> Self {
                // SAFETY: the instruction set was detected (module invariant)
                Self(unsafe { $splat(v) })
            }
            #[inline(always)]
            unsafe fn load(p: *const $r) -> Self {
                // SAFETY: detected instruction set; `p` is valid as promised by the caller
                Self(unsafe { $load(p) })
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut $r) {
                // SAFETY: detected instruction set; `p` is valid as promised by the caller
                unsafe { $store(p, self.0) }
            }
        }
    };
    (@binary $name:ident, $trait:ident, $method:ident, $f:ident) => {
        impl std::ops::$trait for $name {
            type Output = Self;
            #[inline(always)]
            fn $method(self, o: Self) -> Self {
                // SAFETY: the instruction set was detected (module invariant)
                Self(unsafe { $f(self.0, o.0) })
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    pack!(F64x4: 4 x f64 in __m256d, mask __m256d,
        load _mm256_loadu_pd, store _mm256_storeu_pd, splat _mm256_set1_pd,
        _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_div_pd, _mm256_sqrt_pd,
        neg |a| _mm256_xor_pd(a, _mm256_set1_pd(-0.0)),
        lt |a, b| _mm256_cmp_pd::<_CMP_LT_OQ>(a, b),
        select |m, a, b| _mm256_blendv_pd(b, a, m),
        fma |a, b, c| _mm256_fmadd_pd(a, b, c));
    pack!(F32x8: 8 x f32 in __m256, mask __m256,
        load _mm256_loadu_ps, store _mm256_storeu_ps, splat _mm256_set1_ps,
        _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_div_ps, _mm256_sqrt_ps,
        neg |a| _mm256_xor_ps(a, _mm256_set1_ps(-0.0)),
        lt |a, b| _mm256_cmp_ps::<_CMP_LT_OQ>(a, b),
        select |m, a, b| _mm256_blendv_ps(b, a, m),
        fma |a, b, c| _mm256_fmadd_ps(a, b, c));
    // negation goes through integers: the floating-point XOR needs AVX-512DQ
    pack!(F64x8: 8 x f64 in __m512d, mask __mmask8,
        load _mm512_loadu_pd, store _mm512_storeu_pd, splat _mm512_set1_pd,
        _mm512_add_pd, _mm512_sub_pd, _mm512_mul_pd, _mm512_div_pd, _mm512_sqrt_pd,
        neg |a| _mm512_castsi512_pd(_mm512_xor_si512(
            _mm512_castpd_si512(a), _mm512_set1_epi64(i64::MIN))),
        lt |a, b| _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b),
        select |m, a, b| _mm512_mask_blend_pd(m, b, a),
        fma |a, b, c| _mm512_fmadd_pd(a, b, c));
    pack!(F32x16: 16 x f32 in __m512, mask __mmask16,
        load _mm512_loadu_ps, store _mm512_storeu_ps, splat _mm512_set1_ps,
        _mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps, _mm512_div_ps, _mm512_sqrt_ps,
        neg |a| _mm512_castsi512_ps(_mm512_xor_si512(
            _mm512_castps_si512(a), _mm512_set1_epi32(i32::MIN))),
        lt |a, b| _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, b),
        select |m, a, b| _mm512_mask_blend_ps(m, b, a),
        fma |a, b, c| _mm512_fmadd_ps(a, b, c));
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod arm {
    use super::*;
    use std::arch::aarch64::*;

    pack!(F64x2: 2 x f64 in float64x2_t, mask uint64x2_t,
        load vld1q_f64, store vst1q_f64, splat vdupq_n_f64,
        vaddq_f64, vsubq_f64, vmulq_f64, vdivq_f64, vsqrtq_f64,
        neg |a| vnegq_f64(a),
        lt |a, b| vcltq_f64(a, b),
        select |m, a, b| vbslq_f64(m, a, b),
        fma |a, b, c| vfmaq_f64(c, a, b));
    pack!(F32x4: 4 x f32 in float32x4_t, mask uint32x4_t,
        load vld1q_f32, store vst1q_f32, splat vdupq_n_f32,
        vaddq_f32, vsubq_f32, vmulq_f32, vdivq_f32, vsqrtq_f32,
        neg |a| vnegq_f32(a),
        lt |a, b| vcltq_f32(a, b),
        select |m, a, b| vbslq_f32(m, a, b),
        fma |a, b, c| vfmaq_f32(c, a, b));
}
