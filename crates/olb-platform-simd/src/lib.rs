// SPDX-License-Identifier: GPL-3.0-or-later
//! Runs collision kernels over rows of cells with the widest registers of the machine.
//!
//! Exact kernels give the same bits at every [`Level`]: they use only operations that
//! IEEE 754 rounds correctly, and never a fused multiply-add. Fast kernels fuse where the
//! hardware can, so their last bits depend on the level but not on the position of a cell
//! in its row.

mod bulk;
mod pack;

pub use bulk::{
    BulkKernel, BulkKernels, GeneralisedNewtonian, Homogenised, Model, OrderParameter, ShanChenBgk,
    one_by_one, vectorised,
};

use olb_cell::Params;
use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_kernels::Kernels;
use pack::Pack;

/// An instruction set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// One cell at a time, on any machine.
    Scalar,
    /// 256-bit registers with fused multiply-add.
    Avx2,
    /// 512-bit registers.
    Avx512,
    /// 128-bit registers of 64-bit ARM.
    Neon,
}

impl Level {
    /// All levels.
    pub const ALL: [Self; 4] = [Self::Scalar, Self::Avx2, Self::Avx512, Self::Neon];

    /// Can this machine run the level?
    pub fn available(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => std::arch::is_x86_feature_detected!("avx512f"),
            #[cfg(target_arch = "aarch64")]
            Self::Neon => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
    /// The widest level of this machine.
    pub fn best() -> Self {
        let widest = [Self::Avx512, Self::Avx2, Self::Neon];
        widest
            .into_iter()
            .find(|l| l.available())
            .unwrap_or(Self::Scalar)
    }
    /// This level if the machine has it, else the scalar one.
    fn checked(self) -> Self {
        if self.available() { self } else { Self::Scalar }
    }
}

/// Which version of a kernel runs, and on which registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backend {
    /// Instruction set. An unavailable one falls back to scalar code.
    pub level: Level,
    /// Fast kernels: fewer operations and other rounding (tolerance class T1′).
    pub fast: bool,
}

impl Default for Backend {
    /// Exact kernels on the widest registers.
    fn default() -> Self {
        Self {
            level: Level::best(),
            fast: false,
        }
    }
}

/// Consecutive cells, one slice per population.
pub struct Rows<'a, 'b, R> {
    /// Populations; every slice has the same length.
    pub pops: &'a mut [&'b mut [R]],
    /// Body force per axis; each slice is empty or as long as the row.
    pub force: [&'a [R]; 3],
    /// Prescribed density, or the porosity for models that have one; empty or as long as the
    /// row. Models of a fluid ignore it.
    pub density: &'a [R],
    /// Prescribed velocity; empty or as long as the row. Models of a fluid ignore it.
    pub velocity: &'a [[R; 3]],
    /// Relaxation frequency of every cell; empty or as long as the row. Only models with
    /// [`BulkKernel::local_omega`] read and write it.
    pub omega: &'a mut [R],
    /// Receives density and squared velocity. Both are empty if nobody reads them.
    pub statistic: [&'a mut [f64]; 2],
}

/// Scalars that have SIMD registers.
pub trait SimdFloat: Float {
    /// Collide every cell of `rows`.
    ///
    /// # Panics
    /// If the slices of `rows` do not have the lengths documented there.
    fn collide<K: Kernels<D>, D: Descriptor>(
        backend: Backend,
        rows: Rows<'_, '_, Self>,
        params: &Params<Self>,
    );
}

/// Longest register in scalars.
const WIDEST: usize = 16;

/// More populations than any lattice has.
pub const MAX_Q: usize = 32;

#[inline(always)]
fn row<K: Kernels<D>, D: Descriptor, R: Float, V: Pack<R>>(
    fast: bool,
    rows: Rows<'_, '_, R>,
    params: &Params<R>,
) {
    let n = rows.pops.first().map_or(0, |r| r.len());
    let [rho, u_sqr] = rows.statistic;
    let fits = |len: usize| len == 0 || len == n;
    assert!(
        rows.pops.len() == D::Q
            && D::Q <= MAX_Q
            && rows.pops.iter().all(|r| r.len() == n)
            && rows.force.iter().all(|f| fits(f.len()))
            && fits(rho.len())
            && rho.len() == u_sqr.len(),
        "rows of different lengths"
    );
    // Entries behind the first Q repeat row 0, so that a `Descriptor` with a wrong Q reads
    // wrong values but valid memory.
    let first = rows
        .pops
        .first_mut()
        .map_or(std::ptr::null_mut(), |r| r.as_mut_ptr());
    let mut pops = [first; MAX_Q];
    for (p, row) in pops.iter_mut().zip(rows.pops.iter_mut()) {
        *p = row.as_mut_ptr();
    }
    let p = Params {
        omega: V::splat(params.omega),
        smagorinsky: V::splat(params.smagorinsky),
        magic: V::splat(params.magic),
        average_rho: V::splat(params.average_rho),
    };
    let run = |f: &mut D::Pops<V>, force: &[V; 3]| {
        if fast {
            K::fast(f, force, &p)
        } else {
            K::exact(f, force, &p)
        }
    };
    let has_force = rows.force.map(|f| !f.is_empty());
    if n >= V::LANES {
        let last = n - V::LANES;
        // The last register overlaps the one before it unless the row fits exactly. It is
        // computed just before that one, from the old populations, and stored after it: the
        // cells in the overlap receive the same values twice. Computing it at the start of
        // the row jumps ahead in memory and cost up to a quarter of the speed.
        let mut end = None;
        let mut overlap = !n.is_multiple_of(V::LANES);
        let mut k = 0;
        while k <= last {
            let at = if overlap && k + V::LANES > last {
                last
            } else {
                k
            };
            // SAFETY: at + LANES <= n, and every entry of `pops` points to a row of n
            // elements; a force slice has n elements or was found empty and is not read
            let (mut f, force): (D::Pops<V>, [V; 3]) = unsafe {
                (
                    D::pops(|i| V::load(pops[i].add(at))),
                    std::array::from_fn(|d| {
                        if has_force[d] {
                            V::load(rows.force[d].as_ptr().add(at))
                        } else {
                            V::zero()
                        }
                    }),
                )
            };
            let stat = run(&mut f, &force);
            if at != k {
                end = Some((f, stat));
                overlap = false;
                continue;
            }
            // SAFETY: as above; the slices are borrowed mutably and do not overlap
            unsafe { store::<D, R, V>(&pops, at, &f) };
            if !rho.is_empty() {
                widen(stat.rho, &mut rho[at..at + V::LANES]);
                widen(stat.u_sqr, &mut u_sqr[at..at + V::LANES]);
            }
            k += V::LANES;
        }
        if let Some((f, stat)) = end {
            // SAFETY: as above
            unsafe { store::<D, R, V>(&pops, last, &f) };
            if !rho.is_empty() {
                widen(stat.rho, &mut rho[last..]);
                widen(stat.u_sqr, &mut u_sqr[last..]);
            }
        }
    } else if n > 0 {
        // a short row goes through the same registers, so its rounding is the same
        let load = |s: &[R]| {
            let mut buffer = [R::zero(); WIDEST];
            buffer[..n].copy_from_slice(s);
            // SAFETY: the buffer holds WIDEST >= LANES elements
            unsafe { V::load(buffer.as_ptr()) }
        };
        let mut f: D::Pops<V> = D::pops(|i| load(rows.pops[i]));
        let force = std::array::from_fn(|d| {
            if has_force[d] {
                load(rows.force[d])
            } else {
                V::zero()
            }
        });
        let stat = run(&mut f, &force);
        for (row, v) in rows.pops.iter_mut().zip(f.as_ref()) {
            row.copy_from_slice(&spill(*v)[..n]);
        }
        if !rho.is_empty() {
            widen(stat.rho, rho);
            widen(stat.u_sqr, u_sqr);
        }
    }
}

/// # Safety
/// All pointers are valid for writes at `at .. at + LANES`.
#[inline(always)]
unsafe fn store<D: Descriptor, R: Float, V: Pack<R>>(
    pops: &[*mut R; MAX_Q],
    at: usize,
    f: &D::Pops<V>,
) {
    for (p, v) in pops.iter().zip(f.as_ref()) {
        // SAFETY: the caller's promise
        unsafe { v.store(p.add(at)) };
    }
}

#[inline(always)]
fn spill<R: Float, V: Pack<R>>(v: V) -> [R; WIDEST] {
    let mut buffer = [R::zero(); WIDEST];
    // SAFETY: the buffer holds WIDEST >= LANES elements
    unsafe { v.store(buffer.as_mut_ptr()) };
    buffer
}

#[inline(always)]
fn widen<R: Float, V: Pack<R>>(v: V, to: &mut [f64]) {
    for (to, v) in to.iter_mut().zip(spill(v)) {
        *to = v.to_f64();
    }
}

macro_rules! simd_float {
    ($r:ident, $avx2:ident, $avx512:ident, $neon:ident) => {
        impl SimdFloat for $r {
            fn collide<K: Kernels<D>, D: Descriptor>(
                backend: Backend,
                rows: Rows<'_, '_, Self>,
                params: &Params<Self>,
            ) {
                #[cfg(target_arch = "x86_64")]
                #[target_feature(enable = "avx2,fma")]
                fn avx2<K: Kernels<D>, D: Descriptor>(
                    fast: bool,
                    rows: Rows<'_, '_, $r>,
                    params: &Params<$r>,
                ) {
                    row::<K, D, $r, pack::x86::$avx2>(fast, rows, params);
                }
                #[cfg(target_arch = "x86_64")]
                #[target_feature(enable = "avx512f")]
                fn avx512<K: Kernels<D>, D: Descriptor>(
                    fast: bool,
                    rows: Rows<'_, '_, $r>,
                    params: &Params<$r>,
                ) {
                    row::<K, D, $r, pack::x86::$avx512>(fast, rows, params);
                }
                match backend.level.checked() {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `checked` found the instruction set on this machine
                    Level::Avx2 => unsafe { avx2::<K, D>(backend.fast, rows, params) },
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `checked` found the instruction set on this machine
                    Level::Avx512 => unsafe { avx512::<K, D>(backend.fast, rows, params) },
                    // NEON is part of every 64-bit ARM target
                    #[cfg(target_arch = "aarch64")]
                    Level::Neon => {
                        row::<K, D, $r, pack::arm::$neon>(backend.fast, rows, params);
                    }
                    _ => row::<K, D, $r, $r>(backend.fast, rows, params),
                }
            }
        }
    };
}
simd_float!(f64, F64x4, F64x8, F64x2);
simd_float!(f32, F32x8, F32x16, F32x4);
