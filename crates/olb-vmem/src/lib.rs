// SPDX-License-Identifier: GPL-3.0-or-later
// The double mapping follows OpenLB's src/core/platform/cpu/simd/column.h:
//   Copyright (C) 2021 Adrian Kummerlaender
//! A ring buffer whose windows are contiguous in virtual memory.
//!
//! The same physical pages are mapped twice in a row. Element `k` and element `k + N` are
//! then the same memory, so every window `[s, s + N)` with `0 ≤ s < N` is one slice that
//! holds each element once (SPECS.md, Proposition 6). Where the operating system does not
//! provide that, or where the buffer is too small to be worth system calls, the ring is an
//! ordinary allocation and a window ends at the seam.
//!
//! Upstream: src/core/platform/cpu/simd/column.h @ 11b5b76e

use std::ops::Range;

/// What a ring can hold: values without a destructor.
pub trait Item: Copy + Send + Sync + 'static {}
impl<T: Copy + Send + Sync + 'static> Item for T {}

/// Smaller buffers stay ordinary allocations, in bytes.
const WORTHWHILE: usize = 1 << 16;

enum Memory<T: Item> {
    #[cfg(all(unix, not(miri)))]
    Mapped(mapped::Mapping<T>),
    Heap(Vec<T>),
}

/// A buffer of `len` elements with cyclic windows.
pub struct Ring<T: Item> {
    memory: Memory<T>,
    len: usize,
}

impl<T: Item> Ring<T> {
    /// A ring of at least `min` copies of `value`. A double mapping needs whole pages, so
    /// the length can be larger than asked for.
    pub fn new(min: usize, value: T) -> Self {
        if min * size_of::<T>() >= WORTHWHILE
            && let Some(ring) = Self::double_mapped(min, value)
        {
            return ring;
        }
        Self::heap(min, value)
    }

    /// A ring without double mapping.
    pub fn heap(len: usize, value: T) -> Self {
        Self {
            memory: Memory::Heap(vec![value; len]),
            len,
        }
    }

    /// A double-mapped ring, or `None` if the system refuses.
    pub fn double_mapped(min: usize, value: T) -> Option<Self> {
        #[cfg(all(unix, not(miri)))]
        {
            let m = mapped::Mapping::new(min, value)?;
            let len = m.len();
            Some(Self {
                memory: Memory::Mapped(m),
                len,
            })
        }
        #[cfg(not(all(unix, not(miri))))]
        {
            let _ = (min, value);
            None
        }
    }

    /// Number of elements.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    /// True for a ring without elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Is every window of [`len`](Self::len) elements contiguous?
    pub fn is_double_mapped(&self) -> bool {
        self.reach() > self.len
    }
    /// End of the addressable range: `2 len` or `len`.
    #[inline(always)]
    fn reach(&self) -> usize {
        match &self.memory {
            #[cfg(all(unix, not(miri)))]
            Memory::Mapped(_) => 2 * self.len,
            Memory::Heap(_) => self.len,
        }
    }
    /// Longest window that starts at `start < len`.
    #[inline(always)]
    pub fn contiguous(&self, start: usize) -> usize {
        (self.reach() - start).min(self.len)
    }

    /// Element `k`, counted from the start of the buffer; `k < len`.
    #[inline(always)]
    pub fn get(&self, k: usize) -> T {
        match &self.memory {
            #[cfg(all(unix, not(miri)))]
            Memory::Mapped(m) => m.get(k),
            Memory::Heap(v) => v[k],
        }
    }
    /// Overwrite element `k < len`.
    #[inline(always)]
    pub fn set(&mut self, k: usize, v: T) {
        match &mut self.memory {
            #[cfg(all(unix, not(miri)))]
            Memory::Mapped(m) => m.set(k, v),
            Memory::Heap(d) => d[k] = v,
        }
    }

    /// A window that starts inside the buffer. It may cross the seam of a double-mapped
    /// ring.
    ///
    /// # Panics
    /// If the window starts at or beyond the end of the buffer, or is longer than
    /// [`contiguous`](Self::contiguous) allows. An empty ring has one empty window.
    #[inline(always)]
    pub fn window_mut(&mut self, w: Range<usize>) -> &mut [T] {
        assert!(
            w.start <= w.end
                && w.start < self.len.max(1)
                && w.end - w.start <= self.len
                && w.end <= self.reach(),
            "window {w:?} of a ring of {} elements",
            self.len
        );
        match &mut self.memory {
            #[cfg(all(unix, not(miri)))]
            // SAFETY: the window lies in the mapping and is not longer than the ring
            Memory::Mapped(m) => unsafe { m.slice_mut(w) },
            Memory::Heap(v) => &mut v[w],
        }
    }
}

impl<T: Item> Clone for Ring<T> {
    fn clone(&self) -> Self {
        match &self.memory {
            #[cfg(all(unix, not(miri)))]
            Memory::Mapped(_) if self.len > 0 => {
                let first = self.get(0);
                let copy = Self::double_mapped(self.len, first);
                let mut copy = copy.unwrap_or_else(|| Self::heap(self.len, first));
                (0..self.len).for_each(|k| copy.set(k, self.get(k)));
                copy
            }
            #[cfg(all(unix, not(miri)))]
            Memory::Mapped(_) => Self {
                memory: Memory::Heap(Vec::new()),
                len: 0,
            },
            Memory::Heap(v) => Self {
                memory: Memory::Heap(v.clone()),
                len: self.len,
            },
        }
    }
}

impl<T: Item> std::fmt::Debug for Ring<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ring")
            .field("len", &self.len)
            .field("double_mapped", &self.is_double_mapped())
            .finish()
    }
}

#[cfg(all(unix, not(miri)))]
mod mapped {
    use super::Item;
    use rustix::fd::OwnedFd;
    use rustix::mm::{MapFlags, ProtFlags, mmap, mmap_anonymous, munmap};
    use std::ffi::c_void;
    use std::ops::Range;
    use std::ptr::NonNull;

    /// `len` initialised elements of shared memory, mapped at `base` and again right behind it.
    pub struct Mapping<T: Item> {
        base: NonNull<T>,
        len: usize,
    }

    // SAFETY: the mapping is owned like a `Vec<T>` and `T` is `Send + Sync`
    unsafe impl<T: Item> Send for Mapping<T> {}
    // SAFETY: shared access only reads
    unsafe impl<T: Item> Sync for Mapping<T> {}

    /// Anonymous shared memory of the given size, filled with zeros.
    fn memory(bytes: usize) -> Option<OwnedFd> {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let fd = {
            use rustix::fs::{MemfdFlags, memfd_create};
            memfd_create("openlb-rs", MemfdFlags::CLOEXEC).ok()?
        };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let fd = {
            use rustix::shm::{Mode, OFlags, open, unlink};
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            // the name lives for two system calls; macOS allows 31 characters
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("/olb-{:x}-{n:x}", std::process::id());
            let flags = OFlags::CREATE | OFlags::EXCL | OFlags::RDWR;
            let fd = open(name.as_str(), flags, Mode::RUSR | Mode::WUSR).ok()?;
            unlink(name.as_str()).ok()?;
            fd
        };
        rustix::fs::ftruncate(&fd, bytes as u64).ok()?;
        Some(fd)
    }

    impl<T: Item> Mapping<T> {
        pub fn new(min: usize, value: T) -> Option<Self> {
            let page = rustix::param::page_size();
            if min == 0 || size_of::<T>() == 0 || !page.is_multiple_of(size_of::<T>()) {
                return None;
            }
            let bytes = min
                .checked_mul(size_of::<T>())?
                .checked_next_multiple_of(page)?;
            let both = bytes.checked_mul(2).filter(|&b| b <= isize::MAX as usize)?;
            let fd = memory(bytes)?;
            // SAFETY: a fresh private reservation at an address chosen by the kernel
            let base = unsafe {
                mmap_anonymous(
                    std::ptr::null_mut(),
                    both,
                    ProtFlags::empty(),
                    MapFlags::PRIVATE,
                )
            }
            .ok()?;
            // from here on the reservation is released by `drop`
            let mapping = Self {
                base: NonNull::new(base.cast::<T>())?,
                len: bytes / size_of::<T>(),
            };
            for half in [0, bytes] {
                // SAFETY: `half + bytes <= both`, so MAP_FIXED only replaces pages of the
                // reservation above; the file has `bytes` bytes
                unsafe {
                    mmap(
                        base.cast::<u8>().add(half).cast::<c_void>(),
                        bytes,
                        ProtFlags::READ | ProtFlags::WRITE,
                        MapFlags::SHARED | MapFlags::FIXED,
                        &fd,
                        0,
                    )
                }
                .ok()?;
            }
            for k in 0..mapping.len {
                // SAFETY: in bounds of the first half, which is writable and page-aligned.
                // Afterwards every element of both halves is initialised.
                unsafe { mapping.base.as_ptr().add(k).write(value) };
            }
            Some(mapping)
        }
        #[inline(always)]
        pub fn len(&self) -> usize {
            self.len
        }
        #[inline(always)]
        pub fn get(&self, k: usize) -> T {
            assert!(k < self.len);
            // SAFETY: in bounds of the first half, which `new` initialised
            unsafe { self.base.as_ptr().add(k).read() }
        }
        #[inline(always)]
        pub fn set(&mut self, k: usize, v: T) {
            assert!(k < self.len);
            // SAFETY: as in `get`; `&mut self` excludes other borrows of either half
            unsafe { self.base.as_ptr().add(k).write(v) }
        }
        /// # Safety
        /// `w.end <= 2 len` and `w.len() <= len`.
        #[inline(always)]
        pub unsafe fn slice_mut(&mut self, w: Range<usize>) -> &mut [T] {
            // SAFETY: inside the double mapping by the caller's promise. A window of at
            // most `len` elements never contains the same memory twice, and the borrow of
            // `self` excludes every other access while the slice lives.
            let first = unsafe { self.base.as_ptr().add(w.start) };
            // `get` and `set` reach the same memory through another address. The compiler
            // must not conclude from the common base that the two are different places.
            let first = std::hint::black_box(first);
            // SAFETY: as above
            unsafe { std::slice::from_raw_parts_mut(first, w.len()) }
        }
    }

    impl<T: Item> Drop for Mapping<T> {
        fn drop(&mut self) {
            let bytes = 2 * self.len * size_of::<T>();
            // SAFETY: exactly the range reserved in `new`; no borrow outlives `self`
            let _ = unsafe { munmap(self.base.as_ptr().cast::<c_void>(), bytes) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rings(n: usize) -> Vec<Ring<u64>> {
        let mut r = vec![Ring::heap(n, 0)];
        r.extend(Ring::double_mapped(n, 0));
        r
    }

    /// The ring agrees with an index taken modulo its length (Proposition 6).
    #[test]
    fn windows_equal_modular_indexing() {
        for mut ring in rings(1000) {
            let n = ring.len();
            let mut model: Vec<u64> = (0..n as u64).collect();
            model.iter().enumerate().for_each(|(k, &v)| ring.set(k, v));
            let mut state = 17usize;
            for round in 0..if cfg!(miri) { 40 } else { 2000 } {
                state = state.wrapping_mul(6_364_136_223).wrapping_add(1_442_695);
                let start = (state >> 7) % n;
                let len = (state >> 21) % (ring.contiguous(start) + 1);
                let window = ring.window_mut(start..start + len);
                for (k, v) in window.iter_mut().enumerate() {
                    let m = &mut model[(start + k) % n];
                    assert_eq!(*v, *m);
                    *m = round * 1_000_000 + k as u64;
                    *v = *m;
                }
            }
            assert!((0..n).all(|k| ring.get(k) == model[k]));
        }
    }

    #[test]
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    fn a_double_mapped_window_crosses_the_seam() {
        let mut ring = Ring::<f64>::double_mapped(100_000, 0.0).expect("double mapping");
        let n = ring.len();
        assert!(ring.is_double_mapped() && n >= 100_000);
        let window = ring.window_mut(n - 1..2 * n - 1);
        window[0] = 1.0;
        window[1] = 2.0;
        assert_eq!((ring.get(n - 1), ring.get(0)), (1.0, 2.0));
        assert_eq!(ring.contiguous(n - 1), n);
    }

    #[test]
    fn copies_are_independent() {
        for mut a in rings(600) {
            a.set(3, 7);
            let mut b = a.clone();
            assert_eq!((b.len(), b.get(3)), (a.len(), 7));
            b.set(3, 8);
            assert_eq!(a.get(3), 7);
        }
    }

    #[test]
    fn long_or_misplaced_windows_are_refused() {
        for ring in rings(600) {
            let n = ring.len();
            for w in [n..n, 0..n + 1, 5..n + 6] {
                let mut r = ring.clone();
                let window = std::panic::AssertUnwindSafe(|| r.window_mut(w.clone()).len());
                assert!(std::panic::catch_unwind(window).is_err(), "{w:?} of {n}");
            }
        }
    }

    #[test]
    fn empty_rings_work() {
        let mut r = Ring::<f32>::new(0, 0.0);
        assert!(r.is_empty() && r.window_mut(0..0).is_empty() && r.clone().is_empty());
    }
}
