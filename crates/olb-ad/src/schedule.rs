// SPDX-License-Identifier: GPL-3.0-or-later
//! Which states to keep on the way forward, so that the way back needs little memory.
//!
//! A. Griewank, Optim. Methods Softw. 1 (1992), 35-54: with `c` stored states and `r` repeated
//! sweeps, `(c+r)!/(c! r!)` steps can be reversed, and no schedule reverses more.

/// Steps that `c` states and `r` sweeps can reverse.
fn reach(c: u64, r: u64) -> u64 {
    // built up as binomials, so every division is exact
    (1..=c).fold(1u64, |n, k| match n.checked_mul(r + k) {
        Some(n) => n / k,
        None => u64::MAX,
    })
}

/// Call `back(step, state)` for every step from the last to the first with the state before
/// it. `forward` makes one step. At most `memory` states are stored besides the first one.
pub fn reverse<S: Clone>(
    first: &S,
    steps: u64,
    memory: u64,
    forward: &mut impl FnMut(u64, &mut S),
    back: &mut impl FnMut(u64, &S),
) {
    let mut sweeps = 1;
    while memory > 0 && reach(memory, sweeps) < steps {
        sweeps += 1;
    }
    part(first, 0, steps, memory, sweeps, forward, back);
}

fn part<S: Clone>(
    first: &S,
    from: u64,
    to: u64,
    memory: u64,
    sweeps: u64,
    forward: &mut impl FnMut(u64, &mut S),
    back: &mut impl FnMut(u64, &S),
) {
    if to <= from {
        return;
    }
    if to - from == 1 {
        back(from, first);
        return;
    }
    if memory == 0 || sweeps == 0 {
        // nothing to store in: start again for every step
        for step in (from..to).rev() {
            let mut state = first.clone();
            (from..step).for_each(|k| forward(k, &mut state));
            back(step, &state);
        }
        return;
    }
    let length = to - from;
    let share = (length * sweeps).div_ceil(sweeps + memory);
    let middle = from + share.clamp(1, length - 1);
    let mut state = first.clone();
    (from..middle).for_each(|k| forward(k, &mut state));
    part(&state, middle, to, memory - 1, sweeps, forward, back);
    drop(state);
    part(first, from, middle, memory, sweeps - 1, forward, back);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A state that counts how many of its kind exist.
    struct Counted<'a>(u64, &'a Cell<(usize, usize)>);
    impl<'a> Counted<'a> {
        fn new(v: u64, n: &'a Cell<(usize, usize)>) -> Self {
            let (now, most) = n.get();
            n.set((now + 1, most.max(now + 1)));
            Self(v, n)
        }
    }
    impl Clone for Counted<'_> {
        fn clone(&self) -> Self {
            Self::new(self.0, self.1)
        }
    }
    impl Drop for Counted<'_> {
        fn drop(&mut self) {
            let (now, most) = self.1.get();
            self.1.set((now - 1, most));
        }
    }

    #[test]
    fn every_step_once_and_backwards() {
        assert_eq!(reach(30, 5), 324_632);
        for (steps, memory, sweeps) in [
            (0, 3, 1),
            (1, 3, 1),
            (2, 1, 1),
            (56, 5, 3),
            (1000, 8, 5),
            (300, 300, 1),
            (7, 0, 7),
        ] {
            let count = Cell::new((0, 0));
            let first = Counted::new(0, &count);
            let (mut forward, mut next) = (0, steps);
            let mut step = |k: u64, s: &mut Counted<'_>| {
                assert_eq!(s.0, k);
                s.0 += 1;
                forward += 1;
            };
            let mut back = |k: u64, s: &Counted<'_>| {
                next -= 1;
                assert_eq!((k, s.0), (next, next));
            };
            reverse(&first, steps, memory, &mut step, &mut back);
            assert_eq!(next, 0);
            println!("{steps} steps, {memory} states: {forward} forward steps");
            assert!(forward <= sweeps * steps, "{forward}");
            // the first state, and one that is under way
            assert!(count.get().1 as u64 <= memory + 2, "{:?}", count.get());
        }
    }
}
