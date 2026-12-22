// SPDX-License-Identifier: GPL-3.0-or-later
//! Optimisation of a traced kernel without changing a single bit of its result.
//!
//! Generic lattice formulas multiply by velocity components that are 0, 1 or −1 and start
//! sums at zero. A compiler must keep those operations, because `0·x` is not `0` for
//! infinite `x` and `x + 0` is not `x` for `x = −0`. This pass removes them. It assumes
//! finite operands and it tracks signed zeros:
//!
//! * a value is *positive-zero* if it can never be `−0`,
//! * a value is *sign-free* if no output changes when `−0` replaces `+0` in it.
//!
//! A rewrite that may flip the sign of a zero is applied to sign-free values only. No
//! rewrite reassociates or distributes, so every rounding of the original program remains.

use olb_core::trace::{Op, Program};
use std::collections::HashMap;

/// Remove redundant operations. For finite operands the result is bitwise the same.
pub fn optimise(program: &Program) -> Program {
    let mut p = program.clone();
    // each pass can expose new sign-free values; the operation count falls strictly
    for _ in 0..64 {
        let next = pass(&p);
        if next == p {
            break;
        }
        p = next;
    }
    p
}

/// Integers up to this size are folded exactly, even in single precision.
const EXACT: i64 = 1 << 20;

/// Can the value of statement `k` never be `−0`? Operands are statements of `ops`.
fn positive_zero(ops: &[Op], known: &[bool], op: Op) -> bool {
    let at = |k: u32| known[k as usize];
    match op {
        Op::Const(..) => true,
        // −0 only arises as (−0) + (−0) and (−0) − (+0)
        Op::Add(a, b) => at(a) || at(b),
        Op::Sub(a, _) => at(a),
        Op::Mul(a, b) => a == b,
        Op::Sqrt(a) => at(a),
        Op::Select(_, a, b) => at(a) && at(b),
        Op::Input(_) | Op::Div(..) | Op::Neg(_) | Op::Lt(..) => {
            debug_assert!(ops.len() == known.len());
            false
        }
    }
}

fn nonzero_constant(op: Op) -> bool {
    matches!(op, Op::Const(n, _) if n != 0)
}

/// Which values may change the sign of a zero without changing an output?
fn sign_free(p: &Program) -> Vec<bool> {
    let mut positive = Vec::with_capacity(p.ops.len());
    for &op in &p.ops {
        let v = positive_zero(&p.ops[..positive.len()], &positive, op);
        positive.push(v);
    }
    let mut free = vec![true; p.ops.len()];
    let strict = |free: &mut Vec<bool>, k: u32| free[k as usize] = false;
    for &o in &p.outputs {
        strict(&mut free, o);
    }
    for (k, &op) in p.ops.iter().enumerate().rev() {
        let result_free = free[k];
        match op {
            Op::Input(_) | Op::Const(..) => {}
            Op::Add(a, b) if !result_free => {
                // one operand is relied upon to be no −0, the other may then be either zero
                let reliable = |k: u32| positive[k as usize];
                if nonzero_constant(p.ops[b as usize]) || reliable(b) {
                    strict(&mut free, b);
                } else if reliable(a) {
                    strict(&mut free, a);
                } else {
                    strict(&mut free, a);
                    strict(&mut free, b);
                }
            }
            Op::Sub(a, b) if !result_free => {
                if nonzero_constant(p.ops[b as usize]) {
                    continue;
                }
                strict(&mut free, a);
                if !positive[a as usize] {
                    strict(&mut free, b);
                }
            }
            Op::Mul(a, b) if !result_free && a != b => {
                strict(&mut free, a);
                strict(&mut free, b);
            }
            Op::Div(a, b) => {
                strict(&mut free, b);
                if !result_free {
                    strict(&mut free, a);
                }
            }
            Op::Neg(a) | Op::Sqrt(a) if !result_free => strict(&mut free, a),
            Op::Select(_, a, b) if !result_free => {
                strict(&mut free, a);
                strict(&mut free, b);
            }
            _ => {}
        }
    }
    free
}

/// A program under construction with value numbering.
#[derive(Default)]
struct Builder {
    ops: Vec<Op>,
    positive: Vec<bool>,
    numbers: HashMap<Op, u32>,
}

impl Builder {
    fn push(&mut self, op: Op) -> u32 {
        if let Some(&k) = self.numbers.get(&op) {
            return k;
        }
        let k = self.ops.len() as u32;
        self.positive
            .push(positive_zero(&self.ops, &self.positive, op));
        self.ops.push(op);
        self.numbers.insert(op, k);
        k
    }
    fn integer(&self, k: u32) -> Option<i64> {
        match self.ops[k as usize] {
            Op::Const(n, 1) if n.abs() <= EXACT => Some(n),
            _ => None,
        }
    }
    fn negated(&self, k: u32) -> Option<u32> {
        match self.ops[k as usize] {
            Op::Neg(x) => Some(x),
            _ => None,
        }
    }
    fn zero(&mut self) -> u32 {
        self.push(Op::Const(0, 1))
    }

    /// `free`: the sign of a zero result does not matter.
    fn add(&mut self, a: u32, b: u32, free: bool) -> u32 {
        if let (Some(x), Some(y)) = (self.integer(a), self.integer(b)) {
            return self.push(Op::Const(x + y, 1));
        }
        for (zero, x) in [(a, b), (b, a)] {
            if self.integer(zero) == Some(0) && (free || self.positive[x as usize]) {
                return x;
            }
        }
        if let Some(x) = self.negated(b) {
            return self.sub(a, x, free);
        }
        if let Some(x) = self.negated(a) {
            return self.sub(b, x, free);
        }
        self.push(Op::Add(a.min(b), a.max(b)))
    }
    fn sub(&mut self, a: u32, b: u32, free: bool) -> u32 {
        if let (Some(x), Some(y)) = (self.integer(a), self.integer(b)) {
            return self.push(Op::Const(x - y, 1));
        }
        if self.integer(b) == Some(0) {
            return a;
        }
        if a == b {
            return self.zero();
        }
        if let Some(x) = self.negated(b) {
            return self.add(a, x, free);
        }
        if free {
            if self.integer(a) == Some(0) {
                return self.neg(b);
            }
            if let Some(x) = self.negated(a) {
                let s = self.add(x, b, free);
                return self.neg(s);
            }
            if a > b {
                let d = self.push(Op::Sub(b, a));
                return self.neg(d);
            }
        }
        self.push(Op::Sub(a, b))
    }
    fn mul(&mut self, a: u32, b: u32, free: bool) -> u32 {
        if let (Some(x), Some(y)) = (self.integer(a), self.integer(b))
            && (x * y).abs() <= EXACT
            // 0 × −1 is −0, which a constant cannot express
            && (x * y != 0 || free || (x >= 0 && y >= 0))
        {
            return self.push(Op::Const(x * y, 1));
        }
        for (c, x) in [(a, b), (b, a)] {
            match self.integer(c) {
                Some(0) if free => return self.zero(),
                Some(1) => return x,
                Some(-1) => return self.neg(x),
                _ => {}
            }
        }
        if let Some(x) = self.negated(a) {
            let m = self.mul(x, b, free);
            return self.neg(m);
        }
        if let Some(x) = self.negated(b) {
            let m = self.mul(a, x, free);
            return self.neg(m);
        }
        self.push(Op::Mul(a.min(b), a.max(b)))
    }
    fn div(&mut self, a: u32, b: u32) -> u32 {
        if self.integer(b) == Some(1) {
            return a;
        }
        if let Some(x) = self.negated(a) {
            let q = self.div(x, b);
            return self.neg(q);
        }
        self.push(Op::Div(a, b))
    }
    fn neg(&mut self, a: u32) -> u32 {
        match self.ops[a as usize] {
            Op::Neg(x) => x,
            Op::Const(n, d) if n != 0 => self.push(Op::Const(-n, d)),
            _ => self.push(Op::Neg(a)),
        }
    }
}

fn pass(p: &Program) -> Program {
    let free = sign_free(p);
    let mut b = Builder::default();
    let mut map: Vec<u32> = Vec::with_capacity(p.ops.len());
    for (k, &op) in p.ops.iter().enumerate() {
        let at = |k: u32| map[k as usize];
        let new = match op {
            Op::Input(_) | Op::Const(..) => b.push(op),
            Op::Add(x, y) => b.add(at(x), at(y), free[k]),
            Op::Sub(x, y) => b.sub(at(x), at(y), free[k]),
            Op::Mul(x, y) => b.mul(at(x), at(y), free[k]),
            Op::Div(x, y) => b.div(at(x), at(y)),
            Op::Neg(x) => b.neg(at(x)),
            Op::Sqrt(x) => b.push(Op::Sqrt(at(x))),
            Op::Lt(x, y) => b.push(Op::Lt(at(x), at(y))),
            Op::Select(m, x, y) => b.push(Op::Select(at(m), at(x), at(y))),
        };
        map.push(new);
    }
    let outputs: Vec<u32> = p.outputs.iter().map(|&o| map[o as usize]).collect();
    sweep(&b.ops, &outputs)
}

/// Operands of a statement.
pub(crate) fn operands(op: Op) -> impl Iterator<Item = u32> {
    let (a, b, c) = match op {
        Op::Input(_) | Op::Const(..) => (None, None, None),
        Op::Neg(a) | Op::Sqrt(a) => (Some(a), None, None),
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) | Op::Lt(a, b) => {
            (Some(a), Some(b), None)
        }
        Op::Select(m, a, b) => (Some(m), Some(a), Some(b)),
    };
    [a, b, c].into_iter().flatten()
}

/// Drop statements that no output needs.
fn sweep(ops: &[Op], outputs: &[u32]) -> Program {
    let mut live = vec![false; ops.len()];
    outputs.iter().for_each(|&o| live[o as usize] = true);
    for k in (0..ops.len()).rev() {
        if live[k] {
            operands(ops[k]).for_each(|o| live[o as usize] = true);
        }
    }
    let mut map = vec![0u32; ops.len()];
    let mut kept = Vec::new();
    for (k, &op) in ops.iter().enumerate().filter(|&(k, _)| live[k]) {
        let at = |k: u32| map[k as usize];
        let op = match op {
            Op::Input(_) | Op::Const(..) => op,
            Op::Add(a, b) => Op::Add(at(a), at(b)),
            Op::Sub(a, b) => Op::Sub(at(a), at(b)),
            Op::Mul(a, b) => Op::Mul(at(a), at(b)),
            Op::Div(a, b) => Op::Div(at(a), at(b)),
            Op::Neg(a) => Op::Neg(at(a)),
            Op::Sqrt(a) => Op::Sqrt(at(a)),
            Op::Lt(a, b) => Op::Lt(at(a), at(b)),
            Op::Select(m, a, b) => Op::Select(at(m), at(a), at(b)),
        };
        map[k] = kept.len() as u32;
        kept.push(op);
    }
    Program {
        ops: kept,
        outputs: outputs.iter().map(|&o| map[o as usize]).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use olb_core::Real;
    use olb_core::trace::{Expr, trace};

    fn count(kernel: impl FnOnce(&[Expr]) -> Vec<Expr>) -> (usize, Program, Program) {
        let p = trace(3, kernel);
        let q = optimise(&p);
        (q.flops(), p, q)
    }

    /// Zeros of both signs and ordinary numbers in every combination.
    fn same(p: &Program, q: &Program) {
        let v = [0.0, -0.0, 1.0, -1.0, 0.3, -2.5];
        for a in v {
            for b in v {
                for c in v {
                    for (x, y) in p.eval(&[a, b, c]).iter().zip(q.eval(&[a, b, c])) {
                        assert_eq!(x.to_bits(), y.to_bits(), "at {a} {b} {c}: {x} and {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn multiplications_by_zero_and_one_disappear() {
        let (n, p, q) = count(|x| {
            let z = Expr::zero();
            vec![z + Expr::int(0) * x[0] + Expr::int(1) * x[1] + Expr::int(-1) * x[2] + Expr::one()]
        });
        assert_eq!(n, 2);
        same(&p, &q);
    }

    /// `0 + x` is not `x` for `x = −0`, and an output shows the difference.
    #[test]
    fn a_visible_zero_keeps_its_sign() {
        let (n, p, q) = count(|x| vec![Expr::zero() + x[0], Expr::zero() * x[1]]);
        assert_eq!(n, 2);
        same(&p, &q);
        let (n, p, q) = count(|x| vec![x[0] - x[1], x[1] - x[0]]);
        assert_eq!(n, 2);
        same(&p, &q);
        let (_, p, q) = count(|x| vec![Expr::int(0) * Expr::int(-1) + x[0]]);
        same(&p, &q);
    }

    /// If each operand relied on the other one, both could turn into −0.
    #[test]
    fn two_sums_do_not_excuse_each_other() {
        let (_, p, q) = count(|x| {
            let z = Expr::zero();
            vec![(z + x[0]) + (z + x[1]), (z + x[0]) - (x[1] - z)]
        });
        same(&p, &q);
    }

    #[test]
    fn opposite_directions_share_their_product() {
        let (n, p, q) = count(|x| {
            let z = Expr::zero();
            let up = z + Expr::int(-1) * x[0] + Expr::int(1) * x[1];
            let down = z + Expr::int(1) * x[0] + Expr::int(-1) * x[1];
            let f = |cu: Expr| Expr::one() + Expr::int(3) * cu + cu * cu;
            vec![f(up), f(down)]
        });
        // one difference, two products, two sums per direction
        assert_eq!(n, 7);
        same(&p, &q);
    }

    #[test]
    fn dead_code_is_removed() {
        let (n, _, q) = count(|x| {
            let _ = x[0] / x[1];
            vec![x[2]]
        });
        assert_eq!((n, q.ops.len()), (0, 1));
    }
}
