// SPDX-License-Identifier: GPL-3.0-or-later
//! Tracing scalar: running a kernel on [`Expr`] records it as straight-line SSA.
//!
//! In Phase 1 this proves that every kernel is traceable and gives exact operation
//! counts. In Phase 2 `olb-codegen` optimises and emits the recorded program.

use crate::real::{Real, Sqrt};
use std::cell::RefCell;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// One SSA statement; operands are indices of earlier statements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// Input number `n`.
    Input(u32),
    /// Rational constant.
    Const(i64, i64),
    /// Sum.
    Add(u32, u32),
    /// Difference.
    Sub(u32, u32),
    /// Product.
    Mul(u32, u32),
    /// Quotient.
    Div(u32, u32),
    /// Negation.
    Neg(u32),
    /// Square root.
    Sqrt(u32),
    /// Comparison `a < b`.
    Lt(u32, u32),
    /// `mask ? a : b`.
    Select(u32, u32, u32),
}

thread_local! {
    static TAPE: RefCell<Vec<Op>> = const { RefCell::new(Vec::new()) };
}

fn push(op: Op) -> u32 {
    TAPE.with_borrow_mut(|t| {
        t.push(op);
        (t.len() - 1) as u32
    })
}

/// Symbolic value: the index of an SSA statement of the program being traced.
#[derive(Clone, Copy, Debug)]
pub struct Expr(u32);

/// Symbolic comparison result. It cannot be converted to `bool`.
#[derive(Clone, Copy, Debug)]
pub struct ExprMask(u32);

impl Add for Expr {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(push(Op::Add(self.0, o.0)))
    }
}
impl Sub for Expr {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(push(Op::Sub(self.0, o.0)))
    }
}
impl Mul for Expr {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self(push(Op::Mul(self.0, o.0)))
    }
}
impl Div for Expr {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        Self(push(Op::Div(self.0, o.0)))
    }
}
impl Neg for Expr {
    type Output = Self;
    fn neg(self) -> Self {
        Self(push(Op::Neg(self.0)))
    }
}
impl Real for Expr {
    type Mask = ExprMask;
    fn from_ratio(num: i64, den: i64) -> Self {
        Self(push(Op::Const(num, den)))
    }
    fn lt(self, o: Self) -> ExprMask {
        ExprMask(push(Op::Lt(self.0, o.0)))
    }
    fn select(m: ExprMask, a: Self, b: Self) -> Self {
        Self(push(Op::Select(m.0, a.0, b.0)))
    }
}
impl Sqrt for Expr {
    fn sqrt(self) -> Self {
        Self(push(Op::Sqrt(self.0)))
    }
}

/// A traced kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    /// Statements in evaluation order.
    pub ops: Vec<Op>,
    /// Statement indices of the results.
    pub outputs: Vec<u32>,
}

/// Trace `kernel` on `inputs` symbolic arguments. Calls must not be nested.
pub fn trace(inputs: usize, kernel: impl FnOnce(&[Expr]) -> Vec<Expr>) -> Program {
    TAPE.with_borrow_mut(Vec::clear);
    let args: Vec<Expr> = (0..inputs)
        .map(|i| Expr(push(Op::Input(i as u32))))
        .collect();
    let outputs = kernel(&args).into_iter().map(|e| e.0).collect();
    Program {
        ops: TAPE.with_borrow_mut(std::mem::take),
        outputs,
    }
}

impl Program {
    /// Interpret the program. Evaluation order and rounding equal the direct kernel.
    pub fn eval(&self, inputs: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0f64; self.ops.len()];
        for (i, op) in self.ops.iter().enumerate() {
            let at = |k: u32| v[k as usize];
            v[i] = match *op {
                Op::Input(n) => inputs[n as usize],
                Op::Const(n, d) => f64::from_ratio(n, d),
                Op::Add(a, b) => at(a) + at(b),
                Op::Sub(a, b) => at(a) - at(b),
                Op::Mul(a, b) => at(a) * at(b),
                Op::Div(a, b) => at(a) / at(b),
                Op::Neg(a) => -at(a),
                Op::Sqrt(a) => at(a).sqrt(),
                Op::Lt(a, b) => f64::from(u8::from(at(a) < at(b))),
                Op::Select(m, a, b) => {
                    if at(m) != 0.0 {
                        at(a)
                    } else {
                        at(b)
                    }
                }
            };
        }
        self.outputs.iter().map(|&o| v[o as usize]).collect()
    }

    /// Number of arithmetic statements, as written, before any optimisation.
    pub fn flops(&self) -> usize {
        self.ops
            .iter()
            .filter(|o| !matches!(o, Op::Input(_) | Op::Const(..)))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel<R: Sqrt>(x: &[R]) -> Vec<R> {
        let s = (x[0] * x[0] + x[1] / R::int(3)).sqrt();
        vec![R::select(s.lt(x[1]), -s, s - R::from_ratio(1, 7))]
    }

    #[test]
    fn interpreting_a_trace_is_bitwise_equal_to_running_the_kernel() {
        let p = trace(2, kernel::<Expr>);
        assert_eq!(p.flops(), 8);
        for (a, b) in [(0.3, 0.9), (2.0, 0.1), (-1.5, 7.25)] {
            let (x, y) = (p.eval(&[a, b])[0], kernel(&[a, b])[0]);
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}
