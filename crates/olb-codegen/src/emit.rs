// SPDX-License-Identifier: GPL-3.0-or-later
//! Source text for an optimised kernel.

use crate::optimise::operands;
use olb_core::trace::{Op, Program};
use std::fmt::Write;

/// Statements that depend on nothing but constants; a compiler evaluates them once.
fn constant(p: &Program) -> Vec<bool> {
    let mut c: Vec<bool> = Vec::with_capacity(p.ops.len());
    for &op in &p.ops {
        let v = !matches!(op, Op::Input(_)) && operands(op).all(|o| c[o as usize]);
        c.push(v);
    }
    c
}

/// Arithmetic per cell, by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    /// Sums, differences and negations.
    pub add: usize,
    /// Products.
    pub mul: usize,
    /// Quotients.
    pub div: usize,
    /// Square roots.
    pub sqrt: usize,
}

impl Count {
    /// Count the statements of a program, without those that only combine constants.
    pub fn of(p: &Program) -> Self {
        let constant = constant(p);
        let mut n = Self::default();
        for (&op, _) in p.ops.iter().zip(&constant).filter(|(_, c)| !**c) {
            match op {
                Op::Add(..) | Op::Sub(..) | Op::Neg(_) => n.add += 1,
                Op::Mul(..) => n.mul += 1,
                Op::Div(..) => n.div += 1,
                Op::Sqrt(_) => n.sqrt += 1,
                Op::Input(_) | Op::Const(..) | Op::Lt(..) | Op::Select(..) => {}
            }
        }
        n
    }
    /// All operations.
    pub fn total(self) -> usize {
        self.add + self.mul + self.div + self.sqrt
    }
}

/// For each statement the product it absorbs into a fused multiply-add. A product is
/// absorbed only if every use can absorb it, so that it need not be computed on its own.
fn fusions(p: &Program) -> Vec<Option<u32>> {
    let constant = constant(p);
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); p.ops.len()];
    let mut fixed = vec![false; p.ops.len()];
    for (k, &op) in p.ops.iter().enumerate() {
        for o in operands(op) {
            users[o as usize].push(k);
            fixed[o as usize] |= !matches!(op, Op::Add(..) | Op::Sub(..));
        }
    }
    p.outputs.iter().for_each(|&o| fixed[o as usize] = true);
    let mut fused = vec![None; p.ops.len()];
    for (k, &op) in p.ops.iter().enumerate() {
        let product = matches!(op, Op::Mul(..)) && !constant[k] && !fixed[k];
        // `x + x` with a product `x` would list the same user twice
        let once = users[k].windows(2).all(|w| w[0] != w[1]);
        if product && once && users[k].iter().all(|&u| fused[u].is_none()) {
            users[k].iter().for_each(|&u| fused[u] = Some(k as u32));
        }
    }
    fused
}

/// Language of the emitted statements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// Rust, generic over the register type `V`.
    Rust,
    /// WebGPU shading language, `f32`.
    Wgsl,
}

impl Dialect {
    fn constant(self, n: i64, d: i64) -> String {
        match self {
            Self::Rust => format!("V::from_ratio({n}, {d})"),
            // the same rounding as `from_ratio` of `f32`
            Self::Wgsl => format!("{:?}f", <f32 as olb_core::Real>::from_ratio(n, d)),
        }
    }
    fn fused(self, x: &str, y: &str, z: &str) -> String {
        match self {
            Self::Rust if x.starts_with('-') => format!("({x}).mul_add({y}, {z})"),
            Self::Rust => format!("{x}.mul_add({y}, {z})"),
            Self::Wgsl => format!("fma({x}, {y}, {z})"),
        }
    }
    fn sqrt(self, x: &str) -> String {
        match self {
            Self::Rust => format!("{x}.sqrt()"),
            Self::Wgsl => format!("sqrt({x})"),
        }
    }
    fn less(self, x: &str, y: &str) -> String {
        match self {
            Self::Rust => format!("{x}.lt({y})"),
            Self::Wgsl => format!("{x} < {y}"),
        }
    }
    fn select(self, mask: &str, yes: &str, no: &str) -> String {
        match self {
            Self::Rust => format!("V::select({mask}, {yes}, {no})"),
            Self::Wgsl => format!("select({no}, {yes}, {mask})"),
        }
    }
}

/// Body of a kernel: `let` statements that turn the names in `inputs` into the returned
/// output expressions. With `fuse`, products and sums become fused multiply-adds.
pub fn body(
    p: &Program,
    inputs: &[String],
    fuse: bool,
    language: Dialect,
) -> (String, Vec<String>) {
    let fused = if fuse {
        fusions(p)
    } else {
        vec![None; p.ops.len()]
    };
    let absorbed: Vec<bool> = {
        let mut a = vec![false; p.ops.len()];
        fused.iter().flatten().for_each(|&m| a[m as usize] = true);
        a
    };
    let name = |k: u32| match p.ops[k as usize] {
        Op::Input(n) => inputs[n as usize].clone(),
        _ => format!("x{k}"),
    };
    let mut s = String::new();
    for (k, &op) in p.ops.iter().enumerate() {
        if absorbed[k] || matches!(op, Op::Input(_)) {
            continue;
        }
        let factors = |m: u32| match p.ops[m as usize] {
            Op::Mul(a, b) => (name(a), name(b)),
            _ => (name(m), language.constant(1, 1)),
        };
        let e = match (op, fused[k]) {
            (Op::Add(a, b), Some(m)) => {
                let (x, y) = factors(m);
                language.fused(&x, &y, &name(if a == m { b } else { a }))
            }
            (Op::Sub(a, b), Some(m)) if a == m => {
                let (x, y) = factors(m);
                language.fused(&x, &y, &format!("-{}", name(b)))
            }
            (Op::Sub(a, _), Some(m)) => {
                let (x, y) = factors(m);
                language.fused(&format!("-{x}"), &y, &name(a))
            }
            (Op::Input(_), _) => continue,
            (Op::Const(n, d), _) => language.constant(n, d),
            (Op::Add(a, b), None) => format!("{} + {}", name(a), name(b)),
            (Op::Sub(a, b), None) => format!("{} - {}", name(a), name(b)),
            (Op::Mul(a, b), _) => format!("{} * {}", name(a), name(b)),
            (Op::Div(a, b), _) => format!("{} / {}", name(a), name(b)),
            (Op::Neg(a), _) => format!("-{}", name(a)),
            (Op::Sqrt(a), _) => language.sqrt(&name(a)),
            (Op::Lt(a, b), _) => language.less(&name(a), &name(b)),
            (Op::Select(m, a, b), _) => language.select(&name(m), &name(a), &name(b)),
        };
        let _ = writeln!(s, "        let x{k} = {e};");
    }
    (s, p.outputs.iter().map(|&o| name(o)).collect())
}
