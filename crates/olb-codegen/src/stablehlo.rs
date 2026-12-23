// SPDX-License-Identifier: GPL-3.0-or-later
//! A whole time step as a tensor program in StableHLO, the input language of XLA and other
//! tensor compilers (SPECS.md, section 5.1).
//!
//! The box is periodic along every axis; walls are cells of a mask that send every population
//! back. Populations are stored as `f_i − t_i`, as everywhere in openlb-rs. The operations are
//! those of the exact kernels. A compiler that fuses or reorders them rounds differently.

use crate::{collision, optimise};
use olb_core::Float;
use olb_core::trace::{Expr, Op, Program};
use olb_descriptor::NavierStokes;
use olb_dynamics::Collision;
use std::fmt::Write;

/// Names of the scalar arguments, in their order after the populations and the mask.
pub const SCALARS: [&str; 7] = [
    "force_x",
    "force_y",
    "force_z",
    "omega",
    "smagorinsky",
    "magic",
    "average_rho",
];

struct Types {
    /// Number, one per cell.
    field: String,
    /// Truth value, one per cell.
    mask: String,
    /// A single number.
    scalar: String,
}

impl Types {
    fn new<R: Float>(size: [usize; 3]) -> Self {
        let [x, y, z] = size;
        Self {
            field: tensor::<R>(size),
            mask: format!("tensor<{x}x{y}x{z}xi1>"),
            scalar: format!("tensor<{}>", R::NAME),
        }
    }
}

fn tensor<R: Float>([x, y, z]: [usize; 3]) -> String {
    format!("tensor<{x}x{y}x{z}x{}>", R::NAME)
}

/// The bits of a number, so that no printing can round it.
fn bits<R: Float>(v: R) -> String {
    let mut bytes = Vec::new();
    v.write_le(&mut bytes);
    let digits: String = bytes.iter().rev().map(|b| format!("{b:02X}")).collect();
    format!("0x{digits}")
}

/// One line per statement of the program; returns the names of its outputs.
fn collide<R: Float>(s: &mut String, p: &Program, inputs: &[String], t: &Types) -> Vec<String> {
    let name = |k: u32| match p.ops[k as usize] {
        Op::Input(n) => format!("%{}", inputs[n as usize]),
        _ => format!("%x{k}"),
    };
    for (k, &op) in p.ops.iter().enumerate() {
        let two = |f: &str, a, b| format!("{f} {}, {} : {}", name(a), name(b), t.field);
        let one = |f: &str, a| format!("{f} {} : {}", name(a), t.field);
        let e = match op {
            Op::Input(_) => continue,
            Op::Const(n, d) => {
                let v = bits(R::from_ratio(n, d));
                format!("constant dense<{v}> : {}", t.field)
            }
            Op::Add(a, b) => two("add", a, b),
            Op::Sub(a, b) => two("subtract", a, b),
            Op::Mul(a, b) => two("multiply", a, b),
            Op::Div(a, b) => two("divide", a, b),
            Op::Neg(a) => one("negate", a),
            Op::Sqrt(a) => one("sqrt", a),
            Op::Lt(a, b) => {
                let (a, b) = (name(a), name(b));
                let (f, m) = (&t.field, &t.mask);
                format!("compare LT, {a}, {b} : ({f}, {f}) -> {m}")
            }
            Op::Select(m, a, b) => select(&name(m), &name(a), &name(b), t),
        };
        let _ = writeln!(s, "    %x{k} = stablehlo.{e}");
    }
    p.outputs.iter().map(|&o| name(o)).collect()
}

fn select(mask: &str, yes: &str, no: &str, t: &Types) -> String {
    format!("select {mask}, {yes}, {no} : {}, {}", t.mask, t.field)
}

/// Move a field by one cell along `axis`, around the end; returns the name of the result.
fn shift<R: Float>(
    s: &mut String,
    from: &str,
    name: &str,
    axis: usize,
    up: bool,
    size: [usize; 3],
) -> String {
    let n = size[axis];
    // the part that comes first afterwards begins here
    let cut = if up { n - 1 } else { 1 };
    let whole = tensor::<R>(size);
    let mut part = |label: &str, begin: usize, end: usize| {
        let ranges: [String; 3] = std::array::from_fn(|d| match d == axis {
            true => format!("{begin}:{end}"),
            false => format!("0:{}", size[d]),
        });
        let kind = tensor::<R>(std::array::from_fn(|d| {
            if d == axis { end - begin } else { size[d] }
        }));
        let name = format!("%{name}_{axis}{label}");
        let _ = writeln!(
            s,
            "    {name} = stablehlo.slice {from} [{}] : ({whole}) -> {kind}",
            ranges.join(", ")
        );
        (name, kind)
    };
    let ((a, first), (b, second)) = (part("a", cut, n), part("b", 0, cut));
    let result = format!("%{name}_{axis}");
    let _ = writeln!(
        s,
        "    {result} = stablehlo.concatenate {a}, {b}, dim = {axis} : ({first}, {second}) -> {whole}"
    );
    result
}

/// A module with the function `main`, as XLA wants to call it: collide, send populations back at walls, stream.
///
/// Arguments: the populations `f0`, `f1`, …, one tensor of `size` each; `solid`, a mask of the
/// wall cells; then the numbers in [`SCALARS`]. Results: the populations after the step. A
/// flat lattice has a last axis of size 1.
/// `average_rho` is the mean density of the fluid cells before the last step, 1 at the start;
/// only `ConstRhoBgk` reads it, and the caller has to compute it.
pub fn step<R: Float, K: Collision<Expr>, D: NavierStokes>(size: [usize; 3]) -> String {
    let mut p = collision::<K, D>(false);
    // density and velocity of the cell are not asked for
    p.outputs.truncate(D::Q);
    let p = optimise(&p);
    let t = Types::new::<R>(size);
    let mut inputs: Vec<String> = (0..D::Q).map(|i| format!("f{i}")).collect();
    let mut arguments: Vec<String> = inputs
        .iter()
        .map(|f| format!("%{f}: {}", t.field))
        .collect();
    arguments.push(format!("%solid: {}", t.mask));
    arguments.extend(SCALARS.map(|n| format!("%{n}: {}", t.scalar)));
    let results = vec![t.field.as_str(); D::Q].join(", ");
    let mut s = format!(
        "// {} on {} populations, generated by olb-codegen\nmodule @openlb_rs {{\n  \
         func.func public @main({}) -> ({results}) {{\n",
        K::NAME,
        D::Q,
        arguments.join(", "),
    );
    for (k, n) in SCALARS.iter().enumerate() {
        let used = |op: &Op| *op == Op::Input((D::Q + k) as u32);
        if p.ops.iter().any(used) {
            let _ = writeln!(
                s,
                "    %{n}_all = stablehlo.broadcast_in_dim %{n}, dims = [] : ({}) -> {}",
                t.scalar, t.field
            );
        }
        inputs.push(format!("{n}_all"));
    }
    let after = collide::<R>(&mut s, &p, &inputs, &t);
    let mut out = Vec::new();
    for (i, yes) in after.iter().enumerate() {
        let back = format!("%f{}", D::OPPOSITE[i]);
        let e = select("%solid", &back, yes, &t);
        let _ = writeln!(s, "    %c{i} = stablehlo.{e}");
        let mut now = format!("%c{i}");
        for axis in (0..D::D).filter(|&d| D::C[i][d] != 0 && size[d] > 1) {
            let up = D::C[i][axis] > 0;
            now = shift::<R>(&mut s, &now, &format!("s{i}"), axis, up, size);
        }
        out.push(now);
    }
    let _ = writeln!(s, "    return {} : {results}\n  }}\n}}", out.join(", "));
    s
}
