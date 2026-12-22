// SPDX-License-Identifier: GPL-3.0-or-later
//! Shaders without a GPU: naga accepts every one of them, and their statements read the right
//! populations, compute the numbers of the kernel and write them back to the same places.

use olb_codegen::{collision, optimise, wgsl};
use olb_core::Real;
use olb_core::trace::{Expr, Op, Program};
use olb_descriptor::{D2Q9, D3Q15, D3Q19, D3Q27, NavierStokes};
use olb_dynamics::*;
use std::collections::HashMap;

/// A small interpreter for the statements that the emitter prints.
#[derive(Default)]
struct Machine {
    numbers: HashMap<String, f32>,
    masks: HashMap<String, bool>,
}

impl Machine {
    fn number(&self, t: &str) -> f32 {
        let t = t.trim();
        if let Some(v) = self.numbers.get(t) {
            return *v;
        }
        if let Some(rest) = t.strip_prefix('-') {
            return -self.number(rest);
        }
        let digits = t
            .strip_suffix('f')
            .unwrap_or_else(|| panic!("no value {t:?}"));
        digits.parse().unwrap()
    }
    fn assign(&mut self, name: &str, e: &str) {
        let call = |f: &str| {
            let inner = e.strip_prefix(f)?.strip_prefix('(')?.strip_suffix(')')?;
            Some(inner.split(',').map(str::trim).collect::<Vec<_>>())
        };
        if let Some((a, b)) = e.split_once(" < ") {
            self.masks
                .insert(name.into(), self.number(a) < self.number(b));
            return;
        }
        let v = if let Some(a) = call("fma") {
            self.number(a[0])
                .mul_add(self.number(a[1]), self.number(a[2]))
        } else if let Some(a) = call("select") {
            self.number(a[if self.masks[a[2]] { 1 } else { 0 }])
        } else if let Some(a) = call("sqrt") {
            self.number(a[0]).sqrt()
        } else if let [a, op, b] = e.split(' ').collect::<Vec<_>>()[..] {
            let (a, b) = (self.number(a), self.number(b));
            match op {
                "+" => a + b,
                "-" => a - b,
                "*" => a * b,
                "/" => a / b,
                _ => panic!("operator {op}"),
            }
        } else {
            self.number(e)
        };
        self.numbers.insert(name.into(), v);
    }
}

/// The program in single precision.
fn evaluate(p: &Program, inputs: &[f32]) -> Vec<f32> {
    let mut v: Vec<f32> = Vec::new();
    for &op in &p.ops {
        let at = |k: u32| v[k as usize];
        let next = match op {
            Op::Input(n) => inputs[n as usize],
            Op::Const(n, d) => f32::from_ratio(n, d),
            Op::Add(a, b) => at(a) + at(b),
            Op::Sub(a, b) => at(a) - at(b),
            Op::Mul(a, b) => at(a) * at(b),
            Op::Div(a, b) => at(a) / at(b),
            Op::Neg(a) => -at(a),
            Op::Sqrt(a) => at(a).sqrt(),
            Op::Lt(a, b) => f32::from(at(a) < at(b)),
            Op::Select(m, a, b) => at(if at(m) != 0.0 { a } else { b }),
        };
        v.push(next);
    }
    p.outputs.iter().map(|&o| v[o as usize]).collect()
}

/// Cells of the rings, the cell under test and the offset of ring `i`: some places wrap.
const CELLS: usize = 40;
const CELL: usize = 23;
fn offset(i: usize) -> usize {
    (11 * i + 5) % CELLS
}
/// What the function `at` of the shader must compute, and the text that does it.
fn place(i: usize) -> usize {
    i * CELLS + (CELL + offset(i)) % CELLS
}
const AT: &str = "fn at(i: u32, cell: u32) -> u32 {
    let k = cell + u.offset[i / 4u][i % 4u];
    return i * u.cells + select(k, k - u.cells, k >= u.cells);
}";

fn check<K: Collision<Expr>, D: NavierStokes>() {
    for fast in [false, true] {
        let text = wgsl::shader::<K, D>(fast);
        let name = format!("{} D{}Q{} fast {fast}", K::NAME, D::D, D::Q);
        let module = naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), Default::default())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));

        let mut m = Machine::default();
        assert!(text.contains(AT), "{name}");
        // a different value everywhere, so that a wrong place shows
        let mut pops: Vec<f32> = (0..CELLS * D::Q)
            .map(|k| 1e-4 * ((k * 7 + 3) % 1087) as f32 - 0.05)
            .collect();
        let before = pops.clone();
        let mut places: HashMap<String, usize> = HashMap::new();
        let mut inputs: Vec<(String, f32)> = (0..D::Q)
            .map(|i| (format!("f{i}"), pops[place(i)]))
            .collect();
        let parameters = [("force.x", 1e-3), ("force.y", -2e-3), ("force.z", 5e-4)];
        let more = [
            ("omega", 1.7),
            ("smagorinsky", 0.14),
            ("magic", 0.1875),
            ("average_rho", 1.01),
        ];
        for (n, v) in parameters.into_iter().chain(more) {
            inputs.push((format!("u.{n}"), v));
        }
        let values: Vec<f32> = inputs.iter().map(|i| i.1).collect();
        m.numbers.extend(inputs.split_off(D::Q));
        let mut got = vec![f32::NAN; D::Q + 2];
        for line in text.lines().map(str::trim) {
            let line = line.strip_suffix(';').unwrap_or(line);
            if let Some((n, e)) = line.strip_prefix("let x").and_then(|l| l.split_once(" = ")) {
                m.assign(&format!("x{n}"), e);
            } else if let Some((k, e)) = line
                .strip_prefix("let ")
                .and_then(|l| l.split_once(" = at("))
            {
                let i = e.strip_suffix("u, cell)").unwrap().parse().unwrap();
                places.insert(k.into(), place(i));
            } else if let Some((f, e)) = line
                .strip_prefix("let f")
                .and_then(|l| l.split_once(" = pops["))
            {
                let k = places[e.strip_suffix(']').unwrap()];
                m.numbers.insert(format!("f{f}"), pops[k]);
            } else if let Some((k, e)) = line
                .strip_prefix("pops[")
                .and_then(|l| l.split_once("] = "))
            {
                pops[places[k]] = m.number(e);
            } else if let Some(e) = line.strip_prefix("statistic[id.x] = vec2<f32>(") {
                let (a, b) = e.strip_suffix(')').unwrap().split_once(", ").unwrap();
                (got[D::Q], got[D::Q + 1]) = (m.number(a), m.number(b));
            }
        }
        for i in 0..D::Q {
            got[i] = pops[place(i)];
            pops[place(i)] = before[place(i)];
        }
        assert_eq!(pops, before, "{name}: other cells changed");
        // without fusion the program itself rounds the same way
        let program = optimise(&collision::<K, D>(fast));
        let expected = evaluate(&program, &values);
        let scale = expected[..D::Q].iter().fold(0.0f32, |s, v| s.max(v.abs()));
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            let same = if fast {
                (g - e).abs() <= 1e-5 * scale
            } else {
                g.to_bits() == e.to_bits()
            };
            assert!(same, "{name}: output {i}: {g} and {e}");
        }
    }
}

#[test]
fn every_shader_is_valid_and_right() {
    macro_rules! model {
        ($k:ty, $name:literal, $($none:tt)*) => {
            check::<$k, D2Q9>();
            check::<$k, D3Q15>();
            check::<$k, D3Q19>();
            check::<$k, D3Q27>();
        };
    }
    olb_codegen::for_each_model!(model, _);
}
