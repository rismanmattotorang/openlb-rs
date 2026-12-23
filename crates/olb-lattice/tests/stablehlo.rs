// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: the generated tensor program does the same steps as the solver, bit by bit. A small
//! interpreter runs its text; no tensor compiler is involved.
use olb_cell::Params;
use olb_codegen::stablehlo::{self, SCALARS};
use olb_core::Float;
use olb_core::trace::Expr;
use olb_descriptor::{D2Q9, D3Q19};
use olb_dynamics::{Bgk, Collision, ConstRhoBgk, ForcedTrt, Guo, Rlb, SmagorinskyBgk, Trt};
use olb_lattice::{BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, SuperLattice};
use std::collections::HashMap;

struct Tensor<R> {
    size: [usize; 3],
    values: Vec<R>,
}

fn cells([x, y, z]: [usize; 3]) -> impl Iterator<Item = [usize; 3]> {
    (0..x).flat_map(move |i| (0..y).flat_map(move |j| (0..z).map(move |k| [i, j, k])))
}

/// The size in a type such as `tensor<4x5x1xf64>`.
fn size_of(kind: &str) -> [usize; 3] {
    let inner = kind.trim().strip_prefix("tensor<").unwrap();
    let numbers = inner.split('x').take(3).map(|n| n.parse().unwrap());
    numbers.collect::<Vec<_>>().try_into().unwrap()
}

/// Run the function `main` of a module. Masks are numbers, 1 for true.
fn interpret<R: Float>(text: &str, mut all: HashMap<String, Tensor<R>>) -> Vec<Vec<R>> {
    for line in text.lines().map(str::trim) {
        if let Some(names) = line.strip_prefix("return ") {
            let names = names.split(" : ").next().unwrap().split(", ");
            return names.map(|n| all[n].values.clone()).collect();
        }
        let Some((name, e)) = line.split_once(" = stablehlo.") else {
            continue;
        };
        let (op, rest) = e.split_once(' ').unwrap();
        let (arguments, kind) = rest.split_once(" : ").unwrap();
        let result = kind.rsplit("-> ").next().unwrap();
        // the last type is that of the result, also for `select`
        let size = size_of(&result[result.rfind("tensor<").unwrap()..]);
        let names: Vec<&str> = arguments.split(", ").collect();
        let given = |k: usize| {
            let t = &all[names[k]];
            assert_eq!(t.size, size, "{line}");
            &t.values
        };
        let two = |f: fn(R, R) -> R| -> Vec<R> {
            let pairs = given(0).iter().zip(given(1));
            pairs.map(|(&a, &b)| f(a, b)).collect()
        };
        let truth = |b: bool| if b { R::one() } else { R::zero() };
        let values: Vec<R> = match op {
            "constant" => {
                let hex = arguments.strip_prefix("dense<0x").unwrap();
                let hex = hex.strip_suffix('>').unwrap();
                assert_eq!(hex.len(), 2 * R::BYTES);
                let byte = |k: usize| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap();
                let bytes: Vec<u8> = (0..R::BYTES).rev().map(byte).collect();
                vec![R::read_le(&bytes).unwrap(); size.iter().product()]
            }
            "broadcast_in_dim" => {
                vec![all[names[0]].values[0]; size.iter().product()]
            }
            "add" => two(|a, b| a + b),
            "subtract" => two(|a, b| a - b),
            "multiply" => two(|a, b| a * b),
            "divide" => two(|a, b| a / b),
            "negate" => given(0).iter().map(|&a| -a).collect(),
            "sqrt" => given(0).iter().map(|&a| a.sqrt()).collect(),
            "compare" => {
                assert_eq!(names[0], "LT");
                let pairs = given(1).iter().zip(given(2));
                pairs.map(|(a, b)| truth(a < b)).collect()
            }
            "select" => {
                let choices = given(0).iter().zip(given(1).iter().zip(given(2)));
                let one = |(&m, (&a, &b)): (&R, (&R, &R))| if m == R::one() { a } else { b };
                choices.map(one).collect()
            }
            "slice" => {
                let (from, ranges) = arguments.split_once(" [").unwrap();
                let t = &all[from];
                let ranges = ranges.strip_suffix(']').unwrap().split(", ");
                let begin: Vec<usize> = (ranges.zip(t.size).zip(size))
                    .map(|((r, whole), part)| {
                        let (a, b) = r.split_once(':').unwrap();
                        let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
                        assert!(a < b && b <= whole && b - a == part, "{line}");
                        a
                    })
                    .collect();
                let at = |[x, y, z]: [usize; 3]| {
                    let (x, y, z) = (x + begin[0], y + begin[1], z + begin[2]);
                    t.values[(x * t.size[1] + y) * t.size[2] + z]
                };
                cells(size).map(at).collect()
            }
            "concatenate" => {
                let axis: usize = names[2].strip_prefix("dim = ").unwrap().parse().unwrap();
                let (a, b) = (&all[names[0]], &all[names[1]]);
                assert_eq!(a.size[axis] + b.size[axis], size[axis], "{line}");
                let at = |mut r: [usize; 3]| {
                    let t = if r[axis] < a.size[axis] {
                        a
                    } else {
                        r[axis] -= a.size[axis];
                        b
                    };
                    t.values[(r[0] * t.size[1] + r[1]) * t.size[2] + r[2]]
                };
                cells(size).map(at).collect()
            }
            _ => panic!("operation {op}"),
        };
        assert_eq!(values.len(), size.iter().product::<usize>());
        let old = all.insert(name.into(), Tensor { size, values });
        assert!(old.is_none(), "{name} is defined twice");
    }
    panic!("the function does not return");
}

fn same_steps<R: Float, K: Collision<Expr>, D: BulkKernels<R>>(
    model: Model,
    forced: bool,
    size: [usize; 3],
) {
    let spec = LatticeSpec {
        size,
        periodic: [true; 3],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size,
        }],
    };
    let mut params = Params::new(R::from_f64(1.7));
    params.smagorinsky = R::from_f64(0.14);
    params.magic = R::from_f64(0.1875);
    let kernel = D::kernel(model, forced).unwrap();
    let mut l = SuperLattice::<R, D>::with_kernel(kernel, spec.clone(), params).unwrap();
    // a wall across the box and a step on it
    let solid = |r: [i32; 3]| r[1] == 0 || (r[0] < 2 && r[1] < 3);
    l.set_dynamics(|r| {
        Some(if solid(r) {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    l.define_equilibrium(|r| {
        let wave =
            |k: usize| 0.05 * (1.3 * f64::from(r[k]) + 0.4 * f64::from(r[(k + 1) % 3])).sin();
        let u = std::array::from_fn(|d| R::from_f64(if d < D::D { wave(d) } else { 0.0 }));
        (R::from_f64(1.0 + 0.1 * wave(0)), u)
    });
    let force: [R; 3] = std::array::from_fn(|d| {
        let g = [1e-4, -2e-4, 5e-5][d];
        R::from_f64(if forced && d < D::D { g } else { 0.0 })
    });
    if forced {
        l.define_force(|_| force);
    }
    l.initialize();
    let text = stablehlo::step::<R, K, D>(size);
    let now = |l: &SuperLattice<R, D>| -> Vec<Vec<R>> {
        let all: Vec<_> = spec.iter().map(|r| l.populations(r).unwrap()).collect();
        let one = |i: usize| all.iter().map(|p| p.as_ref()[i]).collect();
        (0..D::Q).map(one).collect()
    };
    let mut pops = now(&l);
    for step in 0..20 {
        let mut given = HashMap::new();
        for (i, values) in pops.into_iter().enumerate() {
            given.insert(format!("%f{i}"), Tensor { size, values });
        }
        let mask = spec
            .iter()
            .map(|r| if solid(r) { R::one() } else { R::zero() });
        let values = mask.collect();
        given.insert("%solid".into(), Tensor { size, values });
        let [x, y, z] = force;
        let numbers = [
            x,
            y,
            z,
            params.omega,
            params.smagorinsky,
            params.magic,
            // what the last step found; only ConstRhoBgk reads it
            if step == 0 {
                R::one()
            } else {
                R::from_f64(l.statistics().average_rho)
            },
        ];
        for (n, v) in SCALARS.iter().zip(numbers) {
            let values = vec![v];
            given.insert(
                format!("%{n}"),
                Tensor {
                    size: [1; 3],
                    values,
                },
            );
        }
        pops = interpret(&text, given);
        l.step();
        let bits = |all: &[Vec<R>]| -> Vec<u64> {
            let flat = all.iter().flatten();
            flat.map(|v| v.to_f64().to_bits()).collect()
        };
        assert!(
            bits(&pops) == bits(&now(&l)),
            "{} {} {} step {step}",
            K::NAME,
            D::NAME,
            R::NAME
        );
    }
}

#[test]
fn tensor_programs_in_lock_step() {
    same_steps::<f64, Bgk, D2Q9>(Model::Bgk, false, [7, 9, 1]);
    same_steps::<f64, Trt, D2Q9>(Model::Trt, false, [7, 9, 1]);
    same_steps::<f64, Guo<Bgk>, D2Q9>(Model::Bgk, true, [7, 9, 1]);
    same_steps::<f64, Bgk, D3Q19>(Model::Bgk, false, [5, 7, 6]);
    same_steps::<f32, Bgk, D3Q19>(Model::Bgk, false, [5, 7, 6]);
    same_steps::<f64, SmagorinskyBgk, D3Q19>(Model::SmagorinskyBgk, false, [5, 7, 6]);
    same_steps::<f64, Rlb, D2Q9>(Model::Rlb, false, [7, 9, 1]);
    same_steps::<f64, ForcedTrt, D2Q9>(Model::Trt, true, [7, 9, 1]);
    same_steps::<f64, Guo<SmagorinskyBgk>, D3Q19>(Model::SmagorinskyBgk, true, [5, 7, 6]);
    same_steps::<f64, ConstRhoBgk, D2Q9>(Model::ConstRhoBgk, false, [7, 9, 1]);
}
