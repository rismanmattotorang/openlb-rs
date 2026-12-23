// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: the two-phase models equal OpenLB SISD bitwise.
use olb_cell::{LocalCell, Params};
use olb_couplings::{FreeEnergy, FreeEnergySettings, Potential, ShanChen, ShanChenSettings};
use olb_descriptor::*;
use olb_dynamics::two_phase::{order_parameter, shan_chen};
use olb_lattice::{
    BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, Order, OrderParameter, ShanChenBgk,
    SuperLattice,
};
use olb_testkit::{Golden, Hash, assert_bits, at};

fn collide<D: NavierStokes>() {
    for model in ["shan_chen", "free_energy"] {
        let g = Golden::load(&format!("phases/{}/{model}", D::NAME));
        let (inputs, outputs, stats) = (g.all("in"), g.all("out"), g.all("stat"));
        let mut n = 0;
        for (((s, i), o), st) in g.all("sample").zip(inputs).zip(outputs).zip(stats) {
            let v = i.reals();
            let mut cell = LocalCell::<f64, D>::new(D::pops(|k| v[k]));
            cell.velocity = [s.real(3), s.real(4), s.real(5)];
            cell.force = [s.real(6), s.real(7), s.real(8)];
            let stat = if model == "shan_chen" {
                shan_chen(&mut cell, s.real(0))
            } else {
                order_parameter(&mut cell, s.real(0), s.real(1), s.real(2))
            };
            let what = format!("{} {model} sample {n}", D::NAME);
            assert_bits(&what, cell.pops.as_ref(), &o.reals());
            assert_bits(&what, &[stat.rho, stat.u_sqr], &st.reals());
            n += 1;
        }
        assert_eq!(n, 24);
    }
}

fn hash<D: Descriptor>(l: &SuperLattice<f64, D>) -> u64 {
    let mut h = Hash::default();
    for r in l.spec().iter() {
        let pops = l.populations(r).unwrap();
        pops.as_ref().iter().for_each(|&v| h.add(v));
    }
    h.0
}

/// A periodic box cut into blocks.
fn spec(g: &Golden, parts: [usize; 3]) -> LatticeSpec {
    let size: [usize; 3] = std::array::from_fn(|d| g.one("size").int(d) as usize);
    let cut = |d: usize, k: usize| k * size[d] / parts[d];
    let mut blocks = Vec::new();
    for x in 0..parts[0] {
        for y in 0..parts[1] {
            for z in 0..parts[2] {
                let k = [x, y, z];
                blocks.push(BlockSpec {
                    origin: std::array::from_fn(|d| cut(d, k[d]) as i32),
                    size: std::array::from_fn(|d| cut(d, k[d] + 1) - cut(d, k[d])),
                });
            }
        }
    }
    LatticeSpec {
        size,
        periodic: [true, true, size[2] > 1],
        blocks,
    }
}

/// `rounded` compares the numbers to rounding instead of their bits.
fn compare<D: Descriptor>(
    g: &Golden,
    what: &str,
    keys: [&str; 2],
    step: i64,
    l: &SuperLattice<f64, D>,
    rounded: bool,
) {
    let line = g.all(keys[0]).find(|k| k.int(0) == step).unwrap();
    if step == 1 || step == 20 {
        let skip = if step == 1 { 0 } else { l.spec().cells() };
        for (r, want) in l.spec().iter().zip(g.all(keys[1]).skip(skip)) {
            let (pops, want) = (l.populations(r).unwrap(), want.reals());
            let what = format!("{what} {} step {step} cell {r:?}", keys[0]);
            if rounded {
                let near = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
                assert!(pops.as_ref().iter().zip(&want).all(near), "{what}");
            } else {
                assert_bits(&what, pops.as_ref(), &want);
            }
        }
    }
    if !rounded {
        assert_eq!(hash(l), line.bits(1), "{what}: {}, step {step}", keys[0]);
    }
}

fn single<D: BulkKernels<f64>>(case: &str, potential: Potential, strength: f64) {
    let what = format!("phases/{}/{case}", D::NAME);
    // no standard fixes the last bit of the exponential function, so OpenLB records other
    // bits with another maths library (F43)
    let rounded = potential == Potential::ShanChen94;
    let g = Golden::load(&what);
    let run = |parts, check: bool| {
        let p = Params::new(g.one("omega").real(0));
        let mut l =
            SuperLattice::<f64, D>::with_kernel(Box::new(ShanChenBgk), spec(&g, parts), p).unwrap();
        l.order = if check {
            Order::Upstream
        } else {
            Order::Deterministic
        };
        l.set_dynamics(|_| Some(DynamicsId::BULK));
        let (low, high) = (g.one("range").real(0), g.one("range").real(1));
        l.define_equilibrium(|r| (low + (high - low) * at(r, 0), [0.0; 3]));
        l.initialize();
        let e = g.one("external");
        let settings = ShanChenSettings {
            potential,
            strength,
            wall: 0.0,
            external: [e.real(0), e.real(1), e.real(2)],
        };
        let mut coupling = ShanChen::new(&l, settings);
        for step in 0..=20 {
            if step > 0 {
                // the first step of the recorder sees neither force nor velocity
                l.step();
                coupling.apply(&mut l).unwrap();
            }
            if check {
                compare(&g, &what, ["step", "f"], step, &l, rounded);
            }
        }
        hash(&l)
    };
    let one = run([1; 3], true);
    let z = if D::D == 3 { 2 } else { 1 };
    for parts in [[2, 1, 1], [2, 3, z]] {
        assert_eq!(run(parts, false), one, "{what} on {parts:?} blocks");
    }
}

fn two_fluids<D: BulkKernels<f64>>() {
    let what = format!("phases/{}/free_energy_box", D::NAME);
    let g = Golden::load(&what);
    let v = g.one("parameters");
    let settings = FreeEnergySettings {
        alpha: v.real(0),
        kappa1: v.real(1),
        kappa2: v.real(2),
        angle: 0.0,
        external: [[0.0; 3]; 2],
    };
    let run = |parts, check: bool| {
        let p = Params::new(g.one("omega").real(0));
        let mut flow = SuperLattice::<f64, D>::with_kernel(
            D::kernel(Model::Bgk, true).unwrap(),
            spec(&g, parts),
            p,
        )
        .unwrap();
        let kernel = Box::new(OrderParameter {
            mobility: v.real(3),
        });
        let mut order = SuperLattice::<f64, D>::with_kernel(kernel, spec(&g, parts), p).unwrap();
        for l in [&mut flow, &mut order] {
            l.order = if check {
                Order::Upstream
            } else {
                Order::Deterministic
            };
            l.set_dynamics(|_| Some(DynamicsId::BULK));
        }
        flow.define_equilibrium(|r| (0.99 + 0.02 * at(r, 0), [0.0; 3]));
        order.define_equilibrium(|r| (-0.8 + 1.6 * at(r, 1), [0.0; 3]));
        flow.initialize();
        order.initialize();
        let mut coupling = FreeEnergy::new(&flow, settings).unwrap();
        for step in 0..=20 {
            if step > 0 {
                flow.step();
                order.step();
                coupling.apply(&mut flow, &mut order).unwrap();
            }
            if check {
                compare(&g, &what, ["flow", "f"], step, &flow, false);
                compare(&g, &what, ["order", "h"], step, &order, false);
            }
        }
        [hash(&flow), hash(&order)]
    };
    let one = run([1; 3], true);
    let z = if D::D == 3 { 2 } else { 1 };
    for parts in [[2, 1, 1], [2, 3, z]] {
        assert_eq!(run(parts, false), one, "{what} on {parts:?} blocks");
    }
}

#[test]
fn collisions() {
    collide::<D2Q9>();
    collide::<D3Q19>();
}

#[test]
fn pseudopotential() {
    let cs = Potential::CarnahanStarling {
        a: 1.0,
        b: 4.0,
        temperature: 0.7,
    };
    single::<D2Q9>("shan_chen_94", Potential::ShanChen94, -120.0);
    single::<D3Q19>("shan_chen_94", Potential::ShanChen94, -120.0);
    single::<D2Q9>("carnahan_starling", cs, -1.0);
    single::<D3Q19>("carnahan_starling", cs, -1.0);
}

#[test]
fn free_energy() {
    two_fluids::<D2Q9>();
    two_fluids::<D3Q19>();
}
