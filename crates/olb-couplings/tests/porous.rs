// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: the homogenised model equals OpenLB SISD bitwise.
use olb_cell::{Cell, LocalCell, Params};
use olb_descriptor::*;
use olb_dynamics::porous::{homogenised, homogenised_drag, homogenised_rho_u};
use olb_lattice::{
    BlockSpec, BulkKernels, DynamicsId, Homogenised, LatticeSpec, Order, SuperLattice,
};
use olb_testkit::{Golden, Hash, assert_bits, at};

fn collide<D: NavierStokes>() {
    let g = Golden::load(&format!("porous/{}/hlbm", D::NAME));
    let mut n = 0;
    for (((s, i), o), st) in (g.all("sample").zip(g.all("in")))
        .zip(g.all("out"))
        .zip(g.all("stat"))
    {
        let v = i.reals();
        let mut cell = LocalCell::<f64, D>::new(D::pops(|k| v[k]));
        cell.velocity = [s.real(2), s.real(3), s.real(4)];
        let porosity = s.real(1);
        let (rho, mean) = homogenised_rho_u(&cell, porosity);
        let drag = homogenised_drag(&cell, porosity);
        let momentum = |c: &LocalCell<f64, D>, d: usize| -> f64 {
            (0..D::Q).map(|k| c.pop(k) * f64::from(D::C[k][d])).sum()
        };
        let before: [f64; 3] = std::array::from_fn(|d| momentum(&cell, d));
        let stat = homogenised(&mut cell, s.real(0), porosity);
        let what = format!("{} sample {n}", D::NAME);
        assert_bits(&what, cell.pops.as_ref(), &o.reals());
        assert_bits(&what, &[stat.rho, stat.u_sqr], &st.reals());
        for d in 0..D::D {
            // the solid gets what the fluid loses
            let after = momentum(&cell, d);
            assert!((before[d] - after - drag[d]).abs() < 1e-15, "{what}");
            assert!(
                (0.5 * (before[d] + after) / rho - mean[d]).abs() < 1e-15,
                "{what}"
            );
        }
        n += 1;
    }
    assert_eq!(n, 24);
}

fn lock_step<D: BulkKernels<f64>>() {
    let g = Golden::load(&format!("porous/{}/box", D::NAME));
    let size: [usize; 3] = std::array::from_fn(|d| g.one("size").int(d) as usize);
    let spec = LatticeSpec {
        size,
        periodic: [true, true, size[2] > 1],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size,
        }],
    };
    let p = Params::new(g.one("omega").real(0));
    let mut l = SuperLattice::<f64, D>::with_kernel(Box::new(Homogenised), spec, p).unwrap();
    l.order = Order::Upstream;
    l.set_dynamics(|_| Some(DynamicsId::BULK));
    let vector = |r, k: u64| -> [f64; 3] {
        std::array::from_fn(|d| {
            if d < D::D {
                -0.05 + 0.1 * at(r, k + d as u64)
            } else {
                0.0
            }
        })
    };
    l.define_equilibrium(|r| (0.99 + 0.02 * at(r, 0), vector(r, 1)));
    l.define_density(|r| Some(if at(r, 7) < 0.5 { 1.0 } else { at(r, 8) }));
    l.define_velocity(|r| Some(vector(r, 4)));
    l.initialize();
    for step in 0..=20 {
        if step > 0 {
            l.step();
        }
        let mut h = Hash::default();
        for r in l.spec().iter() {
            let pops = l.populations(r).unwrap();
            pops.as_ref().iter().for_each(|&v| h.add(v));
        }
        let line = g.all("step").find(|k| k.int(0) == step).unwrap();
        assert_eq!(h.0, line.bits(1), "{} step {step}", D::NAME);
    }
}

#[test]
fn single_collisions() {
    collide::<D2Q9>();
    collide::<D3Q19>();
}

#[test]
fn boxes_in_lock_step() {
    lock_step::<D2Q9>();
    lock_step::<D3Q19>();
}
