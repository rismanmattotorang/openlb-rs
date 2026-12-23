// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: a refined grid equals OpenLB bitwise. Then a flow with a known solution across the rim.
use olb_cell::Params;
use olb_descriptor::{D2Q9, D3Q19};
use olb_lattice::{
    BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, RefineError, Refined, SuperLattice,
    finer_omega,
};
use olb_testkit::{Golden, Hash, at};

fn lattice<D: BulkKernels<f64>>(
    size: [usize; 3],
    periodic: [bool; 3],
    parts: usize,
    omega: f64,
    force: bool,
) -> SuperLattice<f64, D> {
    let cut = |k: usize| k * size[0] / parts;
    let blocks = (0..parts)
        .map(|k| BlockSpec {
            origin: [cut(k) as i32, 0, 0],
            size: [cut(k + 1) - cut(k), size[1], size[2]],
        })
        .collect();
    let spec = LatticeSpec {
        size,
        periodic,
        blocks,
    };
    let kernel = D::kernel(Model::Bgk, force).unwrap();
    let mut l = SuperLattice::with_kernel(kernel, spec, Params::new(omega)).unwrap();
    l.set_dynamics(|_| Some(DynamicsId::BULK));
    l
}

fn lock_step<D: BulkKernels<f64>>(parts: usize) {
    let g = Golden::load(&format!("refined/{}/box", D::NAME));
    let v = |key: &str| -> [i32; 3] { std::array::from_fn(|d| g.one(key).int(d) as i32) };
    let (size, mut from, to) = (v("size"), v("from"), v("to"));
    let flat = D::D == 2;
    if flat {
        from[2] = 0;
    }
    let omegas: Vec<f64> = g.all("omega").map(|l| l.real(0)).collect();
    let start = |shift: i32| {
        move |r: [i32; 3]| {
            let p = [r[0] + shift, r[1], r[2]];
            let u = |d: usize| {
                if d < D::D {
                    -0.03 + 0.06 * at(p, 1 + d as u64)
                } else {
                    0.0
                }
            };
            (0.995 + 0.01 * at(p, 0), std::array::from_fn(u))
        }
    };
    let whole = size.map(|n| n as usize);
    let mut coarse = lattice::<D>(whole, [true, true, !flat], parts, omegas[0], false);
    coarse.define_equilibrium(start(0));
    coarse.initialize();
    let half = |d: usize| (to[d] - from[d]) as usize * if d < D::D { 2 } else { 1 };
    let mut fine = lattice::<D>(
        std::array::from_fn(half),
        [false; 3],
        parts,
        omegas[1],
        false,
    );
    fine.define_equilibrium(start(100));
    fine.initialize();
    let mut l = Refined::like_upstream(coarse);
    l.refine(fine, from, to).unwrap();
    for step in 0..=20 {
        if step > 0 {
            l.step(|_, _| ());
        }
        for (k, key) in ["coarse", "fine"].into_iter().enumerate() {
            let level = l.level(k);
            let end = level.spec().size;
            let mut h = Hash::default();
            for r in level.spec().iter() {
                let skip = if k == 0 {
                    (0..3).all(|d| r[d] >= from[d] && r[d] < to[d])
                } else {
                    (0..D::D).any(|d| r[d] < 2 || r[d] >= end[d] as i32 - 2)
                };
                if !skip {
                    let pops = level.populations(r).unwrap();
                    pops.as_ref().iter().for_each(|&f| h.add(f));
                }
            }
            let want = g.all(key).find(|l| l.int(0) == step).unwrap();
            assert_eq!(
                h.0,
                want.bits(1),
                "{} {key} step {step}, {parts} blocks",
                D::NAME
            );
        }
    }
}

#[test]
fn boxes_in_lock_step() {
    for parts in [1, 2] {
        lock_step::<D2Q9>(parts);
        lock_step::<D3Q19>(parts);
    }
}

/// A driven channel whose lower half has two finer grids at the wall. The exact profile is a
/// parabola; the rim must not show.
/// Returns the largest error over the largest velocity.
fn layered_channel(start: fn(SuperLattice<f64, D2Q9>) -> Refined<f64, D2Q9>) -> f64 {
    let (nx, ny, omega, g) = (8usize, 24usize, 1.2, 1e-6);
    let grid = |k: usize, size: [usize; 3], omega: f64| {
        let mut l = lattice::<D2Q9>(size, [true, false, false], 1, omega, true);
        // the wall is as thick on every grid: one coarse cell
        l.set_dynamics(|r| {
            let wall = r[1] < 1 << k || (k == 0 && r[1] == ny as i32 - 1);
            wall.then_some(DynamicsId::BOUNCE_BACK)
        });
        l.define_equilibrium(|_| (1.0, [0.0; 3]));
        l.define_force(|_| [g / f64::from(1 << k), 0.0, 0.0]);
        l.initialize();
        l
    };
    let mut l = start(grid(0, [nx, ny, 1], omega));
    let end = nx as i32;
    let second = finer_omega(omega);
    l.refine(grid(1, [2 * nx, 20, 1], second), [0; 3], [end, 10, 1])
        .unwrap();
    let third = finer_omega(second);
    l.refine(grid(2, [4 * nx, 20, 1], third), [0; 3], [2 * end, 10, 1])
        .unwrap();
    assert_eq!(l.len(), 3);
    for _ in 0..20_000 {
        l.step(|_, _| ());
    }
    let viscosity = (1.0 / omega - 0.5) / 3.0;
    let height = ny as f64 - 2.0;
    let mut worst = 0.0f64;
    for (k, rows) in [(0, 10..ny as i32 - 1), (1, 10..18), (2, 4..18)] {
        for y in rows {
            // height over the wall in coarse cells
            let s = (f64::from(y) + 0.5) / f64::from(1 << k) - 1.0;
            let exact = g / (2.0 * viscosity) * s * (height - s);
            let u = l.level(k).rho_u([3, y, 0]).1[0];
            worst = worst.max((u - exact).abs() / (g / (8.0 * viscosity) * height * height));
        }
    }
    worst
}

#[test]
#[ignore = "physics"]
fn channel_with_fine_layers_at_the_wall() {
    let ours = layered_channel(Refined::new);
    let upstream = layered_channel(Refined::like_upstream);
    println!("largest error: {ours:.2e}, upstream's variant {upstream:.2e}");
    assert!(ours < 0.005);
    // F39: the layer between the grids has neither force nor viscosity there
    assert!(upstream > 0.1);
}

#[test]
fn parts_that_do_not_fit() {
    let grid = |size| lattice::<D2Q9>(size, [true, true, false], 1, 1.0, false);
    let mut l = Refined::new(grid([12, 12, 1]));
    let thin = l.refine(grid([6, 12, 1]), [2, 2, 0], [5, 8, 1]);
    assert!(matches!(thin, Err(RefineError::Part(..))));
    let outside = l.refine(grid([12, 12, 1]), [8, 2, 0], [14, 8, 1]);
    assert!(matches!(outside, Err(RefineError::Part(..))));
    let size = l.refine(grid([6, 6, 1]), [2, 2, 0], [8, 8, 1]);
    assert!(matches!(size, Err(RefineError::Size([12, 12, 1]))));
    assert!(l.refine(grid([12, 12, 1]), [2, 2, 0], [8, 8, 1]).is_ok());
}

#[test]
fn edges_that_cannot_be_coupled() {
    let grid = |size, endless| lattice::<D2Q9>(size, [endless, false, false], 1, 1.0, false);
    let mut l = Refined::new(grid([12, 12, 1], true));
    let ends = l.refine(grid([24, 12, 1], false), [0, 0, 0], [12, 6, 1]);
    assert!(matches!(ends, Err(RefineError::Periodic(0))));
    // something other than fluid or a wall on the rim, here the edge of another part
    let fine = || grid([12, 12, 1], false);
    l.refine(fine(), [2, 2, 0], [8, 8, 1]).unwrap();
    let edge = l.refine(fine(), [1, 4, 0], [7, 10, 1]);
    assert!(matches!(edge, Err(RefineError::Boundary(_))));
}
