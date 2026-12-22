// SPDX-License-Identifier: GPL-3.0-or-later
//! P1, the counterpart of `oracle/bench_p1.cpp`: closed box, D3Q19 BGK, bounce-back walls,
//! one block, one thread. Run it through `cargo xtask bench P1`.
use olb_cell::Params;
use olb_core::Float;
use olb_descriptor::D3Q19;
use olb_dynamics::Bgk;
use olb_lattice::{BlockSpec, DynamicsId, LatticeSpec, SuperLattice};
use std::time::Instant;

fn bench<R: Float>(n: usize, steps: usize) -> Result<(), Box<dyn std::error::Error>> {
    let block = BlockSpec {
        origin: [0; 3],
        size: [n; 3],
    };
    let spec = LatticeSpec {
        size: [n; 3],
        periodic: [false; 3],
        blocks: vec![block],
    };
    let mut l = SuperLattice::<R, D3Q19>::new(Bgk, spec, Params::new(R::from_f64(1.25)))?;
    let last = n as i32 - 1;
    l.set_dynamics(|r| {
        let wall = r.iter().any(|&c| c == 0 || c == last);
        Some(if wall {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    l.define_equilibrium(|_| (R::one(), [R::zero(); 3]));
    (0..5).for_each(|_| l.step());
    let mut best = 0.0f64;
    for _ in 0..3 {
        let start = Instant::now();
        (0..steps).for_each(|_| l.step());
        let seconds = start.elapsed().as_secs_f64();
        best = best.max((n * n * n * steps) as f64 / seconds / 1e6);
    }
    println!("RESULT openlb-rs {} {n} {steps} {best:.3}", R::NAME);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = |k: usize, default: usize| std::env::args().nth(k).map_or(Ok(default), |a| a.parse());
    let (n, steps) = (arg(1, 64)?, arg(2, 20)?);
    bench::<f64>(n, steps)?;
    bench::<f32>(n, steps)
}
