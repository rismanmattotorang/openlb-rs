// SPDX-License-Identifier: GPL-3.0-or-later
//! P1, the counterpart of `oracle/bench_p1.cpp`: closed box, D3Q19 BGK, bounce-back walls,
//! one block, one thread. Run it through `cargo xtask bench P1`.
use olb_cell::Params;
use olb_descriptor::D3Q19;
use olb_dynamics::Bgk;
use olb_lattice::{Backend, BlockSpec, DynamicsId, LatticeSpec, SimdFloat, SuperLattice};

/// Processor time of this process in seconds, as `std::clock` of the counterpart.
#[cfg(unix)]
fn seconds() -> f64 {
    let t = rustix::time::clock_gettime(rustix::time::ClockId::ProcessCPUTime);
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}
#[cfg(not(unix))]
fn seconds() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0.0, |t| t.as_secs_f64())
}

fn bench<R: SimdFloat>(
    n: usize,
    steps: usize,
    fast: bool,
) -> Result<(), Box<dyn std::error::Error>> {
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
    l.backend.fast = fast;
    l.define_equilibrium(|_| (R::one(), [R::zero(); 3]));
    (0..5).for_each(|_| l.step());
    let mut best = 0.0f64;
    for _ in 0..3 {
        let start = seconds();
        (0..steps).for_each(|_| l.step());
        let seconds = seconds() - start;
        best = best.max((n * n * n * steps) as f64 / seconds / 1e6);
    }
    let mode = if fast { "fast" } else { "exact" };
    println!("RESULT openlb-rs-{mode} {} {n} {steps} {best:.3}", R::NAME);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = |k: usize, default: usize| std::env::args().nth(k).map_or(Ok(default), |a| a.parse());
    let (n, steps) = (arg(1, 64)?, arg(2, 20)?);
    eprintln!("{:?}", Backend::default().level);
    for fast in [false, true] {
        bench::<f64>(n, steps, fast)?;
        bench::<f32>(n, steps, fast)?;
    }
    Ok(())
}
