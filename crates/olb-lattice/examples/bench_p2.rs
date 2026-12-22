// SPDX-License-Identifier: GPL-3.0-or-later
//! P2, the counterpart of `oracle/bench_p2.cpp`: the closed box of P1 spread over processes,
//! one block and one thread each. Run it through `cargo xtask bench P2`.
use olb_cell::Params;
use olb_comm::{Communicator, World};
use olb_descriptor::D3Q19;
use olb_lattice::{
    BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, Order, SimdFloat, SuperLattice,
};
use std::sync::Arc;
use std::time::Instant;

type Failure = Box<dyn std::error::Error>;

/// Blocks per axis, as close to cubes as the number of processes allows.
fn parts(processes: usize) -> [usize; 3] {
    let mut best = [processes, 1, 1];
    for a in 1..=processes {
        for b in (1..=processes / a).filter(|b| processes.is_multiple_of(a * b)) {
            let p = [a, b, processes / a / b];
            if p.iter().sum::<usize>() < best.iter().sum() {
                best = p;
            }
        }
    }
    best
}

fn bench<R: SimdFloat>(n: usize, steps: usize, comm: olb_comm::Mpi) -> Result<(), Failure>
where
    D3Q19: BulkKernels<R>,
{
    let p = parts(comm.size());
    let cut = |k: usize, of: usize| k * n / of;
    let mut blocks = Vec::new();
    for i in 0..comm.size() {
        let k = [i / (p[1] * p[2]), i / p[2] % p[1], i % p[2]];
        let from: [usize; 3] = std::array::from_fn(|d| cut(k[d], p[d]));
        blocks.push(BlockSpec {
            origin: from.map(|v| v as i32),
            size: std::array::from_fn(|d| cut(k[d] + 1, p[d]) - from[d]),
        });
    }
    let spec = LatticeSpec {
        size: [n; 3],
        periodic: [false; 3],
        blocks,
    };
    let kernel = D3Q19::kernel(Model::Bgk, false).ok_or("no kernel")?;
    let params = Params::new(R::from_f64(1.25));
    let ranks = (0..comm.size()).collect();
    let mut l = SuperLattice::<R, D3Q19>::distributed(kernel, spec, params, Arc::new(comm), ranks)?;
    l.order = Order::Deterministic;
    let last = n as i32 - 1;
    l.set_dynamics(|r| {
        let wall = r.iter().any(|&c| c == 0 || c == last);
        Some(if wall {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    // a flow, so that the check below sees a mistake in any direction
    l.define_equilibrium(|r| {
        let u = [1, 2, 0].map(|d| R::from_f64(0.02 * (0.3 * f64::from(r[d])).sin()));
        (R::one(), u)
    });
    l.initialize();
    (0..5).for_each(|_| l.step());
    let mut best = 0.0f64;
    for _ in 0..5 {
        let start = Instant::now();
        (0..steps).for_each(|_| l.step());
        let seconds = start.elapsed().as_secs_f64();
        best = best.max((n * n * n * steps) as f64 / seconds / 1e6);
    }
    if let Some(f) = l.gather_populations() {
        // FNV-1a over the bits
        let hash = f.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
            (h ^ v.to_f64().to_bits()).wrapping_mul(0x0100_0000_01b3)
        });
        let size = comm.size();
        println!("RESULT openlb-rs {}/{size} {n} {steps} {best:.3}", R::NAME);
        println!("BITS {} {size} {:016x}", R::NAME, hash);
    }
    Ok(())
}

fn main() -> Result<(), Failure> {
    let (_world, comm) = World::start().ok_or("MPI does not start")?;
    let arg = |k: usize, default: usize| std::env::args().nth(k).map_or(Ok(default), |a| a.parse());
    let (n, steps) = (arg(1, 64)?, arg(2, 20)?);
    bench::<f64>(n, steps, comm)?;
    bench::<f32>(n, steps, comm)
}
