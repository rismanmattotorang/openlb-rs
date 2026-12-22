// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: a lattice that is spread over several processes gives the same bits as one process.
//! Threads stand in for processes, so this runs without MPI. The case has everything that
//! crosses a process boundary: streaming, operators with a wide stencil, coupled fields.
use olb_boundary::{Boundary, set_boundary, set_bulk, set_fixed_value};
use olb_cell::Params;
use olb_comm::{Communicator, Threads};
use olb_core::units::Length;
use olb_couplings::Boussinesq;
use olb_descriptor::{D3Q7, D3Q19};
use olb_dynamics::Bgk;
use olb_dynamics::advection_diffusion::{Transport, first_order_all};
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{BulkKernels, DynamicsId, LatticeError, Model, Order, Statistics, SuperLattice};
use olb_testkit::at;
use std::sync::Arc;

type Result = (Vec<f64>, Vec<f64>, Vec<(f64, [f64; 3])>, Statistics);

fn run(comm: Arc<dyn Communicator>, parts: [usize; 3]) -> Option<Result> {
    let size = [12, 10, 9];
    let grid = CuboidDecomposition::new(3, Point::default(), Length::new(1.0), size)
        .unwrap()
        .with_periodicity([false, false, true])
        .split(parts)
        .unwrap();
    let geometry = SuperGeometry::from_fn(grid, |[x, y, _]| match (x, y) {
        (_, 0 | 9) => 4,
        (0, _) => 2,
        (11, _) => 3,
        _ => 1,
    });
    let spec: olb_lattice::LatticeSpec = geometry.grid().into();
    // neighbouring blocks go to different processes
    let rank_of: Vec<usize> = (0..spec.blocks.len()).map(|b| b % comm.size()).collect();
    let kernel = <D3Q19 as BulkKernels<f64>>::kernel(Model::Bgk, true).unwrap();
    let p = Params::new(1.6);
    let mut flow = SuperLattice::<f64, D3Q19>::distributed(
        kernel,
        spec.clone(),
        p,
        comm.clone(),
        rank_of.clone(),
    )
    .unwrap();
    flow.order = Order::Deterministic;
    set_bulk(&mut flow, &geometry, 1);
    for (m, b) in [
        (2, Boundary::InterpolatedVelocity),
        (3, Boundary::InterpolatedPressure),
        (4, Boundary::BounceBack),
    ] {
        set_boundary::<Bgk, _, _>(&mut flow, &geometry, m, b).unwrap();
    }
    let wall = |r| geometry.get(r) > 1;
    let u = |r| [1, 2, 3].map(|k| 0.02 * at(r, k));
    flow.define_velocity(|r| wall(r).then(|| u(r)));
    flow.define_density(|r| wall(r).then_some(1.0));
    flow.define_force(|_| [0.0; 3]);
    flow.define_equilibrium(|r| (1.0, u(r)));
    flow.initialize();

    let mut heat =
        SuperLattice::<f64, D3Q7>::distributed(Box::new(Transport::Bgk), spec, p, comm, rank_of)
            .unwrap();
    heat.order = Order::Deterministic;
    heat.set_dynamics(|r| {
        Some(if wall(r) {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    for m in [2, 3] {
        set_fixed_value(&mut heat, &geometry, m).unwrap();
    }
    let t = |r| 0.5 + at(r, 7);
    heat.define_density(|r| wall(r).then(|| t(r)));
    heat.define_velocity(|r| Some(u(r)));
    heat.define_populations(|r| first_order_all::<f64, D3Q7>(t(r), &u(r)));
    heat.initialize();

    let coupling = Boussinesq {
        buoyancy: [0.0, 1e-3, 2e-3],
        reference: 1.0,
    };
    for _ in 0..12 {
        heat.step();
        flow.step_with_statistics();
        coupling.apply(&mut flow, &mut heat).unwrap();
    }
    let statistics = flow.statistics();
    // all processes take part in all three
    let (f, h) = (flow.gather_populations(), heat.gather_populations());
    let moments = flow.gather_rho_u();
    Some((f?, h?, moments?, statistics))
}

#[test]
fn processes_do_not_change_the_result() {
    let one = run(Arc::new(olb_comm::Solo), [1; 3]).unwrap();
    assert!(one.0.iter().any(|v| *v != 0.0) && one.3.max_u > 0.01);
    for (processes, parts) in [
        (2, [2, 1, 1]),
        (3, [2, 2, 2]),
        (4, [3, 2, 1]),
        (3, [2, 1, 1]),
    ] {
        let results: Vec<Option<Result>> = std::thread::scope(|s| {
            let threads: Vec<_> = Threads::group(processes)
                .into_iter()
                .map(|c| s.spawn(move || run(Arc::new(c), parts)))
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(results[1..].iter().all(Option::is_none));
        assert!(
            results[0].as_ref() == Some(&one),
            "{processes} processes, {parts:?} blocks"
        );
    }
}

#[test]
fn every_block_needs_a_process() {
    let grid = CuboidDecomposition::new(3, Point::default(), Length::new(1.0), [4; 3]).unwrap();
    let make = |rank_of| {
        let bulk = Box::new(Transport::Bgk);
        let solo = Arc::new(olb_comm::Solo);
        SuperLattice::<f64, D3Q7>::distributed(
            bulk,
            (&grid).into(),
            Params::new(1.0),
            solo,
            rank_of,
        )
        .err()
    };
    assert_eq!(make(vec![0]), None);
    for bad in [vec![], vec![1], vec![0, 0]] {
        assert_eq!(make(bad), Some(LatticeError::Distribution));
    }
}
