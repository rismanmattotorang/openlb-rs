// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: a lattice that is spread over several processes gives the same bits as one process.
//! Threads stand in for processes, so this runs without MPI. The case has everything that
//! crosses a process boundary: streaming, operators with a wide stencil, coupled fields, the
//! force on a wall, a checkpoint.
use olb_boundary::{Boundary, set_boundary, set_bulk, set_fixed_value};
use olb_cell::Params;
use olb_comm::{Communicator, Threads};
use olb_core::units::Length;
use olb_couplings::{Bodies, Body, Boussinesq, Brick};
use olb_descriptor::{D3Q7, D3Q19};
use olb_dynamics::Bgk;
use olb_dynamics::advection_diffusion::{Transport, first_order_all};
use olb_functors::MomentumExchange;
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_io::{Context, load, save};
use olb_lattice::{
    BlockSpec, BulkKernels, DynamicsId, Homogenised, LatticeError, LatticeSpec, Model, Order,
    Statistics, SuperLattice,
};
use olb_testkit::at;
use std::sync::Arc;

#[derive(Debug, PartialEq)]
struct Final {
    flow: Vec<f64>,
    heat: Vec<f64>,
    moments: Vec<(f64, [f64; 3])>,
    statistics: Statistics,
    force: [f64; 3],
    /// Checkpoint of both lattices in the middle of the run.
    file: Vec<u8>,
}

const STEPS: u64 = 12;

/// Run from the start, or from a checkpoint. Every process gets the force; the first one gets
/// the rest.
fn run(
    comm: Arc<dyn Communicator>,
    parts: [usize; 3],
    resume: Option<&[u8]>,
) -> ([f64; 3], Option<Final>) {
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
    let context = Context::default();
    let mut file = Vec::new();
    if let Some(mut bytes) = resume {
        file = bytes.to_vec();
        load(&mut flow, 0, &mut bytes).unwrap();
        load(&mut heat, 0, &mut bytes).unwrap();
        // the force is not part of the state; it follows from the temperature
        coupling.apply(&mut flow, &mut heat).unwrap();
        assert_eq!(flow.steps(), STEPS / 2);
    }
    while flow.steps() < STEPS {
        heat.step();
        flow.step_with_statistics();
        coupling.apply(&mut flow, &mut heat).unwrap();
        if flow.steps() == STEPS / 2 {
            save(&flow, &context, &mut file).unwrap();
            save(&heat, &context, &mut file).unwrap();
        }
    }
    let force = MomentumExchange::new::<D3Q19>(&geometry, 4, 1).force(&flow);
    let statistics = flow.statistics();
    // all processes take part in all three
    let (f, h) = (flow.gather_populations(), heat.gather_populations());
    let moments = flow.gather_rho_u();
    let all = (|| {
        Some(Final {
            flow: f?,
            heat: h?,
            moments: moments?,
            statistics,
            force,
            file,
        })
    })();
    (force, all)
}

#[test]
fn processes_do_not_change_the_result() {
    let solo = || Arc::new(olb_comm::Solo);
    let one = run(solo(), [1; 3], None).1.unwrap();
    assert!(one.flow.iter().any(|v| *v != 0.0) && one.statistics.max_u > 0.01);
    assert!(one.force.iter().all(|f| *f != 0.0));
    assert_eq!(run(solo(), [1; 3], Some(&one.file)).1.unwrap(), one);
    for (processes, parts, resume) in [
        (2, [2, 1, 1], false),
        (3, [2, 2, 2], true),
        (4, [3, 2, 1], false),
        (3, [2, 1, 1], true),
    ] {
        let from = resume.then_some(&one.file[..]);
        let results: Vec<_> = std::thread::scope(|s| {
            let threads: Vec<_> = Threads::group(processes)
                .into_iter()
                .map(|c| s.spawn(move || run(Arc::new(c), parts, from)))
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(results[1..].iter().all(|r| r.1.is_none()));
        assert!(results.iter().all(|r| r.0 == one.force));
        assert!(
            results[0].1.as_ref() == Some(&one),
            "{processes} processes, {parts:?} blocks"
        );
    }
}

/// Two bodies in a flow: one sinks, one turns, and the blocks cut through both.
fn sink(comm: Arc<dyn Communicator>, blocks: usize) -> (Vec<[f64; 3]>, Option<Vec<f64>>) {
    let cut = |k: usize| (k * 24 / blocks) as i32;
    let spec = LatticeSpec {
        size: [24, 14, 12],
        periodic: [true, false, true],
        blocks: (0..blocks)
            .map(|k| BlockSpec {
                origin: [cut(k), 0, 0],
                size: [(cut(k + 1) - cut(k)) as usize, 14, 12],
            })
            .collect(),
    };
    let rank_of = (0..blocks).map(|b| b % comm.size()).collect();
    let kernel = Box::new(Homogenised);
    let mut l =
        SuperLattice::<f64, D3Q19>::distributed(kernel, spec, Params::new(1.3), comm, rank_of)
            .unwrap();
    l.order = Order::Deterministic;
    l.set_dynamics(|r| {
        Some(match r[1] {
            0 | 13 => DynamicsId::BOUNCE_BACK,
            _ => DynamicsId::BULK,
        })
    });
    l.define_equilibrium(|r| (1.0, [0.02 * at(r, 1), 0.0, 0.01 * at(r, 2)]));
    l.initialize();
    let brick = Brick([3.0, 1.5, 2.0]);
    let mut bodies = Bodies::new(vec![
        Body::new(brick, 2.5, [11.7, 8.0, 5.5]),
        Body::driven(
            Brick([3.0, 1.0, 2.5]),
            [23.0, 5.0, 6.0],
            [0.0; 3],
            [0.0, 0.0, 0.01],
        ),
    ]);
    bodies.gravity = [1e-5, -2e-5, 0.0];
    for _ in 0..40 {
        bodies.apply(&mut l).unwrap();
        l.step();
    }
    let state = |b: &Body| [b.position, b.velocity, b.spin, b.force, b.torque];
    let state = bodies.bodies.iter().flat_map(state).collect();
    (state, l.gather_populations())
}

#[test]
fn bodies_move_alike_on_all_processes() {
    let one = sink(Arc::new(olb_comm::Solo), 1);
    // the brick has moved, and the fluid pushes both
    assert!(one.0[0] != [11.7, 8.0, 5.5] && one.0[3] != [0.0; 3] && one.0[9] != [0.0; 3]);
    for (processes, blocks) in [(2, 2), (3, 5)] {
        let results: Vec<_> = std::thread::scope(|s| {
            let threads: Vec<_> = Threads::group(processes)
                .into_iter()
                .map(|c| s.spawn(move || sink(Arc::new(c), blocks)))
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(
            results.iter().all(|r| r.0 == one.0),
            "{processes} processes"
        );
        assert!(results[0].1 == one.1, "{processes} processes");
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
