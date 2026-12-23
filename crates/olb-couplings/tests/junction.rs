// SPDX-License-Identifier: GPL-3.0-or-later
//! B6: drops that form where a side channel meets a main channel.
use olb_cell::Params;
use olb_couplings::{FreeEnergy, FreeEnergySettings, Port, PortKind, Ports};
use olb_descriptor::D2Q9;
use olb_lattice::{
    BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, OrderParameter, SuperLattice,
};

const WIDTH: i32 = 20;
const LENGTH: i32 = 180;
/// Length of the side channel, and its first column.
const SIDE: i32 = 20;
const START: i32 = 40;

/// Is there a channel at this cell? The main one runs along x above the side one. All openings
/// have a layer of empty cells behind them.
fn open(r: [i32; 3]) -> bool {
    let [x, y, _] = r;
    let main = (1..=LENGTH).contains(&x) && y > SIDE && y <= SIDE + WIDTH;
    let side = (START..START + WIDTH).contains(&x) && (1..=SIDE).contains(&y);
    main || side
}

/// In a pool of one thread: the grid is so small that handing work over takes longer than the
/// work.
fn alone<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    pool.unwrap().install(f)
}

/// The runs end here at the latest.
const STEPS: usize = 300_000;

/// A drop that has come loose. Lengths are in widths of the channel.
#[derive(Clone, Copy, Debug)]
struct Drop {
    step: usize,
    length: f64,
    area: f64,
    /// The first fluid in it, in squares of the width of the channel.
    mass: f64,
    /// Its front has reached the end of the channel.
    cut: bool,
}

fn settings() -> FreeEnergySettings {
    FreeEnergySettings {
        alpha: 1.5,
        kappa1: 0.05,
        kappa2: 0.05,
        // the first fluid does not wet the walls
        angle: 150f64.to_radians(),
        external: [[0.0; 3]; 2],
    }
}

/// Mean velocity of the main flow for a capillary number of 0.01; the viscosity is 1/6.
fn capillary_speed() -> f64 {
    0.01 * settings().tension() / (1.0 / 6.0)
}

/// The first drops for a ratio of the flow rates.
fn drops(ratio: f64, count: usize) -> Vec<Drop> {
    let (settings, speed) = (settings(), capillary_speed());
    let size = [LENGTH as usize + 2, (SIDE + WIDTH + 2) as usize, 1];
    let spec = LatticeSpec {
        size,
        periodic: [false; 3],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size,
        }],
    };
    let new =
        |kernel| SuperLattice::<f64, D2Q9>::with_kernel(kernel, spec.clone(), Params::new(1.0));
    let mut flow = new(D2Q9::kernel(Model::Bgk, true).unwrap()).unwrap();
    let mut order = new(Box::new(OrderParameter { mobility: 1.0 })).unwrap();
    for l in [&mut flow, &mut order] {
        l.set_dynamics(|r| {
            let behind = r[0] == 0 || r[0] > LENGTH || r[1] == 0;
            match (open(r), behind) {
                (true, _) => Some(DynamicsId::BULK),
                (_, true) => None,
                _ => Some(DynamicsId::BOUNCE_BACK),
            }
        });
    }
    flow.define_equilibrium(|_| (1.0, [0.0; 3]));
    let start = f64::from(SIDE) - 4.0;
    // At rest the model keeps the order parameter in the population that does not move.
    order.define_populations(|r| {
        let phi = ((start - f64::from(r[1])) / (2.0 * settings.alpha)).tanh();
        std::array::from_fn(|i| {
            let t = <D2Q9 as olb_descriptor::Descriptor>::t::<f64>(i);
            if i == 0 { phi - t } else { -t }
        })
    });
    flow.initialize();
    order.initialize();
    let (low, high) = (SIDE + 1, SIDE + WIDTH);
    let ports = Ports(vec![
        Port {
            from: [1, low, 0],
            to: [1, high, 0],
            inward: [1, 0, 0],
            kind: PortKind::Inflow {
                velocity: speed,
                order: -1.0,
            },
        },
        Port {
            from: [START, 1, 0],
            to: [START + WIDTH - 1, 1, 0],
            inward: [0, 1, 0],
            kind: PortKind::Inflow {
                velocity: ratio * speed,
                order: 1.0,
            },
        },
        Port {
            from: [LENGTH, low, 0],
            to: [LENGTH, high, 0],
            inward: [-1, 0, 0],
            kind: PortKind::Outflow { density: 1.0 },
        },
    ]);
    let mut coupling = FreeEnergy::new(&flow, settings).unwrap();
    coupling.apply(&mut flow, &mut order).unwrap();
    // a drop is measured when its front has passed this column and its back has come loose
    let gate = LENGTH - 40;
    let (mut found, mut there) = (Vec::new(), false);
    for step in 0..STEPS {
        flow.step();
        order.step();
        ports.apply(&mut flow, &mut order).unwrap();
        coupling.apply(&mut flow, &mut order).unwrap();
        if step % 200 > 0 {
            continue;
        }
        // cells of the first fluid in each column of the main channel
        let filled: Vec<usize> = (0..LENGTH)
            .map(|x| {
                let column = (low..=high).map(|y| order.rho_u([x, y, 0]).0);
                column.filter(|&phi| phi > 0.0).count()
            })
            .collect();
        if step % 20_000 == 0 {
            let row = filled
                .iter()
                .step_by(4)
                .map(|&n| if n > 0 { '#' } else { '.' });
            println!("{ratio} {step} {}", row.collect::<String>());
        }
        let gate = gate as usize;
        let now = filled[gate] > 0;
        if now && !there {
            let back = (0..gate).rev().take_while(|&x| filled[x] > 0).count();
            let front = (gate..LENGTH as usize)
                .take_while(|&x| filled[x] > 0)
                .count();
            // not loose yet: look again
            if gate - back <= (START + WIDTH) as usize {
                continue;
            }
            let area: usize = filled[gate - back..gate + front].iter().sum();
            let cells = (gate - back..gate + front)
                .flat_map(|x| (low..=high).map(move |y| [x as i32, y, 0]));
            let mass: f64 = cells.map(|r| (order.rho_u(r).0 + 1.0) / 2.0).sum();
            let w = f64::from(WIDTH);
            let drop = Drop {
                step,
                length: (back + front) as f64 / w,
                area: area as f64 / (w * w),
                mass: mass / (w * w),
                cut: gate + front >= LENGTH as usize - 1,
            };
            println!("ratio {ratio}: {drop:?}");
            found.push(drop);
            if found.len() == count {
                break;
            }
        }
        there = now;
    }
    found
}

/// P. Garstecki et al., Lab Chip 6 (2006), 437: a drop that blocks the channel is
/// 1 + α Qd/Qc widths of the channel long, with α close to 1. Their channels are flat, but not
/// two-dimensional, and here a drop is still stretched when it is measured, so its area stands
/// for its length. At a ratio of 1 the second fluid does not break up any more: it flows along
/// the wall.
///
/// With a mobility of 1 the fluids mix a little: about 15 % of what comes in through the side
/// channel leaves dissolved in the main stream and not in a drop (F44).
#[test]
#[ignore = "physics"]
fn drops_grow_with_the_flow_ratio() {
    let runs = [(0.25, 1), (0.5, 2)];
    let all: Vec<_> = std::thread::scope(|s| {
        let runs = runs.map(|(q, count)| s.spawn(move || alone(|| drops(q, count))));
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });
    for ((ratio, count), found) in runs.iter().zip(&all) {
        assert_eq!(found.len(), *count, "ratio {ratio}");
        for d in found {
            assert!(!d.cut, "the channel is too short for this drop");
            assert!((d.area / (1.0 + ratio) - 1.0).abs() < 0.12, "{d:?}");
        }
    }
    let (few, [first, second]) = (all[0][0], [all[1][0], all[1][1]]);
    assert!(few.length < first.length && few.area < first.area);
    // one drop is like the other
    assert!((second.area / first.area - 1.0).abs() < 0.03);
    // a drop holds what came in through the side channel in one period, less what dissolved
    let came = 0.5 * capillary_speed() * (second.step - first.step) as f64 / f64::from(WIDTH);
    println!(
        "a drop holds {:.3}, {came:.3} came in between two",
        second.mass
    );
    let held = second.mass / came;
    assert!(held > 0.75 && held < 1.0, "{held}");
}
