// SPDX-License-Identifier: GPL-3.0-or-later
//! A restarted run equals the uninterrupted one bitwise, on any decomposition.
use olb_cell::Params;
use olb_descriptor::*;
use olb_dynamics::*;
use olb_io::*;
use olb_lattice::*;

const CONTEXT: Context = Context {
    fingerprint: 7,
    interval_energy: 0.25,
};

type Lattice<D> = SuperLattice<f64, D>;

fn lattice<D: CompiledLattice>(blocks: &[(i32, usize)]) -> Lattice<D> {
    let size = [12, 7, if D::D == 3 { 5 } else { 1 }];
    let block = |&(x, n): &(i32, usize)| BlockSpec {
        origin: [x, 0, 0],
        size: [n, size[1], size[2]],
    };
    let spec = LatticeSpec {
        size,
        periodic: [true; 3],
        blocks: blocks.iter().map(block).collect(),
    };
    let mut l = Lattice::<D>::new(ConstRhoBgk, spec, Params::new(1.4)).unwrap();
    l.order = Order::Deterministic;
    l.set_dynamics(|_| Some(DynamicsId::BULK));
    l.define_equilibrium(|r| {
        let w = |k: i32| f64::from((r[0] * 5 + r[1] * 3 + r[2] * 7 + k) % 11) * 1e-3;
        (
            1.0 + w(0),
            [w(1), -w(2), if D::D == 3 { w(4) } else { 0.0 }],
        )
    });
    l
}

fn state<D: CompiledLattice>(l: &Lattice<D>) -> Vec<u64> {
    let pops = |r| {
        l.populations(r)
            .unwrap()
            .as_ref()
            .iter()
            .map(|v: &f64| v.to_bits())
            .collect::<Vec<_>>()
    };
    l.spec().iter().flat_map(pops).collect()
}

fn restart<D: CompiledLattice>() {
    let mut a = lattice::<D>(&[(0, 12)]);
    (0..9).for_each(|_| a.step());
    let mut file = Vec::new();
    save(&a, &CONTEXT, &mut file).unwrap();
    (0..9).for_each(|_| a.step());

    let mut b = lattice::<D>(&[(0, 5), (5, 7)]);
    assert_eq!(load(&mut b, 7, &file[..]).unwrap(), CONTEXT);
    assert_eq!(b.steps(), 9);
    (0..9).for_each(|_| b.step());
    assert_eq!(state(&a), state(&b));
    assert_eq!(a.statistics(), b.statistics());
}

#[test]
fn restart_is_bitwise() {
    restart::<D2Q9>();
    restart::<D3Q19>();
}

#[test]
fn damaged_files_are_refused_and_leave_the_lattice_unchanged() {
    let mut l = lattice::<D2Q9>(&[(0, 12)]);
    let mut file = Vec::new();
    save(&l, &CONTEXT, &mut file).unwrap();
    l.step();
    let before = state(&l);
    let mut bad = file.clone();
    bad[400] ^= 1;
    assert!(matches!(
        load(&mut l, 7, &bad[..]),
        Err(CheckpointError::Checksum)
    ));
    assert!(matches!(
        load(&mut l, 7, &file[..file.len() / 2]),
        Err(CheckpointError::Io(_))
    ));
    assert!(matches!(
        load(&mut l, 7, &b"something else entirely"[..]),
        Err(CheckpointError::Format)
    ));
    assert!(matches!(
        load(&mut l, 8, &file[..]),
        Err(CheckpointError::Setup)
    ));
    let mut other =
        SuperLattice::<f32, D2Q9>::new(ConstRhoBgk, l.spec().clone(), Params::new(1.0)).unwrap();
    assert!(matches!(
        load(&mut other, 7, &file[..]),
        Err(CheckpointError::Mismatch { .. })
    ));
    assert_eq!(state(&l), before);
}

/// Fluid between walls, with an unused corner that needs no storage.
#[test]
fn cells_in_no_block_are_not_missed() {
    let block = |origin, size| BlockSpec { origin, size };
    let build = |blocks| {
        let spec = LatticeSpec {
            size: [16, 12, 1],
            periodic: [false; 3],
            blocks,
        };
        let mut l = Lattice::<D2Q9>::new(Bgk, spec, Params::new(1.4)).unwrap();
        l.order = Order::Deterministic;
        let fluid = |[x, y, _]: [i32; 3]| x > 0 && x < 15 && y > 0 && y < 11 && (x < 7 || y < 5);
        let wall = move |r: [i32; 3]| {
            let near = |x: i32| (-1..=1).any(|y| fluid([r[0] + x, r[1] + y, 0]));
            !fluid(r) && (-1..=1).any(near)
        };
        l.set_dynamics(|r| match (fluid(r), wall(r)) {
            (true, _) => Some(DynamicsId::BULK),
            (_, true) => Some(DynamicsId::BOUNCE_BACK),
            _ => None,
        });
        l.define_equilibrium(|r| (1.0 + 1e-3 * f64::from(r[0] * r[1] % 5), [0.01, 0.02, 0.0]));
        let cells: Vec<_> = l.spec().iter().filter(|&r| fluid(r)).collect();
        (l, cells)
    };
    let bits = |(l, cells): &(Lattice<D2Q9>, Vec<[i32; 3]>)| {
        let pops = |&r: &[i32; 3]| l.populations(r).unwrap().map(f64::to_bits);
        cells.iter().map(pops).collect::<Vec<_>>()
    };
    let mut full = build(vec![block([0; 3], [16, 12, 1])]);
    let sparse = || build(vec![block([0; 3], [8, 12, 1]), block([8, 0, 0], [8, 6, 1])]);
    let mut half = sparse();
    assert!(half.0.populations([12, 9, 0]).is_none());
    for _ in 0..30 {
        full.0.step_with_statistics();
        half.0.step_with_statistics();
    }
    assert_eq!(bits(&full), bits(&half));
    assert_eq!(full.0.statistics(), half.0.statistics());
    let mut file = Vec::new();
    save(&half.0, &CONTEXT, &mut file).unwrap();
    let mut resumed = sparse();
    load(&mut resumed.0, 7, &file[..]).unwrap();
    for _ in 0..30 {
        full.0.step();
        resumed.0.step();
    }
    assert_eq!(bits(&full), bits(&resumed));
}
