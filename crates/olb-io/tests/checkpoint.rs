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

fn lattice<D: NavierStokes>(blocks: &[(i32, usize)]) -> Lattice<D> {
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

fn state<D: NavierStokes>(l: &Lattice<D>) -> Vec<u64> {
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

fn restart<D: NavierStokes>() {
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
