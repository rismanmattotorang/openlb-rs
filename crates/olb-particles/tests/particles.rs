// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: paths of particles equal OpenLB bitwise. Then exact results: settling and deposition.
use olb_cell::Params;
use olb_descriptor::{D2Q9, D3Q19};
use olb_lattice::{BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, SuperLattice};
use olb_particles::{Drag, Particle, Particles, Place, State};
use olb_testkit::{Golden, assert_bits, at};

fn flow<D: BulkKernels<f64>>(
    size: [usize; 3],
    u: impl Fn([i32; 3]) -> (f64, [f64; 3]),
) -> SuperLattice<f64, D> {
    let spec = LatticeSpec {
        size,
        periodic: [false; 3],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size,
        }],
    };
    let kernel = D::kernel(Model::Bgk, false).unwrap();
    let mut l = SuperLattice::with_kernel(kernel, spec, Params::new(1.1)).unwrap();
    l.set_dynamics(|_| Some(DynamicsId::BULK));
    l.define_equilibrium(u);
    l.initialize();
    l
}

#[test]
fn paths_after_stokes() {
    let g = Golden::load("particles/d3q19/stokes");
    let size = std::array::from_fn(|d| g.one("size").int(d) as usize);
    let l = flow::<D3Q19>(size, |r| {
        let u = std::array::from_fn(|d| -0.05 + 0.1 * at(r, 1 + d as u64));
        (0.99 + 0.02 * at(r, 0), u)
    });
    let mut steps = g.all("step");
    let mut n = 0;
    for p in g.all("particle") {
        let v = p.reals();
        let start = Particle::with_mass([v[2], v[3], v[4]], [v[5], v[6], v[7]], v[0], v[1]);
        let mut cloud = Particles::new(vec![start], g.one("viscosity").real(0));
        cloud.drag = Drag::Stokes;
        for want in steps.by_ref().take(10) {
            cloud.step(&l, |_, _| Place::Fluid);
            let p = &cloud.particles[0];
            let got = [p.position, p.velocity].concat();
            let want: Vec<f64> = (4..10).map(|i| want.real(i)).collect();
            assert_bits(&format!("particle {n}"), &got, &want);
        }
        n += 1;
    }
    assert_eq!(n, 12);
}

/// The final velocity, light and heavy particles, with Stokes and at Reynolds numbers above.
#[test]
fn settling() {
    let l = flow::<D3Q19>([4; 3], |_| (1.0, [0.0; 3]));
    for (radius, density, g) in [(0.01, 1000.0, 1e-4), (0.05, 3.0, 1e-3), (0.2, 50.0, 1e-3)] {
        let viscosity = 0.02;
        let p = Particle::new([1.5; 3], [0.0; 3], radius, density);
        for drag in [Drag::Stokes, Drag::SchillerNaumann] {
            let mut cloud = Particles::new(vec![p], viscosity);
            (cloud.drag, cloud.gravity) = (drag, [0.0, 0.0, -g]);
            // in a fluid at rest everywhere
            (0..60_000).for_each(|_| cloud.step(&l, |_, _| Place::Fluid));
            let v = -cloud.particles[0].velocity[2];
            let stokes = 2.0 / 9.0 * (density - 1.0) * g * radius * radius / viscosity;
            let factor = match drag {
                Drag::Stokes => 1.0,
                Drag::SchillerNaumann => 1.0 + 0.15 * (2.0 * radius * v / viscosity).powf(0.687),
            };
            assert!((v * factor / stokes - 1.0).abs() < 1e-6, "{v} {stokes}");
        }
    }
}

/// H5 in its simplest form: particles without inertia sink in a channel. If every particle
/// stands for the same flow rate, the share on the floor is v L / (U H), whatever the profile.
#[test]
fn deposition_in_a_channel() {
    let (length, height, mean) = (200usize, 20.0, 0.02);
    // the walls are at 0 and at 20; the centres of the cells at y = r − 0.5
    let l = flow::<D2Q9>([length + 1, 22, 1], |r| {
        let s = (f64::from(r[1]) - 0.5) / height;
        (1.0, [6.0 * mean * s * (1.0 - s), 0.0, 0.0])
    });
    let (radius, density, viscosity) = (1e-3, 1000.0, 0.1);
    let (share, count) = (0.4, 1000);
    let sink = share * mean * height / length as f64;
    let g = sink * viscosity * 4.5 / ((density - 1.0) * radius * radius);
    let start = |k: usize| {
        // the flow rate below s is s² (3 − 2 s)
        let q = (k as f64 + 0.5) / f64::from(count);
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..50 {
            let s: f64 = 0.5 * (low + high);
            if s * s * (3.0 - 2.0 * s) < q {
                low = s;
            } else {
                high = s;
            }
        }
        [0.0, 0.5 + height * low, 0.0]
    };
    let cloud = (0..count as usize).map(|k| Particle::new(start(k), [0.0; 3], radius, density));
    let mut cloud = Particles::new(cloud.collect(), viscosity);
    cloud.gravity = [0.0, -g, 0.0];
    let end = length as f64;
    let mut steps = 0;
    while cloud.moving() > 0 && steps < 200_000 {
        cloud.step(&l, |p, radius| {
            if p[1] < 0.5 + radius || p[1] > 0.5 + height - radius {
                Place::Wall
            } else if p[0] >= end {
                Place::Opening(1)
            } else {
                Place::Fluid
            }
        });
        steps += 1;
    }
    let got = cloud.deposited();
    println!("{got} on the floor, theory {share}, {steps} steps");
    assert!((got - share).abs() < 0.01);
    let state = |s: State| matches!(s, State::Escaped(1) | State::Deposited(_));
    assert!(cloud.particles.iter().all(|p| state(p.state)));
}
