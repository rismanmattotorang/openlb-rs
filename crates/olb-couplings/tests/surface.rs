// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: a collapsing column and a falling drop equal OpenLB bitwise, without surface tension.
//! Then the pressure in a drop and the frequency of a standing wave.
use olb_cell::Params;
use olb_couplings::{Content, FreeSurface, SurfaceSettings};
use olb_descriptor::{D2Q9, D3Q19, NavierStokes};
use olb_lattice::{BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, SuperLattice};
use olb_testkit::{Golden, Hash};

fn walled<D: BulkKernels<f64>>(
    size: [usize; 3],
    omega: f64,
    gravity: f64,
    endless: bool,
) -> SuperLattice<f64, D> {
    let spec = LatticeSpec {
        size,
        periodic: [endless, false, false],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size,
        }],
    };
    let kernel = D::kernel(Model::Bgk, true).unwrap();
    let mut l = SuperLattice::with_kernel(kernel, spec, Params::new(omega)).unwrap();
    let solid = move |r: [i32; 3]| {
        let first = usize::from(endless);
        (first..D::D).any(|d| r[d] == 0 || r[d] == size[d] as i32 - 1)
    };
    l.set_dynamics(|r| {
        Some(if solid(r) {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    l.define_equilibrium(|_| (1.0, [0.0; 3]));
    l.define_force(|r| [0.0, if solid(r) { 0.0 } else { -gravity }, 0.0]);
    l
}

fn collapse<D: BulkKernels<f64> + NavierStokes>() {
    let g = Golden::load(&format!("surface/{}/collapse", D::NAME));
    let size: [i32; 3] = std::array::from_fn(|d| g.one("size").int(d) as i32);
    let (omega, gravity) = (g.one("omega").real(0), g.one("gravity").real(0));
    let mut l = walled::<D>(size.map(|n| n as usize), omega, gravity, false);
    let liquid = |r: [i32; 3]| {
        let z = if D::D == 3 { r[2] } else { 4 };
        let (dx, dy, dz) = (
            10 * r[0] - 7 * size[0],
            10 * r[1] - 7 * size[1],
            10 * (z - 4),
        );
        (3 * r[0] <= size[0] && 2 * r[1] <= size[1]) || dx * dx + dy * dy + dz * dz <= 600
    };
    let inside = |r: [i32; 3]| (0..D::D).all(|d| r[d] > 0 && r[d] < size[d] - 1);
    let settings = SurfaceSettings::default();
    let mut s = FreeSurface::new(&mut l, settings, |r| {
        let beside = |c: &[i8; 3]| {
            let n = std::array::from_fn(|d| r[d] + i32::from(c[d]));
            inside(n) && liquid(n)
        };
        match inside(r) {
            true if liquid(r) => 1.0,
            true if D::C.iter().any(beside) => 0.5,
            _ => 0.0,
        }
    })
    .unwrap();
    l.initialize();
    let mut step = 0;
    for line in g.all("step") {
        while step < line.int(0) {
            l.step();
            s.apply(&mut l);
            step += 1;
        }
        let mut h = Hash::default();
        let mut count = [0; 3];
        for r in l.spec().iter().filter(|&r| inside(r)) {
            match s.content(r) {
                Content::Gas => count[0] += 1,
                Content::Interface => count[1] += 1,
                Content::Liquid => count[2] += 1,
                Content::Solid => panic!("a wall inside"),
            }
            h.add(s.mass(r));
            h.add(s.fill(r));
            let pops = l.populations(r).unwrap();
            pops.as_ref().iter().for_each(|&f| h.add(f));
        }
        let want: [i64; 3] = std::array::from_fn(|k| line.int(1 + k));
        assert_eq!(count, want, "{} cells at step {step}", D::NAME);
        assert_eq!(h.0, line.bits(4), "{} step {step}", D::NAME);
    }
}

#[test]
fn collapse_in_lock_step() {
    collapse::<D2Q9>();
    collapse::<D3Q19>();
}

/// A periodic axis of one cell is as good as one of several: every cell is its own neighbour.
#[test]
fn a_flat_grid_in_three_dimensions() {
    let run = |deep: usize, flat: usize| {
        let mut size = [14, 14, 14];
        size[flat] = deep;
        let spec = LatticeSpec {
            size,
            periodic: std::array::from_fn(|d| d == flat),
            blocks: vec![BlockSpec {
                origin: [0; 3],
                size,
            }],
        };
        let kernel = D3Q19::kernel(Model::Bgk, true).unwrap();
        let mut l =
            SuperLattice::<f64, D3Q19>::with_kernel(kernel, spec, Params::new(1.2)).unwrap();
        let solid = move |r: [i32; 3]| (0..3).any(|d| d != flat && (r[d] == 0 || r[d] == 13));
        l.set_dynamics(|r| {
            Some(if solid(r) {
                DynamicsId::BOUNCE_BACK
            } else {
                DynamicsId::BULK
            })
        });
        l.define_equilibrium(|_| (1.0, [0.0; 3]));
        let down = (flat + 1) % 3;
        l.define_force(|r| {
            std::array::from_fn(|d| if d == down && !solid(r) { -1e-4 } else { 0.0 })
        });
        let fill = |r: [i32; 3]| f64::from(u8::from(r[(flat + 2) % 3] < 6));
        let mut s = FreeSurface::new(&mut l, SurfaceSettings::default(), fill).unwrap();
        l.initialize();
        for _ in 0..100 {
            l.step();
            s.apply(&mut l);
        }
        let plane = l.spec().iter().filter(|r| r[flat] == 0);
        plane.map(|r| s.mass(r).to_bits()).collect::<Vec<_>>()
    };
    for flat in [0, 2] {
        assert!(run(1, flat) == run(5, flat), "axis {flat}");
    }
}

/// Part of a cell that lies in a disc or ball, by sampling.
fn part_inside<const N: usize>(r: [i32; 3], centre: [f64; 3], radius: f64) -> f64 {
    const K: usize = 8;
    let mut inside = 0;
    let total = K.pow(N as u32);
    for k in 0..total {
        let mut rest = k;
        let mut distance = 0.0;
        for d in 0..N {
            let x = f64::from(r[d]) + ((rest % K) as f64 + 0.5) / K as f64 - 0.5;
            distance += (x - centre[d]).powi(2);
            rest /= K;
        }
        inside += usize::from(distance < radius * radius);
    }
    inside as f64 / total as f64
}

/// Laplace: the pressure in a drop exceeds that of the gas by σ/R, in 3-D by 2σ/R.
fn drop_pressure<D: BulkKernels<f64> + NavierStokes, const N: usize>(
    size: [usize; 3],
    radius: f64,
    limit: f64,
) {
    let tension = 0.01;
    let mut l = walled::<D>(size, 1.0, 0.0, false);
    let centre = size.map(|n| (n as f64 - 1.0) / 2.0);
    let settings = SurfaceSettings {
        tension,
        ..Default::default()
    };
    let fill = |r| part_inside::<N>(r, centre, radius);
    let mut s = FreeSurface::new(&mut l, settings, fill).unwrap();
    l.initialize();
    let start = s.total_mass(&l);
    for _ in 0..4000 {
        l.step();
        s.apply(&mut l);
    }
    let (rho, u) = l.rho_u(centre.map(|c| c as i32));
    let ratio = (rho - 1.0) / 3.0 / (tension * (N as f64 - 1.0) / radius);
    let end = s.total_mass(&l);
    println!(
        "{}: pressure {ratio:.4} of Laplace's, velocity {:.1e}, mass {start:.3} to {end:.3}",
        D::NAME,
        u[0].hypot(u[1])
    );
    assert!((ratio - 1.0).abs() < limit);
    assert!((end / start - 1.0).abs() < 0.01);
}

#[test]
#[ignore = "physics"]
fn pressure_in_a_drop() {
    drop_pressure::<D2Q9, 2>([32, 32, 1], 9.3, 0.05);
    drop_pressure::<D3Q19, 3>([24, 24, 24], 7.3, 0.05);
}

/// A wave of small amplitude on deep and shallow water: ω² = g k tanh(k h).
#[test]
#[ignore = "physics"]
fn standing_wave() {
    let (length, height, depth) = (128usize, 64usize, 40.0f64);
    let (gravity, omega) = (1e-4, 1.8);
    let k = std::f64::consts::TAU / length as f64;
    let mut l = walled::<D2Q9>([length, height, 1], omega, gravity, true);
    // the liquid begins half a cell above the centre of the wall
    let level = |x: f64| 0.5 + depth + 4.0 * (k * x).cos();
    l.define_equilibrium(|r| {
        let below = (0.5 + depth - f64::from(r[1])).max(0.0);
        (1.0 + 3.0 * gravity * below, [0.0; 3])
    });
    let settings = SurfaceSettings::default();
    let fill = |r: [i32; 3]| level(f64::from(r[0])) - (f64::from(r[1]) - 0.5);
    let mut s = FreeSurface::new(&mut l, settings, fill).unwrap();
    l.initialize();
    // the part of the surface that has the shape of the wave
    let wave = |s: &FreeSurface<f64>| -> f64 {
        (0..length as i32)
            .map(|x| {
                let height: f64 = (1..height as i32 - 1).map(|y| s.fill([x, y, 0])).sum();
                height * (k * f64::from(x)).cos() * 2.0 / length as f64
            })
            .sum()
    };
    let viscosity = (1.0 / omega - 0.5) / 3.0;
    let damping = 2.0 * viscosity * k * k;
    let exact = (gravity * k * (k * depth).tanh() - damping * damping).sqrt();
    let mut before = wave(&s);
    let mut crossings = Vec::new();
    let mass = s.total_mass(&l);
    for step in 1..=6000 {
        l.step();
        s.apply(&mut l);
        let now = wave(&s);
        if before * now < 0.0 {
            crossings.push(f64::from(step) - now / (now - before));
        }
        before = now;
    }
    println!("{crossings:?}");
    let last = crossings.len() - 1;
    let measured = std::f64::consts::PI * last as f64 / (crossings[last] - crossings[0]);
    let change = s.total_mass(&l) / mass - 1.0;
    println!(
        "frequency {:.4} of the exact one, mass {change:.1e}",
        measured / exact
    );
    assert!(last >= 3);
    assert!((measured / exact - 1.0).abs() < 0.05);
    assert!(change.abs() < 1e-3);
}
