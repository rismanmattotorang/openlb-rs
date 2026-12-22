// SPDX-License-Identifier: GPL-3.0-or-later
//! C2 pulsating flow against Womersley's solution, and the wall shear stress of known flows.
use olb_bio::{WallShearHistory, Womersley};
use olb_boundary::{Boundary, set_boundary, set_bulk};
use olb_cell::Params;
use olb_core::units::{Acceleration, Length, Pressure, Time, Viscosity};
use olb_descriptor::{D2Q9, D3Q19, NavierStokes};
use olb_dynamics::Bgk;
use olb_functors::{Channel, WallShear};
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{BulkKernels, Model, Order, SuperLattice};

fn channel<D: NavierStokes + BulkKernels<f64>>(
    size: [usize; 3],
    omega: f64,
    solid: impl Fn([i32; 3]) -> bool + Sync,
) -> (SuperGeometry, SuperLattice<f64, D>) {
    let grid = CuboidDecomposition::new(D::D, Point::default(), Length::new(1.0), size);
    let grid = grid.unwrap().with_periodicity([true, false, false]);
    let g = SuperGeometry::from_fn(grid, |r| if solid(r) { 2 } else { 1 });
    let mut p = Params::new(omega);
    p.magic = 3.0 / 16.0;
    let kernel = D::kernel(Model::Trt, true).unwrap();
    let mut l = SuperLattice::<f64, D>::with_kernel(kernel, g.grid().into(), p).unwrap();
    l.order = Order::Deterministic;
    set_bulk(&mut l, &g, 1);
    set_boundary::<Bgk, _, _>(&mut l, &g, 2, Boundary::BounceBack).unwrap();
    l.define_equilibrium(|_| (1.0, [0.0; 3]));
    l.initialize();
    (g, l)
}

/// Largest error over a pulse relative to the largest velocity, in lattice units.
fn pulse(half: i32, number: f64) -> f64 {
    let nu = 0.05;
    let h = f64::from(half);
    let period = (std::f64::consts::TAU * h * h / (nu * number * number)).round();
    let w = Womersley {
        channel: Channel::Plates(Length::new(h)),
        viscosity: Viscosity::new(nu),
        period: Time::new(period),
        amplitude: Acceleration::new(0.02 * number * number * nu / (h * h)),
    };
    assert!((w.number() / number - 1.0).abs() < 1e-3);
    let rows = 2 * half as usize + 2;
    let wall = move |r: [i32; 3]| r[1] == 0 || r[1] == 2 * half + 1;
    let (_, mut l) = channel::<D2Q9>([4, rows, 1], 1.0 / (3.0 * nu + 0.5), wall);
    let (mut worst, mut largest) = (0.0f64, 0.0f64);
    let steps = period as u64;
    for t in 0..12 * steps {
        // the force in the middle of the step
        let phase = std::f64::consts::TAU * (t as f64 + 0.5) / period;
        l.define_force(|_| [w.amplitude.si() * phase.cos(), 0.0, 0.0]);
        l.step();
        if t >= 11 * steps && t % 7 == 0 {
            for y in 1..=2 * half {
                let from_middle = Length::new(f64::from(y) - 0.5 - h);
                let exact = w.velocity(from_middle, Time::new(t as f64 + 1.0)).si();
                worst = worst.max((l.rho_u([0, y, 0]).1[0] - exact).abs());
                largest = largest.max(exact.abs());
            }
        }
    }
    worst / largest
}

#[test]
fn a_pulse_between_plates() {
    let (coarse, fine) = (pulse(8, 4.0), pulse(16, 4.0));
    println!("largest error {coarse:.3e} and {fine:.3e}");
    assert!(fine < 0.01 && fine < 0.35 * coarse);
}

/// Pipe and plane channel: the stress on the wall balances the force on the fluid.
fn wall_stress<D: NavierStokes + BulkKernels<f64>>(radius: f64) -> f64 {
    let (nu, a) = (0.1, 1e-5);
    let n = 2 * radius as usize + 3;
    let middle = 0.5 * (n as f64 - 1.0);
    let solid = |r: [i32; 3]| {
        let z = if D::D == 3 {
            f64::from(r[2]) - middle
        } else {
            0.0
        };
        (f64::from(r[1]) - middle).hypot(z) > radius
    };
    let size = [4, n, if D::D == 3 { n } else { 1 }];
    let (g, mut l) = channel::<D>(size, 1.0 / (3.0 * nu + 0.5), solid);
    l.define_force(|_| [a, 0.0, 0.0]);
    let steps = (4.0 * radius * radius / nu) as usize;
    (0..steps).for_each(|_| l.step());
    let shear = WallShear::new(&g, 2, 1, 0.5);
    let stress = shear.stress(&l, |r| g.get(r) == 1, 1.0 / (3.0 * nu + 0.5));
    assert_eq!(stress.len(), shear.cells().len());
    // section over circumference, times the force
    let fluid = g
        .grid()
        .iter()
        .filter(|&r| r[0] == 0 && g.get(r) == 1)
        .count() as f64;
    let exact = if D::D == 3 {
        a * 0.5 * (fluid / std::f64::consts::PI).sqrt()
    } else {
        a * 0.5 * fluid
    };
    let mean = stress.iter().map(|s| s[0]).sum::<f64>() / stress.len() as f64;
    let worst = stress.iter().map(|s| (s[0] / exact - 1.0).abs());
    let worst = worst.fold(0.0, f64::max);
    println!(
        "{} radius {radius}: mean {:.4}, worst {worst:.3}",
        D::NAME,
        mean / exact
    );
    assert!((mean / exact - 1.0).abs() < 0.05, "{}", mean / exact);
    worst
}

#[test]
fn the_wall_carries_the_force_on_the_fluid() {
    // exact between plates: the stress is linear
    assert!(wall_stress::<D2Q9>(9.6) < 1e-3);
    // on the steps of a voxelised pipe single points are far off, whatever the grid
    assert!(wall_stress::<D3Q19>(9.6) < 0.3);
}

#[test]
fn a_history_takes_the_stress_of_a_lattice() {
    let mut h = WallShearHistory::new(1);
    h.add(&[[Pressure::new(1.0); 3]], Time::new(0.1)).unwrap();
    assert!((h.average()[0].si() - 3f64.sqrt()).abs() < 1e-12);
}
