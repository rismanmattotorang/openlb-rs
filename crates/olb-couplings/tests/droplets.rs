// SPDX-License-Identifier: GPL-3.0-or-later
//! C9, B2 and B3: droplets against theory.
use olb_boundary::Bouzidi;
use olb_cell::Params;
use olb_core::units::Length;
use olb_couplings::{FreeEnergy, FreeEnergySettings, Potential, ShanChen, ShanChenSettings};
use olb_descriptor::D2Q9;
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{
    BulkKernels, DynamicsId, Model, Order, OrderParameter, ShanChenBgk, SuperLattice,
};

type Lattice = SuperLattice<f64, D2Q9>;

struct Fluids {
    flow: Lattice,
    order: Lattice,
    coupling: FreeEnergy<f64>,
    size: [i32; 2],
}

impl Fluids {
    /// A box that is periodic along x, and along y too unless it has walls. `phi` is the order
    /// parameter at the start.
    fn new(
        size: [i32; 2],
        settings: FreeEnergySettings,
        mobility: f64,
        shear: Option<f64>,
        walls: bool,
        phi: impl Fn(f64, f64) -> f64,
    ) -> Self {
        let cells = [size[0] as usize, size[1] as usize, 1];
        let grid = CuboidDecomposition::new(2, Point::default(), Length::new(1.0), cells).unwrap();
        let grid = grid.with_periodicity([true, !walls, false]);
        let wall = |y: i32| walls && (y == 0 || y == size[1] - 1);
        let g = SuperGeometry::from_fn(grid, |r| if wall(r[1]) { 2 } else { 1 });
        let p = Params::new(1.0);
        let kernel = D2Q9::kernel(Model::Bgk, true).unwrap();
        let mut flow = SuperLattice::with_kernel(kernel, g.grid().into(), p).unwrap();
        let kernel = Box::new(OrderParameter { mobility });
        let mut order = SuperLattice::with_kernel(kernel, g.grid().into(), p).unwrap();
        for l in [&mut flow, &mut order] {
            l.order = Order::Deterministic;
            l.set_dynamics(|r| {
                Some(if wall(r[1]) {
                    DynamicsId::BOUNCE_BACK
                } else {
                    DynamicsId::BULK
                })
            });
        }
        let middle = f64::from(size[1] - 1) / 2.0;
        let speed = |y: f64| [shear.unwrap_or(0.0) * (y - middle), 0.0, 0.0];
        if shear.is_some() {
            // the surface lies half a cell off the wall cells
            let nothing = |_: Point| false;
            let (mut plates, _) = Bouzidi::new::<D2Q9>(&g, 2, 1, &nothing);
            plates.set_velocity::<D2Q9>(&g, |p| speed(p.si()[1]));
            plates.install(&mut flow).unwrap();
        }
        flow.define_equilibrium(|r| {
            (
                1.0,
                if wall(r[1]) {
                    [0.0; 3]
                } else {
                    speed(f64::from(r[1]))
                },
            )
        });
        order.define_equilibrium(|r| {
            let still = wall(r[1]);
            let phi = phi(f64::from(r[0]), f64::from(r[1]));
            (if still { 1.0 } else { phi }, [0.0; 3])
        });
        flow.initialize();
        order.initialize();
        let mut coupling = FreeEnergy::new(&flow, settings).unwrap();
        coupling.apply(&mut flow, &mut order).unwrap();
        Self {
            flow,
            order,
            coupling,
            size,
        }
    }

    fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.flow.step();
            self.order.step();
            self.coupling
                .apply(&mut self.flow, &mut self.order)
                .unwrap();
        }
    }

    fn phi(&self, x: i32, y: i32) -> f64 {
        self.order.rho_u([x, y, 0]).0
    }

    /// Amount of the first fluid with a weight. Away from the interface a cell counts as full
    /// or empty: there φ differs from ±1 a little, which would add up over a large area.
    fn sum(&self, rows: std::ops::Range<i32>, weight: impl Fn(f64, f64) -> f64) -> f64 {
        let cells = rows.flat_map(|y| (0..self.size[0]).map(move |x| (x, y)));
        cells
            .map(|(x, y)| {
                let full = (0.5 + self.phi(x, y) / 1.6).clamp(0.0, 1.0);
                full * weight(f64::from(x), f64::from(y))
            })
            .sum()
    }
}

fn settings(alpha: f64, kappa: [f64; 2]) -> FreeEnergySettings {
    FreeEnergySettings {
        alpha,
        kappa1: kappa[0],
        kappa2: kappa[1],
        angle: std::f64::consts::FRAC_PI_2,
        external: [[0.0; 3]; 2],
    }
}

/// C9, with the numbers of upstream's example youngLaplace2d: the pressure in a droplet is
/// higher by the surface tension over its radius.
#[test]
#[ignore = "physics"]
fn young_laplace() {
    let s = settings(1.5, [0.0075, 0.005]);
    for radius in [15.0, 25.0] {
        let n = 4 * radius as i32;
        let c = f64::from(n) / 2.0;
        let phi = |x: f64, y: f64| (((x - c).hypot(y - c) - radius) / (2.0 * s.alpha)).tanh();
        let mut f = Fluids::new([n, n], s, 1.0, None, false, phi);
        f.run(10_000);
        let pressure = |x, y| s.pressure(f.flow.rho_u([x, y, 0]).0, f.phi(x, y));
        let jump = pressure(n / 2, n / 2) - pressure(0, 0);
        // the radius after the start, from the area
        let area = f64::from(n * n) - f.sum(0..n, |_, _| 1.0);
        let r = (area / std::f64::consts::PI).sqrt();
        let ratio = jump * r / s.tension();
        println!("radius {r:.2}: pressure jump {jump:.3e}, {ratio:.4} of theory");
        assert!((ratio - 1.0).abs() < 0.03, "{ratio}");
    }
}

/// C9 and B3: a droplet of the first fluid on a wall takes on the angle that was asked for. It
/// starts as a cap that is 10° off, because the last degrees take long.
#[test]
#[ignore = "physics"]
fn contact_angle() {
    std::thread::scope(|scope| {
        for (degrees, start) in [(45.0, 55.0), (60.0, 70.0), (90.0, 80.0), (120.0, 110.0)] {
            scope.spawn(move || {
                let got = angle_of_droplet(degrees, start);
                println!("asked for {degrees}°, got {got:.1}°");
                assert!((got - degrees).abs() < 4.0, "{degrees} {got}");
            });
        }
    });
}

/// Area of a circular cap over the square of its radius.
fn cap(angle: f64) -> f64 {
    angle - angle.sin() * angle.cos()
}

/// Angle of a droplet after a while, from its area and height.
fn angle_of_droplet(degrees: f64, start: f64) -> f64 {
    let mut s = settings(1.5, [0.01, 0.01]);
    s.angle = degrees.to_radians();
    let (nx, ny) = (96, 44);
    let middle = 48.0;
    let start = start.to_radians();
    let radius = (320.0 / cap(start)).sqrt();
    let phi = |x: f64, y: f64| {
        let r = (x - middle).hypot(y - 0.5 + radius * start.cos());
        ((radius - r) / (2.0 * s.alpha)).tanh()
    };
    let mut f = Fluids::new([nx, ny], s, 1.0, None, true, phi);
    f.run(40_000);
    let area = f.sum(1..ny - 1, |_, _| 1.0);
    // height over the wall, at half a cell, where the order parameter changes sign
    let x = middle as i32;
    let top = (1..ny - 2).find(|&y| f.phi(x, y + 1) < 0.0).unwrap();
    let (a, b) = (f.phi(x, top), f.phi(x, top + 1));
    let height = f64::from(top) + a / (a - b) - 0.5;
    let shape = |t: f64| cap(t) / (1.0 - t.cos()).powi(2);
    let (mut low, mut high) = (0.05, std::f64::consts::PI);
    for _ in 0..60 {
        let t = 0.5 * (low + high);
        if shape(t) > area / (height * height) {
            low = t;
        } else {
            high = t;
        }
    }
    low.to_degrees()
}

/// B2: a droplet in slow shear becomes an ellipse with (a − b)/(a + b) = Ca. This is Taylor's
/// analysis in two dimensions, where the result holds for any ratio of the viscosities: at the
/// circle the normal stress differs by 6 μ E cos 2θ, and the ellipse needs 3 σ D cos 2θ / r.
#[test]
#[ignore = "physics"]
fn droplet_in_shear() {
    let s = settings(1.0, [0.01, 0.01]);
    let (n, radius) = (128, 16.0);
    let c = f64::from(n - 1) / 2.0;
    let phi = |x: f64, y: f64| ((radius - (x - c).hypot(y - c)) / (2.0 * s.alpha)).tanh();
    for capillary in [0.05, 0.1] {
        let viscosity = 1.0 / 6.0;
        let shear = capillary * s.tension() / (viscosity * radius);
        let mut f = Fluids::new([n, n], s, 1.0, Some(shear), true, phi);
        f.run(12_000);
        let rows = 1..n - 1;
        let mass = f.sum(rows.clone(), |_, _| 1.0);
        let (mx, my) = (
            f.sum(rows.clone(), |x, _| x) / mass,
            f.sum(rows.clone(), |_, y| y) / mass,
        );
        let moment =
            |g: &dyn Fn(f64, f64) -> f64| f.sum(rows.clone(), |x, y| g(x - mx, y - my)) / mass;
        let (xx, yy, xy) = (
            moment(&|x, _| x * x),
            moment(&|_, y| y * y),
            moment(&|x, y| x * y),
        );
        let (mean, off) = (0.5 * (xx + yy), (0.25 * (xx - yy).powi(2) + xy * xy).sqrt());
        let (a, b) = ((mean + off).sqrt(), (mean - off).sqrt());
        let d = (a - b) / (a + b);
        let tilt = 0.5 * (2.0 * xy).atan2(xx - yy).to_degrees();
        let r = (mass / std::f64::consts::PI).sqrt();
        println!("Ca {capillary}: deformation {d:.4}, tilt {tilt:.0}°, radius {r:.2}");
        assert!((d / capillary - 1.0).abs() < 0.1, "{d}");
        assert!((30.0..46.0).contains(&tilt));
    }
}

/// The densities of liquid and vapour at a flat interface follow from Maxwell's equal areas,
/// which the potential of 1994 satisfies. This holds for wide interfaces, so the agreement
/// gets better towards the critical point (strength −92.4).
#[test]
#[ignore = "physics"]
fn coexistence_after_maxwell() {
    let (far, near) = (coexistence(-120.0), coexistence(-100.0));
    assert!(near < 0.02 && near < far && far < 0.1, "{near} {far}");
}

/// Largest relative error of the two densities.
fn coexistence(strength: f64) -> f64 {
    let grid =
        CuboidDecomposition::new(2, Point::default(), Length::new(1.0), [128, 4, 1]).unwrap();
    let g = SuperGeometry::from_fn(grid.with_periodicity([true, true, false]), |_| 1);
    let bulk = Box::new(ShanChenBgk);
    let mut l = Lattice::with_kernel(bulk, g.grid().into(), Params::new(1.0)).unwrap();
    l.order = Order::Deterministic;
    l.set_dynamics(|_| Some(DynamicsId::BULK));
    let settings = ShanChenSettings {
        potential: Potential::ShanChen94,
        strength,
        wall: 0.0,
        external: [0.0; 3],
    };
    let mut pull = ShanChen::new(&l, settings);

    // two densities of the same pressure with ∫ (p − p₀)/ρ² dρ = 0 between them
    let p = |rho| pull.pressure(rho);
    let root = |p0: f64, mut a: f64, mut b: f64| {
        let sign = p(a) < p0;
        for _ in 0..80 {
            let m = 0.5 * (a + b);
            if (p(m) < p0) == sign { a = m } else { b = m }
        }
        a
    };
    let grid: Vec<f64> = (20..4000).map(|k| f64::from(k) * 0.25).collect();
    let top = grid.windows(2).position(|w| p(w[1]) < p(w[0])).unwrap();
    let bottom = top
        + grid[top..]
            .windows(2)
            .position(|w| p(w[1]) > p(w[0]))
            .unwrap();
    let (mut low, mut high) = (p(grid[bottom]).max(p(grid[0])), p(grid[top]));
    let mut found = [0.0; 2];
    for _ in 0..60 {
        let p0 = 0.5 * (low + high);
        found = [
            root(p0, grid[0], grid[top]),
            root(p0, grid[bottom], grid[3979]),
        ];
        let n = 4000;
        let h = (found[1] - found[0]) / f64::from(n);
        let area: f64 = (0..n)
            .map(|k| found[0] + (f64::from(k) + 0.5) * h)
            .map(|rho| (p(rho) - p0) / (rho * rho) * h)
            .sum();
        if area > 0.0 { low = p0 } else { high = p0 }
    }
    let middle = 0.5 * (found[0] + found[1]);
    let step = 0.5 * (found[1] - found[0]);
    l.define_equilibrium(|r| {
        let x = f64::from(r[0]) - 63.5;
        (
            middle + 0.9 * step * ((32.0 - x.abs()) / 2.0).tanh(),
            [0.0; 3],
        )
    });
    l.initialize();
    pull.apply(&mut l).unwrap();
    for _ in 0..20_000 {
        l.step();
        pull.apply(&mut l).unwrap();
    }
    let got = [l.rho_u([0, 0, 0]).0, l.rho_u([64, 0, 0]).0];
    println!("strength {strength}: vapour and liquid {got:.1?}, Maxwell {found:.1?}");
    let off = got.iter().zip(found).map(|(a, b)| (a / b - 1.0).abs());
    off.fold(0.0, f64::max)
}
