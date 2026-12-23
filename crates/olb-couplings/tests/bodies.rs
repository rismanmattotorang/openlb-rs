// SPDX-License-Identifier: GPL-3.0-or-later
//! Bodies in a flow against exact solutions, and porous media against Darcy's law (C11).
use olb_cell::Params;
use olb_couplings::{Bodies, Body, Brick, Disc, Shape};
use olb_descriptor::{D2Q9, D3Q19};
use olb_dynamics::porous::porosity_from_permeability;
use olb_lattice::{BlockSpec, BulkKernels, DynamicsId, Homogenised, LatticeSpec, SuperLattice};
use std::f64::consts::PI;

fn lattice<D: BulkKernels<f64>>(
    size: [usize; 3],
    periodic: [bool; 3],
    parts: usize,
    viscosity: f64,
    wall: impl Fn([i32; 3]) -> bool,
) -> SuperLattice<f64, D> {
    let cut = |k: usize| k * size[0] / parts;
    let blocks = (0..parts)
        .map(|k| BlockSpec {
            origin: [cut(k) as i32, 0, 0],
            size: [cut(k + 1) - cut(k), size[1], size[2]],
        })
        .collect();
    let spec = LatticeSpec {
        size,
        periodic,
        blocks,
    };
    let p = Params::new(1.0 / (3.0 * viscosity + 0.5));
    let mut l = SuperLattice::with_kernel(Box::new(Homogenised), spec, p).unwrap();
    l.set_dynamics(|r| {
        Some(if wall(r) {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    l.define_equilibrium(|_| (1.0, [0.0; 3]));
    l
}

/// The space outside a disc.
struct Around(f64);

impl Shape for Around {
    fn distance(&self, p: [f64; 3]) -> f64 {
        self.0 - p[0].hypot(p[1])
    }
    fn reach(&self) -> f64 {
        self.0 + 3.0
    }
    fn volume(&self) -> f64 {
        1.0
    }
    fn moments(&self) -> [f64; 3] {
        [1.0; 3]
    }
}

/// C11: the pressure drop, here a body force, balances the friction of the medium: U = K g / ν.
/// The velocity does not depend on the relaxation time or on the way a body is cut into blocks.
#[test]
fn darcy() {
    let (permeability, g) = (2.0, 1e-6);
    for viscosity in [0.02, 0.1, 0.4] {
        let mut l = lattice::<D3Q19>([6, 4, 4], [true; 3], 2, viscosity, |_| false);
        let porosity = porosity_from_permeability(permeability, viscosity);
        assert!(porosity > 0.0 && porosity < 1.0);
        l.define_density(|_| Some(porosity));
        l.define_velocity(|_| Some([0.0; 3]));
        l.define_force(|_| [g, 0.0, 0.0]);
        l.initialize();
        (0..5000).for_each(|_| l.step());
        let u = l.rho_u([1, 2, 3]).1[0];
        let theory = permeability * g / viscosity;
        assert!((u / theory - 1.0).abs() < 1e-9, "{viscosity}: {u} {theory}");
    }
}

/// A disc that turns in a hollow cylinder: Couette's torque and velocity profile.
#[test]
#[ignore = "physics"]
fn a_disc_turns_in_a_cylinder() {
    let (inner, outer, spin, viscosity) = (12.0, 28.0, 1e-3, 0.1);
    let mut l = lattice::<D2Q9>([64, 64, 1], [false; 3], 2, viscosity, |_| false);
    l.initialize();
    let middle = [31.4, 31.7, 0.0];
    let mut bodies = Bodies::new(vec![
        Body::driven(Disc(inner), middle, [0.0; 3], [0.0, 0.0, spin]),
        Body::driven(Around(outer), middle, [0.0; 3], [0.0; 3]),
    ]);
    for _ in 0..12_000 {
        bodies.apply(&mut l).unwrap();
        l.step();
    }
    let (a, b) = (inner * inner, outer * outer);
    let torque = 4.0 * PI * viscosity * spin * a * b / (b - a);
    let (got, wall) = (bodies.bodies[0].torque[2], bodies.bodies[1].torque[2]);
    println!("torque {got:.4e} and {wall:.4e}, theory {torque:.4e}");
    assert!((got + torque).abs() < 0.04 * torque);
    assert!((got + wall).abs() < 0.01 * torque);
    let r = (51.0 - middle[0]).hypot(32.0 - middle[1]);
    let u = l.rho_u([51, 32, 0]).1[1];
    let theory = spin * a / (b - a) * (b / r - r);
    println!("velocity {u:.4e}, theory {theory:.4e}");
    assert!((u / theory - 1.0).abs() < 0.03);
}

/// A disc sinks between two walls. Its final velocity follows from the drag of O. H. Faxén,
/// Proc. R. Swed. Acad. Eng. Sci. 187 (1946): F = 4π μ U / (ln(W/d) − 0.9157 + …).
#[test]
#[ignore = "physics"]
fn a_disc_sinks_between_walls() {
    let (width, radius, viscosity) = (80usize, 8.0, 0.1);
    let mut finals = Vec::new();
    for density in [1.05, 2.0] {
        // closed at both ends; in a periodic channel the disc would drive a flow around it
        let wall = |r: [i32; 3]| r[1] == 0 || r[1] == width as i32 + 1 || r[0] % 299 == 0;
        let size = [300, width + 2, 1];
        let mut l = lattice::<D2Q9>(size, [false; 3], 1, viscosity, wall);
        l.initialize();
        let middle = [140.0, (width as f64 + 1.0) / 2.0, 0.0];
        let mut bodies = Bodies::new(vec![Body::new(Disc(radius), density, middle)]);
        let k = 2.0 * radius / width as f64;
        let factor = 4.0 * PI * viscosity
            / (-k.ln() - 0.9157 + 1.7244 * k.powi(2) - 1.7302 * k.powi(4) + 2.4056 * k.powi(6)
                - 4.5913 * k.powi(8));
        // Reynolds number 0.1
        let u = 0.1 * viscosity / (2.0 * radius);
        bodies.gravity[0] = factor * u / ((density - 1.0) * PI * radius * radius);
        for _ in 0..40_000 {
            bodies.apply(&mut l).unwrap();
            l.step();
        }
        let b = &bodies.bodies[0];
        println!(
            "density {density}: velocity {:.4e}, theory {u:.4e}",
            b.velocity[0]
        );
        assert!((b.velocity[0] / u - 1.0).abs() < 0.05);
        assert!((b.position[1] - middle[1]).abs() < 1e-6 && b.spin[2].abs() < 1e-9);
        finals.push(b.velocity[0]);
    }
    assert!((finals[0] / finals[1] - 1.0).abs() < 0.01);
}

/// B4: the power number of a two-blade paddle in a cylindrical tank without baffles. In
/// viscous flow it is A / Re with A = 14 + b/D (670 (d/D − 0.6)² + 185), after S. Nagata,
/// K. Yokoyama and H. Maeda (1956), as tabulated by H. Furukawa, Y. Kato et al.,
/// Int. J. Chem. Eng. 2012. The correlation itself scatters by about a tenth.
#[test]
#[ignore = "physics"]
fn power_of_a_paddle() {
    let (tank, paddle, blade, viscosity) = (40.0f64, 20.0f64, 8.0f64, 0.2);
    let middle = 21.0;
    let shape = blade / tank * (670.0 * (paddle / tank - 0.6f64).powi(2) + 185.0);
    let nagata = 14.0 + shape;
    let mut products = Vec::new();
    for reynolds in [0.5, 2.0] {
        let wall = |r: [i32; 3]| {
            let [x, y, z] = r.map(f64::from);
            (x - middle).hypot(y - middle) > 0.5 * tank || z < 0.5 || z > tank + 0.5
        };
        let mut l = lattice::<D3Q19>([43, 43, 42], [false; 3], 2, viscosity, wall);
        l.initialize();
        // turns per step
        let n = reynolds * viscosity / (paddle * paddle);
        let brick = Brick([0.5 * paddle, 1.0, 0.5 * blade]);
        let centre = [middle, middle, 0.5 * (tank + 1.0)];
        let spin = [0.0, 0.0, 2.0 * PI * n];
        let mut bodies = Bodies::new(vec![Body::driven(brick, centre, [0.0; 3], spin)]);
        let (steps, tail) = (3000, 1000);
        let mut torque = 0.0;
        for step in 0..steps {
            bodies.apply(&mut l).unwrap();
            l.step();
            if step >= steps - tail {
                torque -= bodies.bodies[0].torque[2] / f64::from(tail);
            }
        }
        // Np Re, with Np = 2π n T / (n³ d⁵)
        let product = 2.0 * PI * torque / (n * paddle.powi(3) * viscosity);
        println!("Re {reynolds}: Np Re = {product:.2}, Nagata {nagata:.2}");
        products.push(product);
    }
    assert!((products[0] / products[1] - 1.0).abs() < 0.05);
    assert!(products.iter().all(|p| (p / nagata - 1.0).abs() < 0.15));
}
