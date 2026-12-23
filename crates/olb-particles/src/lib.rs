// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2021 Nicolas Hafen, Mathias J. Krause
//! Particles much smaller than a cell. The flow carries them; they do not act on it.
//!
//! All numbers are in lattice units, with the density of the fluid as 1.
#![forbid(unsafe_code)]

use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_lattice::SuperLattice;
use rayon::prelude::*;
use std::f64::consts::PI;

type V3 = [f64; 3];

/// What became of a particle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// It moves with the flow.
    Moving,
    /// It stuck to a wall in this step.
    Deposited(u64),
    /// It left through the opening with this number.
    Escaped(u32),
}

/// What is at a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Fluid.
    Fluid,
    /// A wall, or so close to one that the particle touches it.
    Wall,
    /// An opening with its number.
    Opening(u32),
}

/// A small sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    /// Centre.
    pub position: V3,
    /// Velocity.
    pub velocity: V3,
    /// Radius.
    pub radius: f64,
    /// Mass.
    pub mass: f64,
    /// What became of it.
    pub state: State,
    acceleration: V3,
}

impl Particle {
    /// A sphere with a density relative to the fluid.
    pub fn new(position: V3, velocity: V3, radius: f64, density: f64) -> Self {
        let mass = density * 4.0 / 3.0 * PI * radius.powi(3);
        Self::with_mass(position, velocity, radius, mass)
    }

    /// The same with a mass.
    pub fn with_mass(position: V3, velocity: V3, radius: f64, mass: f64) -> Self {
        Self {
            position,
            velocity,
            radius,
            mass,
            state: State::Moving,
            acceleration: [0.0; 3],
        }
    }
}

/// Resistance of a sphere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Drag {
    /// Creeping flow around the sphere: Reynolds number far below 1.
    Stokes,
    /// With the factor `1 + 0.15 Re^0.687` of L. Schiller and A. Naumann (1933), for Reynolds
    /// numbers up to about 800. This one is the default.
    #[default]
    SchillerNaumann,
}

/// A cloud of particles.
#[derive(Clone, Debug)]
pub struct Particles {
    /// The particles.
    pub particles: Vec<Particle>,
    /// Kinematic viscosity of the fluid.
    pub viscosity: f64,
    /// Resistance of the particles.
    pub drag: Drag,
    /// Gravity. The buoyancy is taken into account.
    pub gravity: V3,
    steps: u64,
}

impl Particles {
    /// Particles without gravity.
    pub fn new(particles: Vec<Particle>, viscosity: f64) -> Self {
        Self {
            particles,
            viscosity,
            drag: Drag::default(),
            gravity: [0.0; 3],
            steps: 0,
        }
    }

    /// One time step through the flow as it is now. `place` says what is at the new place of
    /// a particle with a radius; particles that touch a wall stay there.
    ///
    /// Upstream: BlockLatticeStokesDragForce in src/functors/lattice/latticeStokesDragForce.hh
    /// and velocityVerletTranslation in src/particles/functions/particleMotionFunctions.h
    /// @ 11b5b76e. Upstream adds gravity outside of the implicit drag; so its particles sink
    /// too fast by `g Δt`. Here gravity is inside.
    ///
    /// # Panics
    /// If another process holds a cell around a particle.
    pub fn step<R: Float, D: Descriptor>(
        &mut self,
        flow: &SuperLattice<R, D>,
        place: impl Fn(V3, f64) -> Place + Sync,
    ) {
        let (steps, viscosity, drag, gravity) =
            (self.steps, self.viscosity, self.drag, self.gravity);
        let moving = self.particles.par_iter_mut();
        moving.filter(|p| p.state == State::Moving).for_each(|p| {
            let fluid = velocity_at(flow, p.position);
            let c1 = 6.0 * PI * viscosity;
            let mut c = c1 * p.radius * 1.0 / p.mass;
            if drag == Drag::SchillerNaumann {
                let slip = (0..3).map(|d| (fluid[d] - p.velocity[d]).powi(2));
                let reynolds = 2.0 * p.radius * slip.sum::<f64>().sqrt() / viscosity;
                c *= 1.0 + 0.15 * reynolds.powf(0.687);
            }
            let c2 = 1.0 / (1.0 + c);
            let displaced = 4.0 / 3.0 * PI * p.radius.powi(3);
            let buoyant = 1.0 - displaced / p.mass;
            for d in 0..D::D {
                let v = p.velocity[d];
                let force = p.mass * ((c * fluid[d] + v) * c2 - v);
                let acceleration = force * (1.0 / p.mass) + buoyant * gravity[d] * c2;
                p.position[d] = p.position[d] + v + 0.5 * p.acceleration[d];
                p.velocity[d] = v + 0.5 * (p.acceleration[d] + acceleration);
                p.acceleration[d] = acceleration;
            }
            p.state = match place(p.position, p.radius) {
                Place::Fluid => State::Moving,
                Place::Wall => State::Deposited(steps),
                Place::Opening(k) => State::Escaped(k),
            };
        });
        self.steps += 1;
    }

    /// Share of the particles on walls.
    pub fn deposited(&self) -> f64 {
        let there = |p: &&Particle| matches!(p.state, State::Deposited(_));
        self.particles.iter().filter(there).count() as f64 / self.particles.len().max(1) as f64
    }

    /// Number of particles that still move.
    pub fn moving(&self) -> usize {
        let moves = |p: &&Particle| p.state == State::Moving;
        self.particles.iter().filter(moves).count()
    }
}

/// Velocity between the cells, linear along every axis.
///
/// Upstream: src/functors/lattice/latticeInterpPhysVelocity3D.hh @ 11b5b76e
fn velocity_at<R: Float, D: Descriptor>(flow: &SuperLattice<R, D>, p: V3) -> V3 {
    let floor = p.map(f64::floor);
    let d: V3 = std::array::from_fn(|k| p[k] - floor[k]);
    let e = d.map(|d| 1.0 - d);
    let mut sum = [0.0; 3];
    for z in 0..2 {
        for x in 0..2 {
            for y in 0..2 {
                let o = [x, y, z];
                let w: V3 = std::array::from_fn(|k| if o[k] == 1 { d[k] } else { e[k] });
                let weight = w[0] * w[1] * w[2];
                if weight != 0.0 {
                    let u = flow
                        .rho_u(std::array::from_fn(|k| floor[k] as i32 + o[k]))
                        .1;
                    for k in 0..3 {
                        sum[k] += u[k].to_f64() * weight;
                    }
                }
            }
        }
    }
    sum
}
