// SPDX-License-Identifier: GPL-3.0-or-later
//! Rigid bodies in a flow: impellers, valves, drops of solid.
//!
//! A body covers cells of the lattice: there the porosity falls from 1 to 0 over a smooth edge,
//! and the collision [`Homogenised`](olb_lattice::Homogenised) pulls the fluid towards the
//! velocity of the body. What the fluid loses in momentum drives the body. All numbers are in
//! lattice units.

use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_dynamics::porous::homogenised_drag;
use olb_lattice::{LatticeError, SuperLattice};
use std::f64::consts::PI;

type V3 = [f64; 3];

/// The form of a body in its own frame, with the centre of mass in the origin.
pub trait Shape: Send + Sync {
    /// Distance from the surface, negative inside.
    fn distance(&self, p: V3) -> f64;
    /// Radius of a ball around the origin that contains the body.
    fn reach(&self) -> f64;
    /// Volume; the area in two dimensions.
    fn volume(&self) -> f64;
    /// Moments of inertia about the three axes at unit density. The axes have to be principal
    /// ones. Two dimensions use the last only.
    fn moments(&self) -> V3;
}

/// A disc in two dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Disc(
    /// Radius.
    pub f64,
);

impl Shape for Disc {
    fn distance(&self, p: V3) -> f64 {
        p[0].hypot(p[1]) - self.0
    }
    fn reach(&self) -> f64 {
        self.0
    }
    fn volume(&self) -> f64 {
        PI * self.0 * self.0
    }
    fn moments(&self) -> V3 {
        [0.0, 0.0, 0.5 * self.volume() * self.0 * self.0]
    }
}

/// A ball.
#[derive(Clone, Copy, Debug)]
pub struct Ball(
    /// Radius.
    pub f64,
);

impl Shape for Ball {
    fn distance(&self, p: V3) -> f64 {
        dot(p, p).sqrt() - self.0
    }
    fn reach(&self) -> f64 {
        self.0
    }
    fn volume(&self) -> f64 {
        4.0 / 3.0 * PI * self.0.powi(3)
    }
    fn moments(&self) -> V3 {
        [0.4 * self.volume() * self.0 * self.0; 3]
    }
}

/// A block with half of its edges. In two dimensions the last one has to be 1/2.
#[derive(Clone, Copy, Debug)]
pub struct Brick(
    /// Half of the edges.
    pub V3,
);

impl Shape for Brick {
    fn distance(&self, p: V3) -> f64 {
        let q: V3 = std::array::from_fn(|d| p[d].abs() - self.0[d]);
        let outside = q.map(|q| q.max(0.0));
        dot(outside, outside).sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
    }
    fn reach(&self) -> f64 {
        dot(self.0, self.0).sqrt()
    }
    fn volume(&self) -> f64 {
        8.0 * self.0[0] * self.0[1] * self.0[2]
    }
    fn moments(&self) -> V3 {
        let [a, b, c] = self.0.map(|h| h * h);
        let third = self.volume() / 3.0;
        [third * (b + c), third * (a + c), third * (a + b)]
    }
}

/// What moves a body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    /// It keeps its velocity and spin, whatever the fluid does.
    Driven,
    /// Fluid and external acceleration move it.
    Free,
}

/// A rigid body.
pub struct Body {
    shape: Box<dyn Shape>,
    /// Density relative to the fluid. A free body heavier or lighter than the fluid sinks or
    /// rises with [`Bodies::gravity`].
    pub density: f64,
    /// What moves it.
    pub motion: Motion,
    /// Centre of mass.
    pub position: V3,
    /// Velocity of the centre of mass.
    pub velocity: V3,
    /// Angular velocity in the frame of the lattice.
    pub spin: V3,
    /// Force of the fluid during the last step.
    pub force: V3,
    /// Torque of the fluid about the centre of mass during the last step.
    pub torque: V3,
    /// Orientation as a unit quaternion, the scalar part first.
    turn: [f64; 4],
    acceleration: V3,
    spin_up: V3,
}

impl Body {
    /// A resting free body.
    pub fn new(shape: impl Shape + 'static, density: f64, position: V3) -> Self {
        Self {
            shape: Box::new(shape),
            density,
            motion: Motion::Free,
            position,
            velocity: [0.0; 3],
            spin: [0.0; 3],
            force: [0.0; 3],
            torque: [0.0; 3],
            turn: [1.0, 0.0, 0.0, 0.0],
            acceleration: [0.0; 3],
            spin_up: [0.0; 3],
        }
    }

    /// A body with a velocity and a spin that never change.
    pub fn driven(shape: impl Shape + 'static, position: V3, velocity: V3, spin: V3) -> Self {
        Self {
            motion: Motion::Driven,
            velocity,
            spin,
            ..Self::new(shape, 1.0, position)
        }
    }

    /// The axes of the body in the frame of the lattice.
    pub fn axes(&self) -> [V3; 3] {
        let [w, x, y, z] = self.turn;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + w * z),
                2.0 * (x * z - w * y),
            ],
            [
                2.0 * (x * y - w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z + w * x),
            ],
            [
                2.0 * (x * z + w * y),
                2.0 * (y * z - w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Velocity of the body at a place given relative to its centre.
    fn at(&self, r: V3) -> V3 {
        let turn = cross(self.spin, r);
        std::array::from_fn(|d| self.velocity[d] + turn[d])
    }

    /// One time step. The cells under the body hold fluid that has to be moved too; its
    /// inertia is taken from the step before, after Z.-G. Feng and E. E. Michaelides,
    /// Comput. Fluids 38 (2009), 370.
    fn advance(&mut self, gravity: V3, flat: bool) {
        if self.motion == Motion::Free {
            let (volume, density) = (self.shape.volume(), self.density);
            for d in 0..3 {
                let weight = (density - 1.0) * volume * gravity[d];
                let inner = volume * self.acceleration[d];
                self.acceleration[d] = (self.force[d] + weight + inner) / (density * volume);
                self.velocity[d] += self.acceleration[d];
            }
            // Euler's equations in the frame of the body
            let axes = self.axes();
            let into = |v: V3| -> V3 { std::array::from_fn(|k| dot(axes[k], v)) };
            let (torque, spin, before) = (into(self.torque), into(self.spin), into(self.spin_up));
            let moments = self.shape.moments();
            let momentum: V3 = std::array::from_fn(|k| density * moments[k] * spin[k]);
            let gyro = cross(spin, momentum);
            let change: V3 = std::array::from_fn(|k| {
                if flat && k < 2 {
                    return 0.0;
                }
                (torque[k] + moments[k] * before[k] - gyro[k]) / (density * moments[k])
            });
            for d in 0..3 {
                self.spin_up[d] = (0..3).map(|k| axes[k][d] * change[k]).sum();
                self.spin[d] += self.spin_up[d];
            }
        }
        for d in 0..3 {
            self.position[d] += self.velocity[d];
        }
        let angle = dot(self.spin, self.spin).sqrt();
        if angle > 0.0 {
            let (sin, cos) = (0.5 * angle).sin_cos();
            let [x, y, z] = self.spin.map(|s| s / angle * sin);
            let [a, b, c, d] = self.turn;
            let q = [
                cos * a - x * b - y * c - z * d,
                cos * b + x * a + y * d - z * c,
                cos * c + y * a + z * b - x * d,
                cos * d + z * a + x * c - y * b,
            ];
            let norm = q.iter().map(|q| q * q).sum::<f64>().sqrt();
            self.turn = q.map(|q| q / norm);
        }
    }
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A cell under a body.
struct Cover {
    cell: [i32; 3],
    porosity: f64,
    body: usize,
    /// Place relative to the centre of the body.
    arm: V3,
}

/// All bodies in a flow. They do not touch each other: there is no contact force, and a cell
/// under two bodies belongs to the one that covers more of it.
pub struct Bodies {
    /// The bodies.
    pub bodies: Vec<Body>,
    /// Acceleration that acts on free bodies because their density differs from the fluid.
    pub gravity: V3,
    /// Width of the edge over which the porosity changes, in cells.
    pub edge: f64,
    covered: Vec<Cover>,
}

impl Bodies {
    /// Bodies with an edge of one cell and without gravity.
    pub fn new(bodies: Vec<Body>) -> Self {
        Self {
            bodies,
            gravity: [0.0; 3],
            edge: 1.0,
            covered: Vec::new(),
        }
    }

    /// Cells under the bodies, in the order of the grid.
    fn cover(&self, size: [usize; 3], periodic: [bool; 3], dimension: usize) -> Vec<Cover> {
        let mut cover = Vec::new();
        for (k, body) in self.bodies.iter().enumerate() {
            let axes = body.axes();
            let reach = body.shape.reach() + 0.5 * self.edge;
            let range = |d: usize| {
                if d >= dimension {
                    return 0..=0;
                }
                let (low, high) = (body.position[d] - reach, body.position[d] + reach);
                let (mut low, mut high) = (low.ceil() as i32, high.floor() as i32);
                if !periodic[d] {
                    low = low.max(0);
                    high = high.min(size[d] as i32 - 1);
                }
                low..=high
            };
            for x in range(0) {
                for y in range(1) {
                    for z in range(2) {
                        let r = [x, y, z];
                        let arm: V3 = std::array::from_fn(|d| {
                            if d < dimension {
                                f64::from(r[d]) - body.position[d]
                            } else {
                                0.0
                            }
                        });
                        let own = std::array::from_fn(|k| dot(axes[k], arm));
                        let depth = 0.5 - body.shape.distance(own) / self.edge;
                        if depth <= 0.0 {
                            continue;
                        }
                        // a sine from 1 outside to 0 inside
                        let porosity = (0.5 * PI * depth.min(1.0)).cos().powi(2);
                        cover.push(Cover {
                            cell: std::array::from_fn(|d| r[d].rem_euclid(size[d] as i32)),
                            porosity: if depth >= 1.0 { 0.0 } else { porosity },
                            body: k,
                            arm,
                        });
                    }
                }
            }
        }
        cover.sort_by(|a, b| {
            let by_cell = a.cell.cmp(&b.cell);
            by_cell.then(a.porosity.total_cmp(&b.porosity))
        });
        cover.dedup_by_key(|c| c.cell);
        cover
    }

    /// Put the bodies into the flow, find the forces of the coming step and move the bodies.
    /// Call it before every step of a lattice that collides with
    /// [`Homogenised`](olb_lattice::Homogenised). Only cells with the bulk dynamics take part.
    ///
    /// The method and the smooth edge are those of upstream's resolved particles; the force
    /// comes from the exchange of momentum with the porosity field instead of single links.
    /// If several processes share the lattice, all of them must hold the same bodies and call
    /// this; the bodies then move alike everywhere, with the bits of a single process.
    ///
    /// Upstream: src/particles/resolved/ and src/fsi/ @ 11b5b76e
    pub fn apply<R: Float, D: NavierStokes>(
        &mut self,
        flow: &mut SuperLattice<R, D>,
    ) -> Result<(), LatticeError> {
        let old = self.covered.iter().map(|c| c.cell);
        flow.change(old, |cell, _| {
            cell.set_density(R::one());
            cell.set_velocity([R::zero(); 3]);
        });
        let (size, periodic) = (flow.spec().size, flow.spec().periodic);
        self.covered = self.cover(size, periodic, D::D);
        let (bodies, covered) = (&self.bodies, &self.covered);
        let cells: Vec<_> = covered.iter().map(|c| c.cell).collect();
        let mut drags = vec![[R::zero(); 3]; covered.len()];
        flow.change(cells.iter().copied(), |cell, k| {
            let c = &covered[k];
            cell.set_density(R::from_f64(c.porosity));
            cell.set_velocity(bodies[c.body].at(c.arm).map(R::from_f64));
            let porosity = R::from_f64(c.porosity);
            drags[k] = homogenised_drag::<R, D, _>(&cell.local(), porosity);
        });
        let drags = flow.share(&cells, 3, |k, out| out.extend(drags[k]));
        let mut sums = vec![[[0.0f64; 3]; 2]; self.bodies.len()];
        for (c, drag) in covered.iter().zip(drags.as_chunks::<3>().0) {
            let drag = drag.map(R::to_f64);
            let torque = cross(c.arm, drag);
            let sum = &mut sums[c.body];
            for d in 0..3 {
                sum[0][d] += drag[d];
                sum[1][d] += torque[d];
            }
        }
        for (body, [force, torque]) in self.bodies.iter_mut().zip(sums) {
            (body.force, body.torque) = (force, torque);
            body.advance(self.gravity, D::D == 2);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A free brick keeps its angular momentum and its energy while it tumbles.
    #[test]
    fn tumbling_keeps_angular_momentum() {
        let mut b = Body::new(Brick([3.0, 2.0, 1.0]), 3.0, [0.0; 3]);
        b.spin = [2e-4, 1e-3, 3e-4];
        let momentum = |b: &Body| -> V3 {
            let (axes, m) = (b.axes(), b.shape.moments());
            std::array::from_fn(|d| {
                (0..3)
                    .map(|k| axes[k][d] * m[k] * dot(axes[k], b.spin))
                    .sum()
            })
        };
        let start = momentum(&b);
        for _ in 0..20_000 {
            // nothing pushes; the inertia of the fluid inside is part of the force
            let (axes, m) = (b.axes(), b.shape.moments());
            b.torque = std::array::from_fn(|d| {
                (0..3)
                    .map(|k| -axes[k][d] * m[k] * dot(axes[k], b.spin_up))
                    .sum()
            });
            b.advance([0.0; 3], false);
        }
        let end = momentum(&b);
        let size = dot(start, start).sqrt();
        for d in 0..3 {
            assert!((end[d] - start[d]).abs() < 0.01 * size, "{start:?} {end:?}");
        }
        // it did turn over
        assert!(b.axes()[1][1] < 0.99);
    }

    #[test]
    fn a_quarter_turn() {
        let mut b = Body::driven(Disc(1.0), [0.0; 3], [0.0; 3], [0.0, 0.0, PI / 200.0]);
        (0..100).for_each(|_| b.advance([0.0; 3], true));
        let x = b.axes()[0];
        assert!((x[1] - 1.0).abs() < 1e-12 && x[0].abs() < 1e-12, "{x:?}");
    }
}
