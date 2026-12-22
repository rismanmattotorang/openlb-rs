// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2022 Michael Crocoll, Adrian Kummerlaender, Shota Ito, Anas Selmi
//! Interpolated bounce-back for curved walls.
//!
//! A population that hits a wall between two lattice cells comes back from the place where
//! the wall really is, not from half-way. The distance `q ∈ [0, 1]` along each link, measured
//! from the fluid cell in units of the link, selects the interpolation (Bouzidi, Firdaouss
//! and Lallemand, 2001, doi:10.1063/1.1399290).
//!
//! Upstream: src/boundary/setBouzidiBoundary.h @ 11b5b76e

use crate::BoundaryError;
use olb_cell::Params;
use olb_core::Float;
use olb_core::units::Length;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_geometry::{Point, SuperGeometry, Surface};
use olb_lattice::{Neighbourhood, PostStreamOperator, SuperLattice};
use std::collections::BTreeMap;
use std::sync::Arc;

type Position = [i32; 3];

/// One link from a cell into a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Link<R> {
    /// Population that travels into the wall.
    pop: usize,
    /// Distance to the wall in units of the link.
    q: R,
    /// Wall velocity projected onto the link, in lattice units.
    velocity: Option<R>,
}

/// Wall distances and wall velocities of the cells around a body.
#[derive(Clone, Debug, Default)]
pub struct Bouzidi<R> {
    links: BTreeMap<Position, Vec<Link<R>>>,
}

fn add(a: Position, c: [i8; 3]) -> Position {
    std::array::from_fn(|d| a[d] + i32::from(c[d]))
}

/// Links that needed the fall-back to half-way bounce-back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fallback {
    /// All links into the body.
    pub links: usize,
    /// The surface was not found within the link.
    pub missed: usize,
    /// No second fluid cell to interpolate from, or no fluid cell at all.
    pub enclosed: usize,
}

impl<R: Float> Bouzidi<R> {
    /// Measure the distance from every cell next to `material` to the surface of the body.
    pub fn new<D: Descriptor>(
        geometry: &SuperGeometry,
        material: u16,
        fluid: u16,
        body: &dyn Surface,
    ) -> (Self, Fallback) {
        let mut links = BTreeMap::<Position, Vec<Link<R>>>::new();
        let mut fallback = Fallback::default();
        let grid = geometry.grid();
        let dx = grid.dx().si();
        let half = R::from_ratio(1, 2);
        for solid in grid.iter().filter(|&r| geometry.get(r) == material) {
            for i in 1..D::Q {
                let c = D::C[i];
                // not wrapped: the cell's position enters the distance
                let near = add(solid, c);
                let Some(cell) = grid.wrap(near) else {
                    continue;
                };
                let kind = geometry.get(near);
                // OpenLB also puts operators on the cells inside the body. No fluid cell
                // reads what they write, so they are left out here (finding F18).
                if kind == 0 || kind == material {
                    continue;
                }
                fallback.links += 1;
                let far = geometry.get(add(near, c));
                let q = if kind != fluid || far != fluid {
                    fallback.enclosed += 1;
                    half
                } else {
                    let norm = f64::from(c.iter().map(|&c| i32::from(c * c)).sum::<i32>()).sqrt();
                    let direction = Point(c.map(|c| Length::new(-dx * f64::from(c))));
                    let distance = body.distance(grid.position(near), direction);
                    match distance.map(|d| d.si() / (dx * norm)) {
                        Some(q) if (0.0..=1.0).contains(&q) => R::from_f64(q),
                        _ => {
                            fallback.missed += 1;
                            half
                        }
                    }
                };
                let pop = usize::from(D::OPPOSITE[i]);
                let list = links.entry(cell).or_default();
                list.push(Link {
                    pop,
                    q,
                    velocity: None,
                });
            }
        }
        links.values_mut().for_each(|l| l.sort_by_key(|l| l.pop));
        (Self { links }, fallback)
    }

    /// Let the wall move: `u` gives the velocity in lattice units at a point of the surface.
    pub fn set_velocity<D: Descriptor>(
        &mut self,
        geometry: &SuperGeometry,
        u: impl Fn(Point) -> [f64; 3],
    ) {
        let grid = geometry.grid();
        let dx = grid.dx().si();
        for (&cell, links) in &mut self.links {
            let at = grid.position(cell).si();
            for l in links {
                let c = D::C[l.pop].map(f64::from);
                let q = l.q.to_f64();
                let hit = std::array::from_fn(|d| Length::new(at[d] + q * dx * c[d]));
                let u = u(Point(hit));
                let along = (1..D::D).fold(c[0] * u[0], |s, d| s + c[d] * u[d]);
                l.velocity = Some(R::from_f64(along));
            }
        }
    }

    /// Distances at a cell as OpenLB stores them: −1 where no link hits the wall.
    pub fn distances<D: Descriptor>(&self, cell: Position) -> D::Pops<R> {
        let links = self.links.get(&cell);
        let find = |i| links.into_iter().flatten().find(|l| l.pop == i);
        D::pops(|i| find(i).map_or(-R::one(), |l| l.q))
    }

    /// Wall velocities along the links of a cell; zero where there is no link.
    pub fn velocities<D: Descriptor>(&self, cell: Position) -> D::Pops<R> {
        let links = self.links.get(&cell);
        let find = |i| links.into_iter().flatten().find(|l| l.pop == i);
        D::pops(|i| find(i).and_then(|l| l.velocity).unwrap_or(R::zero()))
    }

    /// Run the boundary condition on a lattice.
    pub fn install<D: NavierStokes>(
        self,
        lattice: &mut SuperLattice<R, D>,
    ) -> Result<(), BoundaryError> {
        let cells: Vec<Position> = self.links.keys().copied().collect();
        Ok(lattice.add_operator(Arc::new(self), &cells)?)
    }
}

impl<R: Float, D: NavierStokes> PostStreamOperator<R, D> for Bouzidi<R> {
    /// Before the finite-difference walls, as upstream (priority −1).
    fn level(&self) -> u8 {
        0
    }
    fn reads(&self) -> Vec<Position> {
        D::C[1..].iter().map(|c| c.map(i32::from)).collect()
    }
    fn apply(&self, at: &dyn Neighbourhood<R, D>, _: &Params<R>) -> D::Pops<R> {
        let mut f = at.cell([0; 3]).pops;
        let Some(links) = self.links.get(&at.position()) else {
            return f;
        };
        let (one, two, half) = (R::one(), R::int(2), R::from_ratio(1, 2));
        for l in links {
            let (i, o, q) = (l.pop, usize::from(D::OPPOSITE[l.pop]), l.q);
            let c = D::C[i].map(i32::from);
            let own = f.as_ref()[i];
            let wall = l.velocity.map(|v| v * D::t::<R>(i) * D::inv_cs2::<R>());
            f.as_mut()[o] = if q > R::zero() {
                // both populations left their cells towards the wall one step ago
                let hit = at.population(c, i);
                let behind = at.population(c.map(|c| -c), o);
                let mut near = two * q * hit + (one - two * q) * own;
                let mut far = half / q * hit + half * (two * q - one) / q * behind;
                if let Some(v) = wall {
                    near = near - two * v;
                    far = far - one / q * v;
                }
                // the wall distance is geometry, not data of the cell: branching is allowed
                if q <= half { near } else { far }
            } else {
                match wall {
                    Some(v) => own - two * v,
                    None => own,
                }
            };
        }
        f
    }
}
