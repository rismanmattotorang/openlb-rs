// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2006, 2007 Jonas Latt
//! Finite-difference stress at velocity and pressure walls (Skordos).
//!
//! Upstream: src/boundary/boundaryPostProcessors{2D,3D}.hh, src/utilities/finiteDifference{,2D,3D}.h @ 11b5b76e

use olb_cell::Params;
use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_dynamics::equilibrium::regularized;
use olb_lattice::{Neighbourhood, PostStreamOperator};

/// Rebuilds a wall cell from density, velocity and the velocity gradient. Upstream has one
/// class per wall shape; the outward normal alone distinguishes them here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FiniteDifference {
    dim: usize,
    normal: [i8; 3],
}

impl FiniteDifference {
    /// Operator for a wall, edge or corner with the given outward normal.
    pub fn new(dim: usize, normal: [i8; 3]) -> Self {
        Self { dim, normal }
    }

    /// Number of walls that meet in the cell.
    fn walls(&self) -> usize {
        self.normal.iter().filter(|&&n| n != 0).count()
    }

    /// Offset of `steps` cells away from the wall along `axis`.
    fn inward(&self, axis: usize, steps: i32) -> [i32; 3] {
        std::array::from_fn(|d| {
            if d == axis {
                -steps * i32::from(self.normal[d])
            } else {
                0
            }
        })
    }

    /// Density at an edge or corner, extrapolated along the walls.
    fn density<R: Float, D: NavierStokes>(&self, at: &dyn Neighbourhood<R, D>, own: R) -> R {
        let (near, far) = match self.walls() {
            2 => (R::from_ratio(2, 3), R::from_ratio(1, 6)),
            3 => (R::from_ratio(4, 9), R::from_ratio(1, 9)),
            _ => return own,
        };
        // upstream sums from the last axis to the first
        let sum = |steps: i32| {
            (0..self.dim)
                .rev()
                .filter(|&a| self.normal[a] != 0)
                .map(|a| at.rho_u(self.inward(a, steps)).0)
                .reduce(|s, v| s + v)
                .unwrap_or(own)
        };
        near * sum(1) - far * sum(2)
    }

    /// Derivative of the velocity along `axis`.
    fn gradient<R: Float, D: NavierStokes>(
        &self,
        at: &dyn Neighbourhood<R, D>,
        axis: usize,
        u0: &[R; 3],
    ) -> [R; 3] {
        let u = |o: [i32; 3]| at.rho_u(o).1;
        if self.normal[axis] == 0 {
            let step = |s: i32| std::array::from_fn(|d| if d == axis { s } else { 0 });
            let (p, m) = (u(step(1)), u(step(-1)));
            std::array::from_fn(|b| (p[b] - m[b]) / R::int(2))
        } else {
            let (u1, u2) = (u(self.inward(axis, 1)), u(self.inward(axis, 2)));
            let sign = -R::int(self.normal[axis].into());
            std::array::from_fn(|b| {
                sign * ((-R::int(3) * u0[b] + R::int(4) * u1[b] - R::one() * u2[b]) / R::int(2))
            })
        }
    }
}

impl<R: Float, D: NavierStokes> PostStreamOperator<R, D> for FiniteDifference {
    /// Corners read edge and wall cells after these were rebuilt.
    fn level(&self) -> u8 {
        1 + u8::from(self.walls() == self.dim)
    }

    /// Flat walls before edges, axes in ascending order, positive normals first.
    fn rank(&self) -> u8 {
        let axis = self.normal.iter().position(|&n| n != 0).unwrap_or(0);
        (self.walls() * 8 + 2 * axis) as u8 + u8::from(self.normal[axis] < 0)
    }

    fn reads(&self) -> Vec<[i32; 3]> {
        (0..self.dim)
            .flat_map(|a| {
                if self.normal[a] == 0 {
                    [1, -1].map(|s| std::array::from_fn(|d| if d == a { s } else { 0 }))
                } else {
                    [1, 2].map(|s| self.inward(a, s))
                }
            })
            .collect()
    }

    fn apply(&self, at: &dyn Neighbourhood<R, D>, p: &Params<R>) -> D::Pops<R> {
        let (own, u) = at.rho_u([0; 3]);
        let rho = self.density(at, own);
        let mut du = [[R::zero(); 3]; 3];
        for (axis, du) in du.iter_mut().enumerate().take(self.dim) {
            *du = self.gradient(at, axis, &u);
        }
        let to_pi = -rho / D::inv_cs2::<R>() / p.omega;
        let mut pi = [R::zero(); 6];
        let mut k = 0;
        for a in 0..self.dim {
            for b in a..self.dim {
                pi[k] = if a == b {
                    R::int(2) * du[a][a] * to_pi
                } else {
                    (du[a][b] + du[b][a]) * to_pi
                };
                k += 1;
            }
        }
        regularized::<R, D>(rho, &u, &pi)
    }
}
