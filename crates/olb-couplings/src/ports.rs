// SPDX-License-Identifier: GPL-3.0-or-later
//! Openings for the free-energy model: channels that bring one of the two fluids, and
//! channels through which both leave.

use olb_core::Float;
use olb_descriptor::NavierStokes;
use olb_dynamics::equilibrium::second_order_all;
use olb_lattice::{LatticeError, SuperLattice};

/// How far the order parameter of a pure fluid may settle away from ±1.
const SETTLED: f64 = 0.1;

/// What an opening prescribes, in lattice units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PortKind {
    /// One fluid comes in: the order parameter is 1 for the first and −1 for the second one.
    /// The profile is a parabola over the width of the port with this mean velocity.
    Inflow {
        /// Mean velocity along the inward direction.
        velocity: f64,
        /// Order parameter. It follows the cell inside within 0.1 of this value.
        order: f64,
    },
    /// Whatever arrives leaves at this density.
    Outflow {
        /// Density, 1 for the reference pressure.
        density: f64,
    },
}

/// One opening: a straight row of cells in two dimensions, a rectangle in three. The rows
/// next to it have to be walls that act half a cell outside of it, and the cells behind it
/// must exist and have no dynamics: [`FreeEnergy`](crate::FreeEnergy) reads them. Outside of the
/// grid it would find zeros, and a wall there would attract one of the fluids.
#[derive(Clone, Copy, Debug)]
pub struct Port {
    /// First corner.
    pub from: [i32; 3],
    /// Last corner; it belongs to the opening.
    pub to: [i32; 3],
    /// Step into the domain along one axis.
    pub inward: [i32; 3],
    /// What it prescribes.
    pub kind: PortKind,
}

/// The openings of a channel for two fluids. Their cells need the bulk dynamics; after every
/// step they get equilibrium populations with the missing numbers of the next cell inside. The
/// collision that follows gives them the shape that the model of the order parameter expects,
/// which is why cells that do not collide cannot be openings.
///
/// This replaces upstream's three conditions for a free-energy opening (velocity, order
/// parameter, convective outflow) by one that needs no parameters.
#[derive(Clone, Debug, Default)]
pub struct Ports(
    /// The openings.
    pub Vec<Port>,
);

impl Ports {
    /// Prescribe the openings. Call it after every step of both lattices, before
    /// [`FreeEnergy::apply`](crate::FreeEnergy::apply).
    pub fn apply<R: Float, D: NavierStokes>(
        &self,
        flow: &mut SuperLattice<R, D>,
        order: &mut SuperLattice<R, D>,
    ) -> Result<(), LatticeError> {
        if flow.communicator().size() > 1 {
            return Err(LatticeError::Processes);
        }
        for p in &self.0 {
            let behind = std::array::from_fn(|d| p.from[d] - p.inward[d]);
            if flow.cell(behind).is_none() || flow.dynamics_at(behind).is_some() {
                return Err(LatticeError::Unsupported(
                    "an opening without empty cells behind it",
                    D::NAME,
                ));
            }
            let across = |r: [i32; 3]| -> f64 {
                let part = |d: usize| {
                    let width = f64::from(p.to[d] - p.from[d] + 1);
                    let x = (f64::from(r[d] - p.from[d]) + 0.5) / width;
                    // the sum over the middles of the cells is a little more than the integral
                    6.0 * x * (1.0 - x) / (1.0 + 0.5 / (width * width))
                };
                let sides = (0..D::D).filter(|&d| p.inward[d] == 0);
                sides.map(part).product()
            };
            for x in p.from[0]..=p.to[0] {
                for y in p.from[1]..=p.to[1] {
                    for z in p.from[2]..=p.to[2] {
                        let r = [x, y, z];
                        let next = std::array::from_fn(|d| r[d] + p.inward[d]);
                        let (rho, u) = flow.rho_u(next);
                        let inside = order.rho_u(next).0;
                        let (rho, u, phi) = match p.kind {
                            PortKind::Inflow { velocity, order } => {
                                let u = p.inward.map(|n| f64::from(n) * velocity * across(r));
                                // A pure fluid settles a little away from ±1 where surfaces are
                                // curved. A step to the exact value at the opening would be a
                                // force that holds back a part of the flow (F44).
                                let settled = (inside.to_f64() - order).clamp(-SETTLED, SETTLED);
                                (rho, u.map(R::from_f64), R::from_f64(order + settled))
                            }
                            PortKind::Outflow { density } => (R::from_f64(density), u, inside),
                        };
                        flow.set_populations(r, &second_order_all::<R, D>(rho, &u));
                        order.set_populations(r, &second_order_all::<R, D>(phi, &u));
                    }
                }
            }
        }
        Ok(())
    }
}
