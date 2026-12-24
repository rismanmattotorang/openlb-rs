// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2008 Orestis Malaspinas, Andrea Parmigiani, Jonas Latt
//   Copyright (C) 2022 Nando Suntoyo, Adrian Kummerlaender
//! Lattices that drive each other, and bodies in a flow.
#![forbid(unsafe_code)]

mod bodies;
mod ports;
mod surface;
mod two_phase;

pub use bodies::{Ball, Bodies, Body, Brick, Disc, Motion, Shape};
pub use ports::{Port, PortKind, Ports};
pub use surface::{Content, FreeSurface, SurfaceSettings};
pub use two_phase::{FreeEnergy, FreeEnergySettings, Potential, ShanChen, ShanChenSettings};

use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_lattice::{LatticeError, SuperLattice, couple};

/// Buoyancy after Boussinesq: a temperature lattice pushes the flow, the flow carries the
/// temperature.
///
/// Upstream: NavierStokesAdvectionDiffusionCoupling in
/// src/dynamics/navierStokesAdvectionDiffusionCoupling.h @ 11b5b76e
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Boussinesq<R> {
    /// Body force per unit mass and unit of temperature, in lattice units.
    pub buoyancy: [R; 3],
    /// Temperature without a force, in lattice units.
    pub reference: R,
}

impl<R: Float> Boussinesq<R> {
    /// Update the force of the flow from the temperature, then the velocity of the
    /// temperature lattice from the flow. Call it after both lattices have made their step.
    pub fn apply<F: Descriptor, T: Descriptor>(
        &self,
        flow: &mut SuperLattice<R, F>,
        heat: &mut SuperLattice<R, T>,
    ) -> Result<(), LatticeError> {
        couple(flow, heat, |flow, heat| {
            let difference = heat.rho_u().0 - self.reference;
            flow.set_force(self.buoyancy.map(|b| b * difference));
            heat.set_velocity(flow.rho_u().1);
        })
    }

    /// The same, but the temperature is carried by the mass flux `ρu` instead of the
    /// velocity. In a steady flow the mass flux has no divergence; the velocity has one
    /// wherever the density changes, for example along a channel with a pressure drop, and
    /// the transport equation turns that into a source of heat proportional to the
    /// temperature in lattice units (finding F46).
    pub fn apply_with_mass_flux<F: Descriptor, T: Descriptor>(
        &self,
        flow: &mut SuperLattice<R, F>,
        heat: &mut SuperLattice<R, T>,
    ) -> Result<(), LatticeError> {
        couple(flow, heat, |flow, heat| {
            let difference = heat.rho_u().0 - self.reference;
            flow.set_force(self.buoyancy.map(|b| b * difference));
            let (rho, u) = flow.rho_u();
            heat.set_velocity(u.map(|u| rho * u));
        })
    }
}
