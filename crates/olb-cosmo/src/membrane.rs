// SPDX-License-Identifier: GPL-3.0-or-later
//! Permeation through a membrane, as in a diffusion cell: the substance is kept at a constant
//! concentration on one side and carried away on the other.

use olb_boundary::{BoundaryError, set_fixed_value};
use olb_cell::Params;
use olb_core::units::{Length, Time, Velocity, Viscosity};
use olb_descriptor::D2Q5;
use olb_dynamics::advection_diffusion::{Transport, first_order_all};
use olb_geometry::{CuboidDecomposition, DecompositionError, Point, SuperGeometry};
use olb_lattice::{DynamicsId, LatticeError, Order, SuperLattice};

/// What the substance has to cross.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Membrane {
    /// The same material everywhere.
    Homogeneous {
        /// Thickness.
        thickness: Length,
    },
    /// Outermost layer of the skin: dead cells as bricks in a mortar of lipids. The bricks let
    /// nothing through, and every row is shifted by half a brick. After A. S. Michaels et
    /// al., AIChE J. 21 (1975), 985-996.
    BrickAndMortar {
        /// Rows of bricks.
        rows: usize,
        /// Extent of a brick across the membrane.
        height: Length,
        /// Extent of a brick along the membrane.
        width: Length,
        /// Width of the mortar on all sides.
        gap: Length,
    },
}

/// Result of a permeation experiment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Permeation {
    /// Steady flux per area over the concentration of the donor.
    pub permeability: Velocity,
    /// Where the straight part of the released amount over time, prolonged, meets zero.
    pub lag: Time,
}

/// Why an experiment cannot run.
#[derive(Debug, thiserror::Error)]
pub enum MembraneError {
    /// A length or the diffusivity is not positive, or the cells do not fit.
    #[error("membrane: {0}")]
    Invalid(&'static str),
    /// The amounts did not settle.
    #[error("the flux is not steady after {0} steps")]
    NotSteady(u64),
    /// No grid.
    #[error(transparent)]
    Grid(#[from] DecompositionError),
    /// No lattice.
    #[error(transparent)]
    Lattice(#[from] LatticeError),
    /// No boundary.
    #[error(transparent)]
    Boundary(#[from] BoundaryError),
}

const MATERIAL: u16 = 1;
const DONOR: u16 = 2;
const RECEIVER: u16 = 3;
const BRICK: u16 = 4;

impl Membrane {
    /// Thickness from the donor to the receiver.
    pub fn thickness(&self) -> Length {
        match *self {
            Self::Homogeneous { thickness } => thickness,
            Self::BrickAndMortar {
                rows, height, gap, ..
            } => (height + gap) * rows as f64 + gap,
        }
    }

    /// The exact result for a homogeneous membrane: `D/L` and `L²/(6 D)`. J. Crank, The
    /// Mathematics of Diffusion, 2nd ed. (1975), section 4.3.3.
    pub fn homogeneous(thickness: Length, diffusivity: Viscosity) -> Permeation {
        let (l, d) = (thickness.si(), diffusivity.si());
        Permeation {
            permeability: diffusivity / thickness,
            lag: Time::new(l * l / (6.0 * d)),
        }
    }

    /// Simulate the experiment on cells of the size `dx`. The substance diffuses with
    /// `diffusivity` in the membrane or in its mortar.
    pub fn permeate(
        &self,
        diffusivity: Viscosity,
        dx: Length,
    ) -> Result<Permeation, MembraneError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(diffusivity.si()) || !positive(dx.si()) {
            return Err(MembraneError::Invalid(
                "diffusivity and dx must be positive",
            ));
        }
        let cells = |l: Length| -> Result<usize, MembraneError> {
            let n = l / dx;
            if !positive(n) || n > 1e5 || (n - n.round()).abs() > 1e-6 * n || n < 0.5 {
                let why = "every length must be a multiple of dx, up to 100000";
                return Err(MembraneError::Invalid(why));
            }
            Ok(n.round() as usize)
        };
        let across = cells(self.thickness())?;
        if across < 4 {
            return Err(MembraneError::Invalid("needs 4 cells across or more"));
        }
        // the donor and the receiver lie on the first and the last cell
        let (along, bricks) = match *self {
            Self::Homogeneous { .. } => (4, None),
            Self::BrickAndMortar {
                height, width, gap, ..
            } => {
                let (h, w, g) = (cells(height)?, cells(width)?, cells(gap)?);
                if g < 2 || (w + g) % 2 == 1 {
                    let why = "the mortar needs 2 cells or more, and brick and mortar together an even number";
                    return Err(MembraneError::Invalid(why));
                }
                (w + g, Some((h, w, g)))
            }
        };
        let size = [across + 1, along, 1];
        let grid = CuboidDecomposition::new(2, Point::default(), Length::new(1.0), size)?;
        let grid = grid.with_periodicity([false, true, false]);
        let solid = |r: [i32; 3]| {
            let Some((h, w, g)) = bricks else {
                return false;
            };
            // walls lie half a cell outside of the solid cells: h of these make a brick, g cells
            // of mortar a gap. The two outer gaps are half a cell more and less than g
            let Some(x) = (r[0] as usize).checked_sub(1) else {
                return false;
            };
            let (row, inside) = (x / (h + g), x % (h + g));
            let shift = if row % 2 == 1 { (w + g) / 2 } else { 0 };
            let y = (r[1] as usize + shift) % (w + g);
            inside >= g && y < w
        };
        let g = SuperGeometry::from_fn(grid, |r| match r[0] {
            0 => DONOR,
            x if x == across as i32 => RECEIVER,
            _ if solid(r) => BRICK,
            _ => MATERIAL,
        });
        // with a relaxation time of 1 every step forgets the last one, and a wall is exact
        let mut l =
            SuperLattice::<f64, D2Q5>::with_kernel(Box::new(Transport::Bgk), g.grid().into(), {
                Params::new(1.0)
            })?;
        l.order = Order::Deterministic;
        l.set_dynamics(|r| match g.get(r) {
            MATERIAL => Some(DynamicsId::BULK),
            BRICK => Some(DynamicsId::BOUNCE_BACK),
            _ => None,
        });
        for (material, value) in [(DONOR, 2.0), (RECEIVER, 1.0)] {
            set_fixed_value(&mut l, &g, material)?;
            l.define_density(|r| (g.get(r) == material).then_some(value));
        }
        l.define_populations(|_| first_order_all::<f64, D2Q5>(1.0, &[0.0; 3]));
        l.initialize();

        // between the last two columns; the amount that crosses in one step, over the length
        let crossing = |l: &SuperLattice<f64, D2Q5>| {
            let c = |x: usize, y: usize| l.rho_u([x as i32, y as i32, 0]).0;
            let row = |y| c(across - 1, y) - c(across, y);
            (0..along).map(row).sum::<f64>() / along as f64 / 6.0
        };
        let (mut released, mut old) = (0.0, crossing(&l));
        let chunk = ((across * across) as u64 / 2).max(100);
        let limit = 4000 * chunk;
        let (mut last, mut flux) = (f64::INFINITY, 0.0);
        while l.steps() < limit {
            for _ in 0..chunk {
                l.step();
                flux = crossing(&l);
                released += 0.5 * (old + flux);
                old = flux;
            }
            let lag = l.steps() as f64 - released / flux;
            if (lag - last).abs() < 1e-7 * lag {
                // one cell and one step in SI units: D dt = dx² / 6
                let dt = dx.si() * dx.si() / (6.0 * diffusivity.si());
                return Ok(Permeation {
                    permeability: Velocity::new(flux * dx.si() / dt),
                    lag: Time::new(lag * dt),
                });
            }
            last = lag;
        }
        Err(MembraneError::NotSteady(limit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UM: f64 = 1e-6;
    fn um(v: f64) -> Length {
        Length::new(v * UM)
    }

    /// B5: the lag time is L²/(6 D), with an error of second order.
    #[test]
    fn a_homogeneous_membrane_has_the_exact_lag() {
        let d = Viscosity::new(3e-13);
        let thickness = um(16.0);
        let exact = Membrane::homogeneous(thickness, d);
        let error = |cells: f64| {
            let got = Membrane::Homogeneous { thickness }.permeate(d, thickness * (1.0 / cells));
            let got = got.unwrap();
            assert!((got.permeability / exact.permeability - 1.0).abs() < 1e-6);
            (got.lag / exact.lag - 1.0).abs()
        };
        let (coarse, fine) = (error(16.0), error(32.0));
        println!("lag time: relative error {coarse:.3e} and {fine:.3e}");
        assert!(fine < 0.01 && fine < 0.3 * coarse);
    }

    /// Bricks lengthen the way: less flux than their share of the area explains, and more
    /// delay. Wider bricks are the better barrier.
    #[test]
    fn bricks_are_a_barrier() {
        let d = Viscosity::new(1e-13);
        let wall = |width: f64| Membrane::BrickAndMortar {
            rows: 3,
            height: um(1.0),
            width: um(width),
            gap: um(0.5),
        };
        let run = |width, dx| wall(width).permeate(d, um(dx)).unwrap();
        let (narrow, wide) = (run(1.5, 0.125), run(3.5, 0.125));
        let plain = Membrane::homogeneous(wall(1.5).thickness(), d);
        assert!((wall(1.5).thickness() / um(5.0) - 1.0).abs() < 1e-12);
        println!("{plain:?}\n{narrow:?}\n{wide:?}");
        // three layers with a quarter of the area open, between full ones: an upper bound
        let bound = 1.0 / (2.0 / 5.0 + 3.0 / 5.0 * 4.0);
        let share = narrow.permeability / plain.permeability;
        assert!(share < bound && share > 0.3 * bound, "{share} {bound}");
        assert!(wide.permeability < narrow.permeability * 0.6);
        assert!(narrow.lag > plain.lag && wide.lag > narrow.lag);
        let fine = run(1.5, 0.0625).permeability;
        let off = narrow.permeability / fine - 1.0;
        println!("half the cell size changes the flux by {off:.3}");
        assert!(off.abs() < 0.03, "{off}");
    }

    #[test]
    fn mistakes_are_named() {
        let d = Viscosity::new(1e-13);
        let m = Membrane::Homogeneous {
            thickness: um(10.0),
        };
        assert!(m.permeate(d, um(3.0)).is_err());
        assert!(m.permeate(d, um(5.0)).is_err());
        assert!(m.permeate(Viscosity::new(0.0), um(1.0)).is_err());
        assert!(m.permeate(d, um(f64::NAN)).is_err());
    }
}
