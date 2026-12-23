// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2008 Orestis Malaspinas, Andrea Parmigiani, Jonas Latt
//   Copyright (C) 2018 Robin Trunk, Sam Avis
//   Copyright (C) 2023 Luiz Czelusniak, Shota Ito, Tim Bingert
//! Two phases: the pseudopotential model with one lattice, and the free-energy model with
//! two. Solid cells take part through values that the models give them, which is also how a
//! contact angle is set.

use olb_core::Float;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_lattice::{Around, LatticeError, ScalarField, Site, SuperLattice};

/// Pseudopotential of a fluid: an effective density that attracts itself.
///
/// Upstream: src/dynamics/interactionPotential.h @ 11b5b76e
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Potential {
    /// `4 exp(−200/ρ)`, of X. Shan and H. Chen, Phys. Rev. E 49 (1994), 2941.
    ShanChen94,
    /// The one that gives the equation of state of Carnahan and Starling, after P. Yuan and
    /// L. Schaefer, Phys. Fluids 18 (2006), 042101. The strength of the coupling has to be −1.
    CarnahanStarling {
        /// Attraction.
        a: f64,
        /// Size of the molecules.
        b: f64,
        /// Temperature over the critical one.
        temperature: f64,
    },
}

impl Potential {
    /// The effective density. Not a number where the equation of state has no answer.
    pub fn psi(self, rho: f64) -> f64 {
        match self {
            Self::ShanChen94 => 4.0 * (-200.0 / rho).exp(),
            Self::CarnahanStarling { a, b, temperature } => {
                let c = b * rho / 4.0;
                let p = rho
                    * (0.18727 / 0.4963 * a / b)
                    * temperature
                    * ((1.0 + c + c * c - c * c * c) / (1.0 - c) / (1.0 - c) / (1.0 - c))
                    - a * rho * rho;
                (6.0 * (p - rho / 3.0) / -1.0).sqrt()
            }
        }
    }
}

/// Parameters of the pseudopotential model, in lattice units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShanChenSettings {
    /// The effective density.
    pub potential: Potential,
    /// Strength; negative values attract.
    pub strength: f64,
    /// Density that solid cells seem to have. Between those of vapour and liquid it sets the
    /// contact angle: the closer to the liquid, the better it wets.
    pub wall: f64,
    /// Further acceleration, for example gravity.
    pub external: [f64; 3],
}

/// Phase separation of a single fluid: every cell is attracted by the cells around it. The
/// lattice has to collide with [`ShanChenBgk`](olb_lattice::ShanChenBgk).
///
/// Upstream: ShanChenForcedSingleComponentPostProcessor in
/// src/dynamics/shanChenForcedSingleComponentCoupling.h @ 11b5b76e
pub struct ShanChen<R> {
    settings: ShanChenSettings,
    psi: ScalarField<R>,
}

impl<R: Float> ShanChen<R> {
    /// For a lattice and all others with the same blocks.
    pub fn new<D: NavierStokes>(lattice: &SuperLattice<R, D>, settings: ShanChenSettings) -> Self {
        Self {
            settings,
            psi: lattice.scalar_field(),
        }
    }

    /// Update velocity and force. Call it before the first step and after every step.
    pub fn apply<D: NavierStokes>(
        &mut self,
        lattice: &mut SuperLattice<R, D>,
    ) -> Result<(), LatticeError> {
        let s = self.settings;
        lattice.measure(&mut self.psi, [], |cell, []| {
            let rho = if cell.is_fluid() {
                density(&cell.populations()).to_f64()
            } else {
                s.wall
            };
            R::from_f64(s.potential.psi(rho))
        })?;
        let omega = lattice.params.omega;
        let (strength, external) = (R::from_f64(s.strength), s.external.map(R::from_f64));
        lattice.update([&self.psi], |cell, [psi]| {
            let pops = cell.populations();
            let rho = density(&pops);
            let own = psi.own();
            let (mut u, mut force) = ([R::zero(); 3], external);
            let mut pull = [R::zero(); 3];
            for i in 0..D::Q {
                let both = own * psi.at(D::C[i]);
                for d in 0..D::D {
                    pull[d] = pull[d] + both * D::c::<R>(i, d) * D::t::<R>(i);
                }
            }
            for d in 0..D::D {
                let mut j = R::zero();
                for (i, &f) in pops.as_ref().iter().enumerate() {
                    j = j + f * D::c::<R>(i, d);
                }
                // the frequency cancels but for rounding; upstream keeps it for several fluids
                u[d] = j * omega / (rho * omega);
                force[d] = external[d] - strength * pull[d] / rho;
            }
            cell.set_velocity(u);
            cell.set_force(force);
        })
    }

    /// Pressure in lattice units of a fluid of uniform density.
    pub fn pressure(&self, rho: f64) -> f64 {
        let psi = self.settings.potential.psi(rho);
        rho / 3.0 + self.settings.strength * psi * psi / 6.0
    }
}

pub(crate) fn density<R: Float>(pops: &impl AsRef<[R]>) -> R {
    pops.as_ref().iter().fold(R::zero(), |s, &f| s + f) + R::one()
}

/// Parameters of the free-energy model for two fluids, in lattice units.
///
/// The density is close to one everywhere. The order parameter is 1 in the first fluid and −1
/// in the second one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeEnergySettings {
    /// Width of the interface, whose profile is `tanh(x / 2 alpha)`.
    pub alpha: f64,
    /// Energy of the first fluid.
    pub kappa1: f64,
    /// Energy of the second fluid.
    pub kappa2: f64,
    /// Contact angle on solid cells (those with bounce-back), measured in the first fluid, in radians.
    pub angle: f64,
    /// Further acceleration of the first and of the second fluid, for example gravity.
    pub external: [[f64; 3]; 2],
}

impl FreeEnergySettings {
    /// Surface tension.
    pub fn tension(&self) -> f64 {
        self.alpha * (self.kappa1 + self.kappa2) / 6.0
    }

    /// Pressure in lattice units away from interfaces.
    pub fn pressure(&self, rho: f64, phi: f64) -> f64 {
        let of = |kappa: f64, c: f64| kappa * c * c * (1.5 * c * c - 2.0 * c + 0.5);
        rho / 3.0 + of(self.kappa1, 0.5 * (rho + phi)) + of(self.kappa2, 0.5 * (rho - phi))
    }
}

/// Velocity sets for which upstream has difference formulas.
trait Stencil: NavierStokes {
    /// Is there one?
    const KNOWN: bool = Self::Q == 9 || Self::Q == 19;
    /// The populations of a central difference along each axis, in upstream's order, with the
    /// sign and whether the neighbour lies on the axis.
    const GRADIENT: [&'static [(usize, bool)]; 3] = if Self::Q == 9 {
        [
            &[
                (1, false),
                (2, false),
                (3, false),
                (7, true),
                (6, true),
                (5, true),
            ],
            &[
                (1, true),
                (8, true),
                (7, true),
                (3, false),
                (4, false),
                (5, false),
            ],
            &[],
        ]
    } else {
        [
            &[
                (6, false),
                (7, false),
                (4, false),
                (1, false),
                (5, false),
                (14, true),
                (10, true),
                (13, true),
                (16, true),
                (15, true),
            ],
            &[
                (4, false),
                (14, false),
                (8, false),
                (2, false),
                (9, false),
                (18, true),
                (11, true),
                (17, true),
                (5, true),
                (13, true),
            ],
            &[
                (8, false),
                (18, false),
                (6, false),
                (3, false),
                (16, false),
                (7, true),
                (12, true),
                (15, true),
                (9, true),
                (17, true),
            ],
        ]
    };
}
impl<D: NavierStokes> Stencil for D {}

/// Does a population move along an axis?
fn straight<D: Descriptor>(i: usize) -> bool {
    D::C[i].iter().map(|c| c.abs()).sum::<i8>() == 1
}

/// The second derivatives of a field, times the square of the cell size.
fn laplacian<R: Float, D: NavierStokes>(field: Around<'_, R>) -> R {
    // the weights sum up to zero
    let (centre, scale) = if D::D == 2 {
        (-12, (1, 4))
    } else {
        (-24, (1, 6))
    };
    let mut sum = R::int(centre) * field.own();
    for i in 1..D::Q {
        let v = field.at(D::C[i]);
        sum = sum + if straight::<D>(i) { R::int(2) * v } else { v };
    }
    sum * R::from_ratio(scale.0, scale.1)
}

fn gradient<R: Float, D: NavierStokes>(field: Around<'_, R>) -> [R; 3] {
    let near = R::int(if D::D == 2 { 4 } else { 2 });
    let mut out = [R::zero(); 3];
    for (out, terms) in out.iter_mut().zip(D::GRADIENT) {
        let mut sum = R::zero();
        for &(i, plus) in terms {
            let v = field.at(D::C[i]);
            let v = if straight::<D>(i) { near * v } else { v };
            sum = if plus { sum + v } else { sum - v };
        }
        *out = R::from_ratio(1, 12) * sum;
    }
    out
}

/// Two fluids of the same density that do not mix. The first lattice carries the flow of both
/// with a [`Model::Bgk`](olb_lattice::Model::Bgk) under a force, the second one the order
/// parameter with an [`OrderParameter`](olb_lattice::OrderParameter).
///
/// C. Semprebon, T. Krüger, H. Kusumaatmaja, Phys. Rev. E 93 (2016), 033305. The contact angle
/// follows from the slope of the order parameter at the wall, `cos θ (1 − φ²)/(2 α)`, which
/// is the slope of the undisturbed interface that meets the wall at that angle.
///
/// Upstream: ChemicalPotentialCoupling2D and ForceCoupling2D in
/// src/dynamics/freeEnergyCoupling2D.h, and the same for 3-D @ 11b5b76e. The walls are not
/// from there.
pub struct FreeEnergy<R> {
    settings: FreeEnergySettings,
    fluid: ScalarField<R>,
    raw: ScalarField<R>,
    rho: ScalarField<R>,
    phi: ScalarField<R>,
    mu_rho: ScalarField<R>,
    mu_phi: ScalarField<R>,
}

impl<R: Float> FreeEnergy<R> {
    /// For a lattice of the flow. All dynamics must have been set. Only D2Q9 and D3Q19 have
    /// the differences that the model needs.
    pub fn new<D: NavierStokes>(
        flow: &SuperLattice<R, D>,
        settings: FreeEnergySettings,
    ) -> Result<Self, LatticeError> {
        if !D::KNOWN {
            return Err(LatticeError::Unsupported("the free-energy model", D::NAME));
        }
        let mut fluid = flow.scalar_field();
        flow.measure(&mut fluid, [], |cell, []| {
            if cell.is_fluid() { R::one() } else { R::zero() }
        })?;
        let new = || flow.scalar_field();
        Ok(Self {
            settings,
            fluid,
            raw: new(),
            rho: new(),
            phi: new(),
            mu_rho: new(),
            mu_phi: new(),
        })
    }

    /// Update the force on the flow, and velocity and chemical potential of the order
    /// parameter. Call it before the first step and after every step of both lattices.
    pub fn apply<D: NavierStokes>(
        &mut self,
        flow: &mut SuperLattice<R, D>,
        order: &mut SuperLattice<R, D>,
    ) -> Result<(), LatticeError> {
        let s = self.settings;
        let fluid = &self.fluid;
        let read = |cell: &Site<'_, R, D>, []: [Around<'_, R>; 0]| density(&cell.populations());
        flow.measure(&mut self.raw, [], read)?;
        flow.measure(&mut self.rho, [&self.raw, fluid], |_, [v, f]| {
            beside::<R, D>(v, f, |v| v)
        })?;
        order.measure(&mut self.raw, [], read)?;
        let slope = R::from_f64(s.angle.cos() / (2.0 * s.alpha));
        order.measure(&mut self.phi, [&self.raw, fluid], |cell, [v, f]| {
            // only a wall is wetted; cells without dynamics continue the fluid beside them
            let wall = cell.dynamics().is_some();
            let slope = if wall { slope } else { R::zero() };
            beside::<R, D>(v, f, |v| v + slope * (R::one() - v * v))
        })?;

        let (k1, k2) = (R::from_f64(s.kappa1), R::from_f64(s.kappa2));
        let (alpha, one, two) = (R::from_f64(s.alpha), R::one(), R::int(2));
        // energy of the bulk, and of the gradients
        let bulk = |rho: R, phi: R| {
            let (sum, difference) = (rho + phi, rho - phi);
            let eighth = R::from_ratio(1, 8);
            (
                eighth * k1 * sum * (sum - one) * (sum - two),
                eighth * k2 * difference * (difference - one) * (difference - two),
            )
        };
        let width = R::from_ratio(1, 4) * alpha * alpha;
        flow.measure(
            &mut self.raw,
            [&self.rho, &self.phi, fluid],
            |_, [rho, phi, f]| {
                if f.own() == R::zero() {
                    return R::zero();
                }
                let (a, b) = bulk(rho.own(), phi.own());
                let (lr, lp) = (laplacian::<R, D>(rho), laplacian::<R, D>(phi));
                a + b + width * ((k2 - k1) * lp + (k2 + k1) * (R::zero() - lr))
            },
        )?;
        flow.measure(&mut self.mu_rho, [&self.raw, fluid], |_, [v, f]| {
            beside::<R, D>(v, f, |v| v)
        })?;
        flow.measure(
            &mut self.raw,
            [&self.rho, &self.phi, fluid],
            |_, [rho, phi, f]| {
                if f.own() == R::zero() {
                    return R::zero();
                }
                let (a, b) = bulk(rho.own(), phi.own());
                let (lr, lp) = (laplacian::<R, D>(rho), laplacian::<R, D>(phi));
                a - b + width * ((k2 - k1) * (lr - R::zero()) - (k2 + k1) * lp)
            },
        )?;
        flow.measure(&mut self.mu_phi, [&self.raw, fluid], |_, [v, f]| {
            beside::<R, D>(v, f, |v| v)
        })?;

        let half = R::from_ratio(1, 2);
        let external = s.external.map(|g| g.map(R::from_f64));
        let pushed = s.external != [[0.0; 3]; 2];
        let fields = [&self.rho, &self.phi, &self.mu_rho, &self.mu_phi];
        flow.update(fields, |cell, [rho, phi, mu_rho, mu_phi]| {
            let (rho, phi) = (rho.own(), phi.own());
            let (a, b) = (gradient::<R, D>(mu_rho), gradient::<R, D>(mu_phi));
            let mut force = [R::zero(); 3];
            for d in 0..D::D {
                force[d] = R::zero() - rho * a[d] - phi * b[d];
                if pushed {
                    let (c1, c2) = (half * (rho + phi), half * (rho - phi));
                    force[d] = force[d] + c1 * external[0][d] + c2 * external[1][d];
                }
            }
            cell.set_force(force);
        })?;
        olb_lattice::couple(flow, order, |flow, order| {
            order.set_velocity(flow.rho_u().1);
        })?;
        order.update([&self.mu_phi], |cell, [mu]| {
            cell.set_force([mu.own(), R::zero(), R::zero()]);
        })
    }
}

/// The value of a fluid cell, or for a solid one what `f` makes of the mean of the fluid cells
/// around it. Zero if there are none.
fn beside<R: Float, D: Descriptor>(
    value: Around<'_, R>,
    fluid: Around<'_, R>,
    f: impl Fn(R) -> R,
) -> R {
    if fluid.own() != R::zero() {
        return value.own();
    }
    let (mut sum, mut weight) = (R::zero(), R::zero());
    for i in 1..D::Q {
        let t = D::t::<R>(i) * fluid.at(D::C[i]);
        sum = sum + t * value.at(D::C[i]);
        weight = weight + t;
    }
    if weight == R::zero() {
        return R::zero();
    }
    f(sum / weight)
}
