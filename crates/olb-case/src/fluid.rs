// SPDX-License-Identifier: GPL-3.0-or-later
//! What the fluid is made of: its viscosity law and its temperature.

use crate::model::{Case, Face, Heat, Method, Rheology, Transport};
use crate::preflight::{FIRST_OPENING, FLUID, Setup, WALL};
use crate::{CaseError, invalid};
use olb_boundary::{set_fixed_value, set_outflow};
use olb_cell::Params;
use olb_core::units::Acceleration;
use olb_core::{Float, UnitConverter};
use olb_couplings::Boussinesq;
use olb_descriptor::{D2Q5, D2Q9, D3Q7, D3Q19, D3Q27, Descriptor};
use olb_dynamics::Viscosity;
use olb_dynamics::advection_diffusion::{self, first_order_all};
use olb_geometry::SuperGeometry;
use olb_lattice::{BulkKernels, DynamicsId, Order, SuperLattice, View};
use std::collections::HashMap;

/// A lattice for the flow and the one that carries its temperature.
pub(crate) trait Scheme<R: Float>: BulkKernels<R> {
    type Heat: Descriptor;
}
impl<R: Float> Scheme<R> for D2Q9
where
    D2Q9: BulkKernels<R>,
{
    type Heat = D2Q5;
}
impl<R: Float> Scheme<R> for D3Q19
where
    D3Q19: BulkKernels<R>,
{
    type Heat = D3Q7;
}
impl<R: Float> Scheme<R> for D3Q27
where
    D3Q27: BulkKernels<R>,
{
    type Heat = D3Q7;
}

/// Bounds of the relaxation frequency: relaxation times between 0.505 and 5. With 20 instead
/// of 5 the plug of a yield-stress fluid oscillates, and the profile is no better.
const OMEGA: [f64; 2] = [0.2, 1.98];

/// The relaxation times of these bounds.
fn tau_bounds() -> [f64; 2] {
    [1.0 / OMEGA[1], 1.0 / OMEGA[0]]
}

pub(crate) fn law<R: Float>(rheology: &Rheology, density: f64, dx: f64, dt: f64) -> Viscosity<R> {
    let real = R::from_f64;
    // a kinematic viscosity, a stress over a density, and a consistency in lattice units
    let nu = |eta: f64| eta / density * dt / (dx * dx);
    let stress = |tau: f64| tau / density * dt * dt / (dx * dx);
    let consistency = |k: f64, n: f64| k / density * dt.powf(2.0 - n) / (dx * dx);
    match *rheology {
        Rheology::CarreauYasuda {
            viscosity_rest,
            viscosity_infinite,
            time,
            exponent,
            transition,
        } => Viscosity::CarreauYasuda {
            nu_zero: real(nu(viscosity_rest)),
            nu_inf: real(nu(viscosity_infinite)),
            lambda: real(time / dt),
            n: real(exponent),
            a: real(transition),
        },
        Rheology::Casson {
            yield_stress,
            viscosity,
        } => Viscosity::Casson {
            k_zero: real(stress(yield_stress).sqrt()),
            k_one: real(nu(viscosity).sqrt()),
        },
        Rheology::PowerLaw {
            consistency: k,
            exponent: n,
        } => Viscosity::PowerLaw {
            m: real(consistency(k, n)),
            n: real(n),
        },
        Rheology::HerschelBulkley {
            consistency: k,
            exponent: n,
            yield_stress,
            min_shear_rate,
        } => Viscosity::HerschelBulkley {
            m: real(consistency(k, n)),
            n: real(n),
            yield_stress: real(stress(yield_stress)),
            shear_rate_min: real(min_shear_rate * dt),
        },
    }
}

/// Temperature in lattice units: 1 is the start, and all walls stay within half a unit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    pub zero: f64,
    pub unit: f64,
}

impl Scale {
    pub fn lattice(self, kelvin: f64) -> f64 {
        1.0 + (kelvin - self.zero) / self.unit
    }
    pub fn kelvin(self, lattice: f64) -> f64 {
        self.zero + (lattice - 1.0) * self.unit
    }
}

impl Heat {
    /// `inflow` holds the temperatures of what comes in through openings.
    pub fn scale(&self, inflow: impl Iterator<Item = f64>) -> Scale {
        let walls = self.wall.iter().map(|w| w.temperature);
        let far = walls.chain(inflow).map(|t| (t - self.initial).abs());
        let far = far.fold(0.0, f64::max);
        Scale {
            zero: self.initial,
            unit: if far > 0.0 { 2.0 * far } else { 1.0 },
        }
    }
    /// Relaxation time on a lattice with `1/cs² = inv_cs2`.
    pub fn relaxation_time(&self, c: &UnitConverter, inv_cs2: f64) -> f64 {
        let dx = c.dx().si();
        self.diffusivity * c.dt().si() / (dx * dx) * inv_cs2 + 0.5
    }
    fn temperature(&self, face: Face) -> Option<f64> {
        let wall = self.wall.iter().find(|w| w.face == face);
        wall.map(|w| w.temperature)
    }
    /// `β g ΔT L³ / (ν α)` between the hottest and the coldest wall, and `ν/α`.
    pub fn rayleigh_prandtl(&self, length: f64, nu: f64) -> (f64, f64) {
        let of = |f: fn(f64, f64) -> f64, start| {
            let walls = self.wall.iter().map(|w| w.temperature);
            walls.fold(start, f)
        };
        let difference = of(f64::max, f64::MIN) - of(f64::min, f64::MAX);
        let g = self.gravity.iter().map(|g| g * g).sum::<f64>().sqrt();
        let push = self.expansion * g * difference.max(0.0);
        (
            push * length.powi(3) / (nu * self.diffusivity),
            nu / self.diffusivity,
        )
    }
}

/// The temperature lattice and what connects it to the flow.
pub(crate) struct Thermal<R: Float, H: Descriptor> {
    pub lattice: SuperLattice<R, H>,
    pub coupling: Boussinesq<R>,
    pub scale: Scale,
    /// Cells through which heat leaves, with the fluid cell before each: such a cell holds no
    /// temperature of its own and shows that of the fluid.
    pub outlets: HashMap<[i32; 3], [i32; 3]>,
}

/// The temperature of the whole grid, where it is measured.
pub(crate) struct Warmth<'a, R: Float, H: Descriptor> {
    pub view: View<'a, R, H>,
    pub scale: Scale,
    outlets: &'a HashMap<[i32; 3], [i32; 3]>,
}

impl<R: Float, H: Descriptor> Warmth<'_, R, H> {
    /// Temperature of a cell in lattice units.
    pub fn at(&self, r: [i32; 3]) -> f64 {
        let r = self.outlets.get(&r).copied().unwrap_or(r);
        self.view.rho_u(r).0.to_f64()
    }
}

impl<R: Float, H: Descriptor> Thermal<R, H> {
    /// All processes must call it; only the first one gets the temperature.
    pub fn view(&self) -> Option<Warmth<'_, R, H>> {
        let (view, scale) = (self.lattice.view()?, self.scale);
        Some(Warmth {
            view,
            scale,
            outlets: &self.outlets,
        })
    }
}

impl Case {
    /// The viscosity law in lattice units.
    pub(crate) fn law<R: Float>(&self, c: &UnitConverter) -> Option<olb_dynamics::Rheology<R>> {
        let (rho, dx, dt) = (self.physics.density, c.dx().si(), c.dt().si());
        self.rheology.as_ref().map(|r| olb_dynamics::Rheology {
            viscosity: law(r, rho, dx, dt),
            omega: OMEGA.map(R::from_f64),
        })
    }

    /// Kinematic viscosity in m²/s at a shear rate in 1/s. The bounds that keep the
    /// computation stable do not apply.
    pub(crate) fn viscosity_at(&self, shear_rate: f64) -> f64 {
        match &self.rheology {
            Some(r) => law::<f64>(r, self.physics.density, 1.0, 1.0).at(shear_rate),
            None => self.physics.viscosity,
        }
    }

    /// Relaxation times of the fluid where it shears at the rate `velocity / length`, and at
    /// ten times that, as near a wall.
    fn typical_relaxation_times(&self, c: &UnitConverter) -> Option<[f64; 2]> {
        let law = self.law::<f64>(c)?;
        let rate = self.physics.velocity / self.physics.length * c.dt().si();
        Some([rate, 10.0 * rate].map(|g| 3.0 * law.viscosity.at(g) + 0.5))
    }

    /// Does the law leave the range in which the lattice can follow it?
    pub(crate) fn rheology_warning(&self, c: &UnitConverter) -> Option<String> {
        let [low, high] = tau_bounds();
        let out = |t: &f64| !(low..=high).contains(t);
        let t = self.typical_relaxation_times(c)?;
        t.iter().any(out).then(|| {
            format!(
                "rheology: the relaxation time is {:.3} at the shear rate velocity / length and {:.3} at ten times that; outside {low:.3} to {high:.1} the viscosity is held at the bound, so part of the flow may have another viscosity than asked for",
                t[0], t[1]
            )
        })
    }

    /// Share of the fluid cells with a relaxation frequency at one of the bounds.
    pub(crate) fn viscosity_at_bound<R: Float, D: Descriptor>(
        &self,
        s: &Setup,
        lattice: &View<R, D>,
    ) -> Option<f64> {
        self.rheology.as_ref()?;
        let bounds = OMEGA.map(R::from_f64);
        let g = &s.geometry;
        let fluid = g.grid().iter().filter(|&r| g.get(r) == FLUID);
        let (mut held, mut all) = (0usize, 0usize);
        for r in fluid {
            all += 1;
            held += usize::from(lattice.omega(r).is_some_and(|w| bounds.contains(&w)));
        }
        Some(held as f64 / all.max(1) as f64)
    }

    pub(crate) fn validate_fluid(&self, c: &UnitConverter) -> Result<(), CaseError> {
        let positive = |v: &[f64]| v.iter().all(|x| x.is_finite() && *x > 0.0);
        let not_negative = |v: f64| v.is_finite() && v >= 0.0;
        if let Some(r) = &self.rheology {
            let ok = match *r {
                Rheology::CarreauYasuda {
                    viscosity_rest,
                    viscosity_infinite,
                    time,
                    exponent,
                    transition,
                } => {
                    positive(&[viscosity_rest, viscosity_infinite, time, transition])
                        && exponent.is_finite()
                }
                Rheology::Casson {
                    yield_stress,
                    viscosity,
                } => positive(&[viscosity]) && not_negative(yield_stress),
                Rheology::PowerLaw {
                    consistency,
                    exponent,
                } => positive(&[consistency, exponent]),
                Rheology::HerschelBulkley {
                    consistency,
                    exponent,
                    yield_stress,
                    min_shear_rate,
                } => {
                    positive(&[consistency, exponent, min_shear_rate]) && not_negative(yield_stress)
                }
            };
            if !ok {
                return invalid("rheology: viscosities, times and exponents must be positive");
            }
            if self.numerics.collision != crate::model::Model::Bgk {
                return invalid("rheology: needs collision = \"bgk\"");
            }
            if self.domain.walls != Method::BounceBack {
                return invalid(
                    "rheology: needs walls = \"bounce_back\"; the other walls assume a constant viscosity",
                );
            }
            let [low, high] = tau_bounds();
            if let Some(t) = self.typical_relaxation_times(c)
                && (t.iter().all(|&t| t < low) || t.iter().all(|&t| t > high))
            {
                return invalid(format!(
                    "rheology: the relaxation time would be {:.3} at the shear rate velocity / length and {:.3} at ten times that, but the lattice can follow the fluid only between {low:.3} and {high:.1}; choose physics.viscosity near the viscosity in the flow, or another resolution or time step",
                    t[0], t[1]
                ));
            }
        }
        let Some(h) = &self.heat else {
            return Ok(());
        };
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if !(positive(&[h.diffusivity]) && finite(&[h.initial, h.expansion]) && finite(&h.gravity))
        {
            return invalid("heat: the diffusivity must be positive and all values finite");
        }
        if self.dim() == 2 && h.gravity[2] != 0.0 {
            return invalid("heat.gravity: not a vector of the domain");
        }
        if self.physics.acceleration != [0.0; 3] {
            return invalid("heat: cannot be combined with physics.acceleration");
        }
        let curved = self.obstacle.iter().any(|o| o.curved());
        if curved || self.vessel.is_some() {
            return invalid(
                "heat: curved obstacles and vessels are not supported yet; other obstacles are insulated",
            );
        }
        for (k, o) in self.opening.iter().enumerate() {
            match (o.velocity, o.temperature) {
                (Some(_), None) => {
                    return invalid(format!(
                        "opening {k}: with heat, an opening with a velocity needs a temperature"
                    ));
                }
                (_, Some(t)) if !t.is_finite() => {
                    return invalid(format!("opening {k}: its temperature is not a number"));
                }
                _ => {}
            }
            if h.wall.iter().any(|w| w.face == o.face) {
                return invalid(format!(
                    "opening {k}: its face has a wall temperature too; give the opening a temperature instead"
                ));
            }
        }
        if !h.wall.is_empty() && self.domain.walls == Method::BounceBack {
            return invalid(
                "heat: a wall with a fixed temperature lies on its cells; use walls = \"local\" or \"interpolated\", which lie there too",
            );
        }
        for (k, w) in h.wall.iter().enumerate() {
            let axis = w.face.axis();
            let periodic = self.domain.periodic.iter().any(|&a| a as usize == axis);
            if axis >= self.dim() || periodic || !w.temperature.is_finite() {
                return invalid(format!(
                    "heat.wall {k}: this face does not exist or is periodic"
                ));
            }
            if h.wall[..k].iter().any(|v| v.face == w.face) {
                return invalid(format!("heat.wall {k}: the face already has a temperature"));
            }
        }
        let tau = h.relaxation_time(c, D3Q7::inv_cs2::<f64>());
        if tau > 5.0 {
            return invalid(format!(
                "heat: the relaxation time {tau:.2} of the temperature is too large; raise the resolution or lower the time step"
            ));
        }
        Ok(())
    }

    /// The temperature lattice at the start.
    pub(crate) fn thermal<R: Float, H: Descriptor>(
        &self,
        s: &Setup,
    ) -> Result<Option<Thermal<R, H>>, CaseError> {
        let Some(h) = &self.heat else {
            return Ok(None);
        };
        let inflow = self.opening.iter().filter_map(|o| o.temperature);
        let (c, scale) = (&s.converter, h.scale(inflow));
        let real = R::from_f64;
        let tau = h.relaxation_time(c, H::inv_cs2::<f64>());
        let mut params = Params::new(real(1.0 / tau));
        params.magic = real(0.25);
        let model = match h.collision {
            Transport::Bgk => advection_diffusion::Transport::Bgk,
            Transport::Trt => advection_diffusion::Transport::Trt,
            Transport::Rlb => advection_diffusion::Transport::Rlb,
        };
        let mut lattice = s.spread(Box::new(model), params)?;
        lattice.order = Order::Deterministic;
        // the first wall in the list owns the corners that it shares with others
        let grid = s.geometry.grid();
        let size = grid.size();
        // beyond the materials of openings and obstacles
        const FIRST: u16 = 60_000;
        let on = |r: [i32; 3]| {
            h.wall.iter().position(|w| {
                let a = w.face.axis();
                let last = size[a] as i32 - 1;
                r[a] == if w.face.upper() { last } else { 0 }
            })
        };
        let g = SuperGeometry::from_fn(grid.clone(), |r| match (s.geometry.get(r), on(r)) {
            (WALL, Some(k)) => FIRST + k as u16,
            (m, _) => m,
        });
        let obstacles: Vec<u16> = (0..self.obstacle.len())
            .map(|k| self.material_of(k))
            .collect();
        lattice.set_dynamics(|r| match g.get(r) {
            FLUID => Some(DynamicsId::BULK),
            WALL => Some(DynamicsId::BOUNCE_BACK),
            // an obstacle lets no heat through
            m if obstacles.contains(&m) => Some(DynamicsId::BOUNCE_BACK),
            _ => None,
        });
        for (k, w) in h.wall.iter().enumerate() {
            let material = FIRST + k as u16;
            set_fixed_value(&mut lattice, &g, material)?;
            let value = real(scale.lattice(w.temperature));
            lattice.define_density(|r| (g.get(r) == material).then_some(value));
        }
        let mut outlets = HashMap::new();
        for (k, o) in self.opening.iter().enumerate() {
            let material = FIRST_OPENING + k as u16;
            if let Some(t) = o.temperature {
                set_fixed_value(&mut lattice, &g, material)?;
                let value = real(scale.lattice(t));
                lattice.define_density(|r| (g.get(r) == material).then_some(value));
            } else {
                set_outflow(&mut lattice, &g, material)?;
                for r in grid.iter().filter(|&r| g.get(r) == material) {
                    let normal = g.normal(r).1;
                    if normal != [0; 3] {
                        outlets.insert(r, std::array::from_fn(|d| r[d] - i32::from(normal[d])));
                    }
                }
            }
        }
        lattice.define_velocity(|_| Some([R::zero(); 3]));
        lattice.define_populations(|_| first_order_all::<R, H>(R::one(), &[R::zero(); 3]));
        lattice.initialize();
        // hot fluid is lighter and moves against gravity
        let push = |g: f64| {
            let a = Acceleration::new(-g * h.expansion * scale.unit);
            real(c.lattice_acceleration(a))
        };
        Ok(Some(Thermal {
            lattice,
            coupling: Boussinesq {
                buoyancy: h.gravity.map(push),
                reference: R::one(),
            },
            scale,
            outlets,
        }))
    }

    /// Mean Nusselt number of a wall normal to x, from a one-sided difference of second
    /// order: heat flux over that of a fluid at rest between two walls `length` apart.
    pub(crate) fn nusselt<R: Float, H: Descriptor>(
        &self,
        s: &Setup,
        t: &Warmth<R, H>,
    ) -> Option<f64> {
        let h = self.heat.as_ref()?;
        let difference = h.temperature(Face::XMin)? - h.temperature(Face::XMax)?;
        // the insulated walls lie half a cell inside the first and the last row, and in 3-D
        // the same holds along z; a bounce-back cell itself has no temperature
        let [_, ny, nz] = s.geometry.grid().size().map(|n| n as i32);
        let rows = |n: i32| if n > 1 { 1..n - 1 } else { 0..1 };
        let at = |x: i32, y: i32, z: i32| t.scale.kelvin(t.at([x, y, z]));
        let (mut sum, mut weight) = (0.0, 0.0);
        for z in rows(nz) {
            for y in rows(ny) {
                let slope = (-3.0 * at(0, y, z) + 4.0 * at(1, y, z) - at(2, y, z)) / 2.0;
                sum -= slope;
                weight += 1.0;
            }
        }
        let cells = self.physics.length / s.converter.dx().si();
        Some(sum / weight * cells / difference)
    }
}
