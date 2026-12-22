// SPDX-License-Identifier: GPL-3.0-or-later
// Unit conversion ported from OpenLB:
//   Copyright (C) 2017-2018 Max Gaedtke, Albert Mink
//! Physical quantities as types, and the conversion to lattice units.
//!
//! A physical value is always a [`Quantity`]; a plain `f64` is a lattice value.
//! Adding a length to a time does not compile:
//!
//! ```compile_fail
//! use olb_core::units::{Length, Time};
//! let _ = Length::new(1.0) + Time::new(1.0);
//! ```
//!
//! Neither does passing a velocity where a viscosity is expected:
//!
//! ```compile_fail
//! use olb_core::units::{Velocity, Viscosity};
//! let _: Viscosity = Velocity::new(1.0);
//! ```

use crate::Rational;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// SI quantity with dimension `kg^M · m^L · s^T`.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Quantity<const M: i8, const L: i8, const T: i8>(f64);

/// Metres.
pub type Length = Quantity<0, 1, 0>;
/// Seconds.
pub type Time = Quantity<0, 0, 1>;
/// Metres per second.
pub type Velocity = Quantity<0, 1, -1>;
/// Kinematic viscosity, square metres per second.
pub type Viscosity = Quantity<0, 2, -1>;
/// Kilograms.
pub type Mass = Quantity<1, 0, 0>;
/// Kilograms per cubic metre.
pub type Density = Quantity<1, -3, 0>;
/// Pascal.
pub type Pressure = Quantity<1, -1, -2>;
/// Newton.
pub type Force = Quantity<1, 1, -2>;
/// Metres per second squared: force per unit mass.
pub type Acceleration = Quantity<0, 1, -2>;

impl<const M: i8, const L: i8, const T: i8> Quantity<M, L, T> {
    /// Tag a value given in SI units.
    pub const fn new(si: f64) -> Self {
        Self(si)
    }
    /// The value in SI units.
    pub const fn si(self) -> f64 {
        self.0
    }
}
impl<const M: i8, const L: i8, const T: i8> Add for Quantity<M, L, T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0)
    }
}
impl<const M: i8, const L: i8, const T: i8> Sub for Quantity<M, L, T> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0)
    }
}
impl<const M: i8, const L: i8, const T: i8> Neg for Quantity<M, L, T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
impl<const M: i8, const L: i8, const T: i8> Mul<f64> for Quantity<M, L, T> {
    type Output = Self;
    fn mul(self, k: f64) -> Self {
        Self(self.0 * k)
    }
}
/// The ratio of two like quantities is a number.
impl<const M: i8, const L: i8, const T: i8> Div for Quantity<M, L, T> {
    type Output = f64;
    fn div(self, o: Self) -> f64 {
        self.0 / o.0
    }
}

macro_rules! product {
    ($($a:ident * $b:ident = $c:ident;)*) => {$(
        impl Mul<$b> for $a {
            type Output = $c;
            fn mul(self, o: $b) -> $c { Quantity(self.0 * o.0) }
        }
        impl Div<$b> for $c {
            type Output = $a;
            fn div(self, o: $b) -> $a { Quantity(self.0 / o.0) }
        }
    )*};
}
product! {
    Velocity * Time = Length;
    Velocity * Length = Viscosity;
    Mass * Acceleration = Force;
    Acceleration * Time = Velocity;
}

/// Why a set of parameters does not define a simulation.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum UnitError {
    /// A parameter that must be positive and finite is not.
    #[error("{name} must be positive and finite, got {value}")]
    NotPositive {
        /// Parameter name.
        name: &'static str,
        /// Offending value in SI units.
        value: f64,
    },
    /// The relaxation time is at or below the stability limit.
    #[error("lattice relaxation time must be greater than 0.5, got {0}")]
    RelaxationTime(f64),
}

/// Conversion between physical and lattice units.
///
/// Formulas and evaluation order follow OpenLB.
/// Upstream: src/core/unitConverter.h @ 11b5b76e
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitConverter {
    dx: Length,
    dt: Time,
    char_length: Length,
    char_velocity: Velocity,
    viscosity: Viscosity,
    density: Density,
    char_pressure: Pressure,
    inv_cs2: f64,
}

fn positive(name: &'static str, value: f64) -> Result<(), UnitError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(UnitError::NotPositive { name, value })
    }
}

/// `1/cs²` with OpenLB's rounding: denominator over numerator.
fn inverse(cs2: Rational) -> f64 {
    cs2.den() as f64 / cs2.num() as f64
}

impl UnitConverter {
    /// From cell size and time step.
    pub fn new(
        cs2: Rational,
        dx: Length,
        dt: Time,
        char_length: Length,
        char_velocity: Velocity,
        viscosity: Viscosity,
        density: Density,
    ) -> Result<Self, UnitError> {
        positive("cell size", dx.si())?;
        positive("time step", dt.si())?;
        positive("characteristic length", char_length.si())?;
        positive("characteristic velocity", char_velocity.si())?;
        positive("viscosity", viscosity.si())?;
        positive("density", density.si())?;
        let c = Self {
            dx,
            dt,
            char_length,
            char_velocity,
            viscosity,
            density,
            char_pressure: Pressure::new(0.0),
            inv_cs2: inverse(cs2),
        };
        // NaN must fail as well
        if c.relaxation_time() > 0.5 {
            Ok(c)
        } else {
            Err(UnitError::RelaxationTime(c.relaxation_time()))
        }
    }

    /// Diffusive scaling: `resolution` cells per characteristic length at fixed `tau`.
    pub fn from_resolution_and_relaxation_time(
        cs2: Rational,
        resolution: usize,
        tau: f64,
        char_length: Length,
        char_velocity: Velocity,
        viscosity: Viscosity,
        density: Density,
    ) -> Result<Self, UnitError> {
        positive("resolution", resolution as f64)?;
        if tau.is_nan() || tau <= 0.5 {
            return Err(UnitError::RelaxationTime(tau));
        }
        let dx = char_length.si() / resolution as f64;
        let dt = (tau - 0.5) / inverse(cs2) * (dx * dx) / viscosity.si();
        Self::new(
            cs2,
            Length::new(dx),
            Time::new(dt),
            char_length,
            char_velocity,
            viscosity,
            density,
        )
    }

    /// Acoustic scaling: `resolution` cells per characteristic length at fixed lattice velocity.
    pub fn from_resolution_and_lattice_velocity(
        cs2: Rational,
        resolution: usize,
        lattice_velocity: f64,
        char_length: Length,
        char_velocity: Velocity,
        viscosity: Viscosity,
        density: Density,
    ) -> Result<Self, UnitError> {
        positive("resolution", resolution as f64)?;
        positive("lattice velocity", lattice_velocity)?;
        let dx = char_length.si() / resolution as f64;
        let dt = lattice_velocity / char_velocity.si() * char_length.si() / resolution as f64;
        Self::new(
            cs2,
            Length::new(dx),
            Time::new(dt),
            char_length,
            char_velocity,
            viscosity,
            density,
        )
    }

    /// Cell size.
    pub fn dx(&self) -> Length {
        self.dx
    }
    /// Time step.
    pub fn dt(&self) -> Time {
        self.dt
    }
    /// Characteristic length.
    pub fn char_length(&self) -> Length {
        self.char_length
    }
    /// Characteristic velocity.
    pub fn char_velocity(&self) -> Velocity {
        self.char_velocity
    }
    /// Kinematic viscosity.
    pub fn viscosity(&self) -> Viscosity {
        self.viscosity
    }
    /// Reference density.
    pub fn density(&self) -> Density {
        self.density
    }
    /// Cells per characteristic length.
    pub fn resolution(&self) -> usize {
        (self.char_length.si() / self.dx.si() + 0.5) as usize
    }
    /// Physical velocity of one cell per step.
    pub fn conversion_velocity(&self) -> Velocity {
        Velocity::new(self.dx.si() / self.dt.si())
    }
    /// Physical mass of one lattice mass unit.
    pub fn conversion_mass(&self) -> Mass {
        let dx = self.dx.si();
        Mass::new(self.density.si() * (dx * dx * dx))
    }
    /// Physical viscosity of one lattice unit.
    pub fn conversion_viscosity(&self) -> Viscosity {
        Viscosity::new(self.dx.si() * self.dx.si() / self.dt.si())
    }
    /// Physical force of one lattice unit.
    pub fn conversion_force(&self) -> Force {
        let dt = self.dt.si();
        Force::new(self.conversion_mass().si() * self.dx.si() / (dt * dt))
    }
    /// Physical pressure of one lattice unit.
    pub fn conversion_pressure(&self) -> Pressure {
        let dx = self.dx.si();
        Pressure::new(self.conversion_force().si() / (dx * dx))
    }
    /// Lattice relaxation time.
    pub fn relaxation_time(&self) -> f64 {
        self.viscosity.si() / self.conversion_viscosity().si() * self.inv_cs2 + 0.5
    }
    /// Lattice relaxation frequency.
    pub fn omega(&self) -> f64 {
        1.0 / self.relaxation_time()
    }
    /// Characteristic velocity in lattice units.
    pub fn char_lattice_velocity(&self) -> f64 {
        self.char_velocity.si() / self.conversion_velocity().si()
    }
    /// Mach number of the characteristic velocity.
    pub fn mach(&self) -> f64 {
        self.char_lattice_velocity() * self.inv_cs2.sqrt()
    }
    /// Reynolds number.
    pub fn reynolds(&self) -> f64 {
        self.char_velocity.si() * self.char_length.si() / self.viscosity.si()
    }
    /// Velocity in lattice units, scaled as `momenta::setVelocity` does.
    pub fn lattice_velocity(&self, u: Velocity) -> f64 {
        1.0 / self.conversion_velocity().si() * u.si()
    }
    /// Velocity in physical units.
    pub fn phys_velocity(&self, u: f64) -> Velocity {
        Velocity::new(self.conversion_velocity().si() * u)
    }
    /// Force per unit mass in lattice units.
    pub fn lattice_acceleration(&self, a: Acceleration) -> f64 {
        a.si() / self.conversion_force().si() * self.conversion_mass().si()
    }
    /// Nearest number of steps for a physical time.
    pub fn lattice_time(&self, t: Time) -> usize {
        (t.si() / self.dt.si() + 0.5) as usize
    }
    /// Physical time of a step count.
    pub fn phys_time(&self, steps: usize) -> Time {
        Time::new(self.dt.si() * steps as f64)
    }
    /// Lattice density for a physical gauge pressure.
    pub fn density_from_pressure(&self, p: Pressure) -> f64 {
        (p.si() - self.char_pressure.si()) / self.conversion_pressure().si() * self.inv_cs2 + 1.0
    }
    /// Physical gauge pressure for a lattice density.
    pub fn pressure_from_density(&self, rho: f64) -> Pressure {
        Pressure::new(
            self.conversion_pressure().si() * ((rho - 1.0) / self.inv_cs2)
                + self.char_pressure.si(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CS2: Rational = Rational::new(1, 3);

    fn make(tau: f64, nu: f64) -> Result<UnitConverter, UnitError> {
        UnitConverter::from_resolution_and_relaxation_time(
            CS2,
            50,
            tau,
            Length::new(1.0),
            Velocity::new(1.0),
            Viscosity::new(nu),
            Density::new(1.0),
        )
    }

    #[test]
    fn rejects_unstable_and_nonsense_parameters() {
        assert_eq!(make(0.5, 0.1), Err(UnitError::RelaxationTime(0.5)));
        assert!(make(f64::NAN, 0.1).is_err());
        assert!(make(0.8, 0.0).is_err());
        assert!(make(0.8, f64::INFINITY).is_err());
    }

    #[test]
    fn dimensionless_groups_survive_the_conversion() {
        let c = make(0.8, 0.1).unwrap();
        let re =
            c.char_lattice_velocity() * c.resolution() as f64 / ((c.relaxation_time() - 0.5) / 3.0);
        assert!((re - c.reynolds()).abs() < 1e-9);
        let p = Pressure::new(0.37);
        assert!(
            (c.pressure_from_density(c.density_from_pressure(p)) - p)
                .si()
                .abs()
                < 1e-12
        );
        assert_eq!(c.lattice_time(c.phys_time(1234)), 1234);
    }

    #[test]
    fn dimensional_products_have_the_right_type() {
        let l: Length = Velocity::new(2.0) * Time::new(3.0);
        let nu: Viscosity = Velocity::new(2.0) * l;
        assert_eq!((nu / l).si(), 2.0);
    }
}
