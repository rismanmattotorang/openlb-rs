// SPDX-License-Identifier: GPL-3.0-or-later
//! Parameter sets for whole blood at 37 °C, with their sources. They describe an average;
//! the values of a patient depend above all on the haematocrit.

use olb_case::Rheology;
use olb_core::units::Density;

/// Density of whole blood.
pub const DENSITY: Density = Density::new(1060.0);

/// Carreau model after Y. I. Cho and K. R. Kensey, Biorheology 28 (1991), 241-262.
pub const CARREAU: Rheology = Rheology::CarreauYasuda {
    viscosity_rest: 0.056,
    viscosity_infinite: 0.00345,
    time: 3.313,
    exponent: 0.3568,
    transition: 2.0,
};

/// Casson model with the yield stress of about 0.05 dyn/cm² that E. W. Merrill, Physiol.
/// Rev. 49 (1969), 863-888, reports for a haematocrit of 40 %, and a viscosity at high shear
/// rates of 3.5 mPa s.
pub const CASSON: Rheology = Rheology::Casson {
    yield_stress: 0.005,
    viscosity: 0.0035,
};
