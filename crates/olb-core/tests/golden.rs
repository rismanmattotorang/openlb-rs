// SPDX-License-Identifier: GPL-3.0-or-later
//! The unit converter equals OpenLB's. Everything that enters the solver is bitwise.
use olb_core::units::*;
use olb_core::{Rational, UnitConverter};
use olb_testkit::{Golden, Line};

const CS2: Rational = Rational::new(1, 3);

fn cases() -> Vec<UnitConverter> {
    let (l, v, n, r) = (Length::new, Velocity::new, Viscosity::new, Density::new);
    vec![
        UnitConverter::from_resolution_and_relaxation_time(
            CS2,
            50,
            0.8,
            l(1.),
            v(1.),
            n(0.1),
            r(1.),
        )
        .unwrap(),
        UnitConverter::from_resolution_and_lattice_velocity(
            CS2,
            128,
            0.1,
            l(1.),
            v(1.),
            n(0.001),
            r(1.),
        )
        .unwrap(),
        UnitConverter::from_resolution_and_lattice_velocity(
            CS2,
            37,
            0.03,
            l(0.013),
            v(1.7),
            n(1.5e-5),
            r(1.2),
        )
        .unwrap(),
        UnitConverter::new(
            CS2,
            l(0.02),
            Time::new(0.0008),
            l(1.),
            v(1.),
            n(0.05),
            r(998.2),
        )
        .unwrap(),
    ]
}

#[test]
fn conversion_factors() {
    let g = Golden::load("core/unitconverter");
    let blocks: Vec<&[Line]> = g.lines.split(|l| l.key == "converter").skip(1).collect();
    assert_eq!(blocks.len(), 4);
    for (block, c) in blocks.into_iter().zip(cases()) {
        let get = |k: &str| block.iter().find(|l| l.key == k).unwrap();
        assert_eq!(get("resolution").int(0), c.resolution() as i64);
        assert_eq!(
            get("lattice_time_2_5").int(0),
            c.lattice_time(Time::new(2.5)) as i64
        );
        for (k, v) in [
            ("dx", c.dx().si()),
            ("dt", c.dt().si()),
            ("tau", c.relaxation_time()),
            ("omega", c.omega()),
            ("u_lattice", c.char_lattice_velocity()),
            ("c_velocity", c.conversion_velocity().si()),
            ("c_density", c.density().si()),
            ("c_viscosity", c.conversion_viscosity().si()),
        ] {
            assert_eq!(
                get(k).bits(0),
                v.to_bits(),
                "{k}: {} != {v}",
                get(k).real(0)
            );
        }
        // OpenLB evaluates dx³ with the platform's pow(); allow its last digits to differ
        for (k, v) in [
            ("c_mass", c.conversion_mass().si()),
            ("c_force", c.conversion_force().si()),
            ("c_pressure", c.conversion_pressure().si()),
            (
                "rho_from_pressure_0_37",
                c.density_from_pressure(Pressure::new(0.37)),
            ),
            ("pressure_from_rho_1_01", c.pressure_from_density(1.01).si()),
        ] {
            let w = get(k).real(0);
            assert!(
                (w - v).abs() <= 8.0 * f64::EPSILON * w.abs(),
                "{k}: {w} != {v}"
            );
        }
    }
}
