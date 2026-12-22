// SPDX-License-Identifier: GPL-3.0-or-later
//! Generalised Newtonian collisions replay OpenLB. T1 for Casson, whose square roots IEEE 754
//! defines. The other models use `pow`, whose last bit belongs to the mathematics library:
//! T1 on the system that recorded the data, else T1' (2e-13 relative).
use olb_cell::{LocalCell, Params};
use olb_descriptor::*;
use olb_dynamics::{Rheology, Viscosity};
use olb_testkit::{Golden, assert_bits};

type Build = fn([f64; 5]) -> Viscosity<f64>;
const BOUNDS: [f64; 2] = [0.4, 1.95];
const FREE: [f64; 2] = [0.0, 2.0];
/// Name, bitwise on every system, bounds of the frequency, constructor.
const MODELS: [(&str, bool, [f64; 2], Build); 4] = [
    ("carreau_yasuda", false, FREE, |p| {
        Viscosity::CarreauYasuda {
            nu_zero: p[0],
            nu_inf: p[1],
            lambda: p[2],
            n: p[3],
            a: p[4],
        }
    }),
    ("casson", true, FREE, |p| Viscosity::Casson {
        k_zero: p[0],
        k_one: p[1],
    }),
    ("power_law", false, BOUNDS, |p| Viscosity::PowerLaw {
        m: p[0],
        n: p[1],
    }),
    ("herschel_bulkley", false, BOUNDS, |p| {
        Viscosity::HerschelBulkley {
            m: p[0],
            n: p[1],
            yield_stress: p[2],
            shear_rate_min: p[3],
        }
    }),
];

fn replay<D: NavierStokes>() {
    for (name, exact, bounds, build) in MODELS {
        for forced in [false, true] {
            let prefix = if forced { "forced_" } else { "" };
            let g = Golden::load(&format!("rheology/{}/{prefix}{name}", D::NAME));
            let (inputs, outputs, stats) = (g.all("in"), g.all("out"), g.all("stat"));
            let mut n = 0;
            for (((s, i), o), st) in g.all("sample").zip(inputs).zip(outputs).zip(stats) {
                let v = i.reals();
                let mut cell = LocalCell::<f64, D>::new(D::pops(|k| v[k]));
                cell.force = [s.real(1), s.real(2), s.real(3)];
                let mut omega = s.real(0);
                let viscosity = build(std::array::from_fn(|k| s.real(4 + k)));
                let model = Rheology {
                    viscosity,
                    omega: bounds,
                };
                // the shared frequency must not matter
                let stat = model.collide::<D, _>(&mut cell, &mut omega, forced, &Params::new(1.0));
                let mut got = cell.pops.as_ref().to_vec();
                got.extend([stat.rho, stat.u_sqr, omega]);
                let want = [o.reals(), st.reals()].concat();
                let what = format!("{} {prefix}{name} sample {n}", D::NAME);
                if exact || cfg!(target_os = "macos") {
                    assert_bits(&what, &got, &want);
                } else {
                    for (a, b) in got.iter().zip(&want) {
                        assert!(
                            (a - b).abs() <= 2e-13 * b.abs().max(1e-3),
                            "{what}: {a} {b}"
                        );
                    }
                }
                n += 1;
            }
            assert_eq!(n, 24);
        }
    }
}

#[test]
fn d2q9() {
    replay::<D2Q9>();
}
#[test]
fn d3q19() {
    replay::<D3Q19>();
}
#[test]
fn d3q27() {
    replay::<D3Q27>();
}

/// Limits that hold for the formulas themselves.
#[test]
fn viscosity_has_the_right_limits() {
    let c = Viscosity::CarreauYasuda {
        nu_zero: 0.2,
        nu_inf: 0.01,
        lambda: 50.0,
        n: 0.3,
        a: 2.0,
    };
    assert!((c.at(0.0) - 0.2f64).abs() < 1e-15);
    assert!((c.at(1e12) - 0.01f64).abs() < 1e-6);
    let newton = Viscosity::PowerLaw { m: 0.1, n: 1.0 };
    assert_eq!(newton.at(1e-3), 0.1f64);
    let omega = |omega| {
        Rheology {
            viscosity: newton,
            omega,
        }
        .omega_at(1.0, 3.0)
    };
    assert_eq!(omega([1.3, 2.0]), 1.3);
    assert_eq!(omega([0.0, 0.9]), 0.9);
    assert!((omega([0.0, 2.0]) - 1.0 / 0.8f64).abs() < 1e-15);
    // stress grows with the shear rate and starts at the yield stress
    let casson = Viscosity::Casson {
        k_zero: 0.1f64,
        k_one: 0.3,
    };
    let stress = |g: f64| casson.at(g) * g;
    assert!((stress(1e-12) - 0.01).abs() < 1e-6 && stress(1.0) > stress(0.5));
}
