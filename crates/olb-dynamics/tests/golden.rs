// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: every collision operator replays OpenLB bitwise.
use olb_cell::{LocalCell, Params};
use olb_descriptor::*;
use olb_dynamics::*;
use olb_testkit::{Golden, assert_bits};

/// Run `f` on every recorded sample and compare populations and statistic.
fn replay<D: Descriptor>(
    name: &str,
    f: impl Fn(&mut LocalCell<f64, D>, &mut Params<f64>) -> Option<(f64, f64)>,
) {
    let g = Golden::load(&format!("collide/{}/{name}", D::NAME));
    let (inputs, outputs, stats) = (g.all("in"), g.all("out"), g.all("stat"));
    let mut n = 0;
    for (((s, i), o), st) in g.all("sample").zip(inputs).zip(outputs).zip(stats) {
        let v = i.reals();
        let mut cell = LocalCell::<f64, D>::new(D::pops(|k| v[k]));
        cell.force = [s.real(4), s.real(5), s.real(6)];
        let mut p = Params {
            omega: s.real(0),
            smagorinsky: s.real(1),
            magic: s.real(2),
            average_rho: s.real(3),
        };
        let stat = f(&mut cell, &mut p);
        let what = format!("{}/{name} sample {n}", D::NAME);
        assert_bits(&what, cell.pops.as_ref(), &o.reals());
        if let Some((rho, u_sqr)) = stat {
            assert_bits(&format!("{what} statistic"), &[rho, u_sqr], &st.reals());
        }
        n += 1;
    }
    assert_eq!(n, 24);
}

fn model<K: Collision<f64>, D: NavierStokes>() {
    replay::<D>(K::NAME, |cell, p| {
        let s = K::collide::<D, _, _>(Bulk, cell, p);
        Some((s.rho, s.u_sqr))
    });
}

fn all<D: NavierStokes>() {
    replay::<D>("none", |_, _| None);
    replay::<D>("bounce_back", |cell, _| {
        bounce_back::<f64, D, _>(cell);
        None
    });
    model::<Bgk, D>();
    model::<ConstRhoBgk, D>();
    model::<Trt, D>();
    model::<Rlb, D>();
    model::<SmagorinskyBgk, D>();
    model::<Guo<Bgk>, D>();
    model::<Guo<SmagorinskyBgk>, D>();
    model::<Guo<Trt>, D>();
}

#[test]
fn d2q9() {
    all::<D2Q9>();
}
#[test]
fn d3q15() {
    all::<D3Q15>();
}
#[test]
fn d3q19() {
    all::<D3Q19>();
}
#[test]
fn d3q27() {
    all::<D3Q27>();
}
