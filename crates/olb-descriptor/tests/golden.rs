// SPDX-License-Identifier: GPL-3.0-or-later
//! T0: the tables equal the ones OpenLB compiles.
use olb_descriptor::*;
use olb_testkit::Golden;

fn check<D: Descriptor>() {
    let g = Golden::load(&format!("descriptor/{}", D::NAME));
    assert_eq!(g.one("dq").ints(), [D::D as i64, D::Q as i64]);
    assert_eq!(g.one("invcs2").real(0), D::inv_cs2::<f64>());
    assert_eq!(g.all("pop").count(), D::Q);
    for (i, l) in g.all("pop").enumerate() {
        for d in 0..3 {
            assert_eq!(
                l.int(1 + d),
                i64::from(D::C[i][d]),
                "{} c[{i}][{d}]",
                D::NAME
            );
        }
        assert_eq!(l.int(4), i64::from(D::OPPOSITE[i]));
        assert_eq!(l.bits(5), D::t::<f64>(i).to_bits());
    }
}

#[test]
fn tables_match_the_oracle() {
    check::<D2Q5>();
    check::<D2Q9>();
    check::<D3Q7>();
    check::<D3Q13>();
    check::<D3Q15>();
    check::<D3Q19>();
    check::<D3Q27>();
}
