// SPDX-License-Identifier: GPL-3.0-or-later
//! Compile-time table checks. They mirror P1 and P2 of `proofs/verify_propositions.py`.

use olb_core::Rational;

const fn power(base: i128, exp: u32) -> i128 {
    let mut r = 1;
    let mut k = 0;
    while k < exp {
        r *= base;
        k += 1;
    }
    r
}

/// `(n-1)!!` for even `n`, 0 for odd `n`: the moment of a unit Gaussian.
const fn gaussian(n: u32) -> i128 {
    if n % 2 == 1 {
        return 0;
    }
    let mut r = 1;
    let mut k = 1;
    while k < n {
        r *= k as i128;
        k += 2;
    }
    r
}

/// Discrete moment `Σ w c_x^a c_y^b c_z^g`.
const fn moment(c: &[[i8; 3]], w: &[(i64, i64)], e: [u32; 3]) -> Rational {
    let mut sum = Rational::new(0, 1);
    let mut i = 0;
    while i < c.len() {
        let p = power(c[i][0] as i128, e[0])
            * power(c[i][1] as i128, e[1])
            * power(c[i][2] as i128, e[2]);
        sum = sum.plus(Rational::new(w[i].0 as i128 * p, w[i].1 as i128));
        i += 1;
    }
    sum
}

/// Do all moments up to `order` equal those of a Maxwellian with variance `cs2`?
pub const fn isotropic(
    d: usize,
    c: &[[i8; 3]],
    w: &[(i64, i64)],
    cs2: Rational,
    order: u32,
) -> bool {
    let mut a = 0;
    while a <= order {
        let mut b = 0;
        while a + b <= order {
            let mut g = 0;
            while a + b + g <= order && (d == 3 || g == 0) {
                let n = a + b + g;
                let k = gaussian(a) * gaussian(b) * gaussian(g);
                let expect = Rational::new(k * power(cs2.num(), n / 2), power(cs2.den(), n / 2));
                if !moment(c, w, [a, b, g]).same(expect) {
                    return false;
                }
                g += 1;
            }
            b += 1;
        }
        a += 1;
    }
    true
}

pub const fn descriptor(
    d: usize,
    q: usize,
    c: &[[i8; 3]],
    w: &[(i64, i64)],
    opposite: &[u8],
    cs2: Rational,
    order: u32,
) {
    assert!(
        c.len() == q && w.len() == q && opposite.len() == q,
        "table length"
    );
    let mut i = 0;
    while i < q {
        let o = opposite[i] as usize;
        assert!(opposite[o] as usize == i, "opposite is not an involution");
        let mut k = 0;
        while k < 3 {
            assert!(c[o][k] == -c[i][k], "opposite velocity");
            assert!(k < d || c[i][k] == 0, "component beyond the dimension");
            k += 1;
        }
        assert!(
            w[o].0 == w[i].0 && w[o].1 == w[i].1,
            "weights must be symmetric"
        );
        // Bounce-back, TRT and RLB rely on this ordering
        assert!(
            i == 0 || i > q / 2 || o == i + q / 2,
            "opposite must be i + q/2"
        );
        i += 1;
    }
    assert!(
        isotropic(d, c, w, cs2, order),
        "moments differ from the Maxwellian"
    );
    assert!(
        !isotropic(d, c, w, cs2, order + 1),
        "isotropy order is understated"
    );
}
