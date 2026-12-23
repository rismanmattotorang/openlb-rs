// SPDX-License-Identifier: GPL-3.0-or-later
//! Every instruction set of this machine against scalar code.
use olb_cell::Params;
use olb_descriptor::*;
use olb_dynamics::*;
use olb_kernels::Kernels;
use olb_platform_simd::{Backend, Level, Rows, SimdFloat};
use olb_testkit::Rng;

struct Row<R> {
    pops: Vec<Vec<R>>,
    force: Vec<Vec<R>>,
    statistic: [Vec<f64>; 2],
}

fn sample<R: SimdFloat, D: Descriptor>(n: usize) -> Row<R> {
    let mut rng = Rng(5);
    let mut column = |size: f64| -> Vec<R> {
        (0..n)
            .map(|_| R::from_f64(rng.range(-size, size)))
            .collect()
    };
    let pops = (0..D::Q).map(|_| column(0.02)).collect();
    let force = (0..3).map(|_| column(0.001)).collect();
    Row {
        pops,
        force,
        statistic: [vec![0.0; n], vec![0.0; n]],
    }
}

/// Collide a row in pieces that start at the given cells.
fn run<K: Kernels<D>, R: SimdFloat, D: Descriptor>(b: Backend, n: usize, cuts: &[usize]) -> Row<R> {
    let mut row = sample::<R, D>(n);
    let ends = cuts.iter().skip(1).copied().chain([n]);
    for (from, to) in cuts.iter().copied().zip(ends) {
        let mut pops: Vec<&mut [R]> = row.pops.iter_mut().map(|c| &mut c[from..to]).collect();
        let [rho, u_sqr] = &mut row.statistic;
        let rows = Rows {
            pops: &mut pops,
            force: std::array::from_fn(|d| {
                if d < D::D {
                    &row.force[d][from..to]
                } else {
                    &[]
                }
            }),
            density: &[],
            velocity: &[],
            omega: &mut [],
            statistic: [&mut rho[from..to], &mut u_sqr[from..to]],
        };
        R::collide::<K, D>(b, rows, &Params::new(R::from_f64(1.3)));
    }
    row
}

fn distance<R: SimdFloat>(a: &Row<R>, b: &Row<R>) -> f64 {
    let pops = |r: &Row<R>| -> Vec<f64> {
        let p = r.pops.iter().flatten().map(|v| v.to_f64());
        p.chain(r.statistic.iter().flatten().copied()).collect()
    };
    let pairs = pops(a).into_iter().zip(pops(b));
    pairs.fold(0.0, |m, (x, y)| {
        if x.to_bits() == y.to_bits() {
            m
        } else {
            m.max((x - y).abs()).max(f64::MIN_POSITIVE)
        }
    })
}

fn check<K: Kernels<D>, R: SimdFloat, D: Descriptor>() {
    let n = 37; // full registers and a remainder at every width
    let backend = |level, fast| Backend { level, fast };
    let reference = run::<K, R, D>(backend(Level::Scalar, false), n, &[0]);
    let tolerance = if R::BYTES == 8 { 1e-15 } else { 4e-7 };
    let mut tested = 0;
    for level in Level::ALL.into_iter().filter(|l| l.available()) {
        let exact = run::<K, R, D>(backend(level, false), n, &[0]);
        assert_eq!(distance(&exact, &reference), 0.0, "{level:?} exact");
        let fast = run::<K, R, D>(backend(level, true), n, &[0]);
        let d = distance(&fast, &reference);
        assert!(d < tolerance, "{level:?} fast: {d:e}");
        // the result of a cell does not depend on where its row starts or ends
        for is_fast in [false, true] {
            let whole = run::<K, R, D>(backend(level, is_fast), n, &[0]);
            let cut = run::<K, R, D>(backend(level, is_fast), n, &[0, 3, 20]);
            assert_eq!(distance(&whole, &cut), 0.0, "{level:?} fast {is_fast}");
        }
        tested += 1;
    }
    #[cfg(target_arch = "x86_64")]
    let has_simd = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_simd = cfg!(target_arch = "aarch64");
    assert!(tested >= 2 || !has_simd);
    // a build server without SIMD would test nothing
    assert!(has_simd || std::env::var_os("CI").is_none());
}

macro_rules! lattices {
    ($($name:ident: $d:ty),*) => {$(
        #[test]
        fn $name() {
            check::<Bgk, f64, $d>();
            check::<Bgk, f32, $d>();
            check::<Trt, f64, $d>();
            check::<Rlb, f32, $d>();
            check::<ConstRhoBgk, f64, $d>();
            check::<Guo<Bgk>, f64, $d>();
            check::<Guo<SmagorinskyBgk>, f64, $d>();
            check::<SmagorinskyBgk, f32, $d>();
            check::<ForcedTrt, f64, $d>();
        }
    )*};
}
lattices!(d2q9: D2Q9, d3q15: D3Q15, d3q19: D3Q19, d3q27: D3Q27);

/// An instruction set that the machine lacks must not be executed.
#[test]
fn unavailable_levels_fall_back() {
    for level in Level::ALL {
        let b = Backend { level, fast: false };
        let scalar = Backend {
            level: Level::Scalar,
            fast: false,
        };
        let (x, y) = (
            run::<Bgk, f64, D2Q9>(b, 9, &[0]),
            run::<Bgk, f64, D2Q9>(scalar, 9, &[0]),
        );
        assert_eq!(distance(&x, &y), 0.0);
    }
}

#[test]
#[should_panic(expected = "different lengths")]
fn uneven_rows_are_refused() {
    let mut columns = vec![vec![0.0f64; 8]; 9];
    columns[4].pop();
    let mut pops: Vec<&mut [f64]> = columns.iter_mut().map(|c| &mut c[..]).collect();
    let rows = Rows {
        pops: &mut pops,
        force: [&[]; 3],
        density: &[],
        velocity: &[],
        omega: &mut [],
        statistic: [&mut [], &mut []],
    };
    f64::collide::<Bgk, D2Q9>(Backend::default(), rows, &Params::new(1.0));
}
