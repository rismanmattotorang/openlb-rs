// SPDX-License-Identifier: GPL-3.0-or-later
//! From a measured flow curve to the parameters of a model.

use olb_case::Rheology;
use olb_core::units::Pressure;

/// One point of a flow curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Shear rate in 1/s.
    pub shear_rate: f64,
    /// Shear stress.
    pub stress: Pressure,
}

/// Result of a fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    /// The fluid, as a case file takes it.
    pub rheology: Rheology,
    /// Root mean square of the relative errors of the stress.
    pub error: f64,
    /// Lowest and highest shear rate of the samples. Outside of them the model is a guess.
    pub range: [f64; 2],
}

/// Why a curve has no fit.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum FitError {
    /// Fewer shear rates than parameters.
    #[error("needs samples at four different shear rates or more")]
    TooFew,
    /// A sample cannot be right.
    #[error("sample {0}: shear rate and stress must be positive and finite")]
    Sample(usize),
    /// A line of the text is not a sample.
    #[error("line {0}: expected a shear rate in 1/s and a stress in Pa")]
    Line(usize),
    /// The stress does not grow with the shear rate.
    #[error("the stress does not grow with the shear rate")]
    NotAFluid,
    /// The best exponent is at the end of the range that was searched.
    #[error("no exponent between 0.05 and 2 fits the samples; the curve bends another way")]
    Exponent,
}

/// Read a flow curve: a shear rate in 1/s and a stress in Pa per line, separated by a comma,
/// a semicolon or blanks. The first line may be a heading, that is, without any number; lines with `#` are skipped.
pub fn parse_curve(text: &str) -> Result<Vec<Sample>, FitError> {
    let mut samples = Vec::new();
    let mut heading = true;
    // spreadsheets mark UTF-8 files at their start
    let text = text.trim_start_matches('\u{feff}');
    for (k, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let words = line.split([',', ';', ' ', '\t']).filter(|w| !w.is_empty());
        let numbers: Vec<Option<f64>> = words.map(|w| w.parse().ok()).collect();
        match numbers[..] {
            [Some(shear_rate), Some(stress)] => samples.push(Sample {
                shear_rate,
                stress: Pressure::new(stress),
            }),
            _ if heading && numbers.iter().all(Option::is_none) => {}
            _ => return Err(FitError::Line(k + 1)),
        }
        heading = false;
    }
    Ok(samples)
}

/// Fit `τ = τ₀ + K γⁿ` with the least sum of squared relative errors.
///
/// For a given exponent the two other parameters follow from a linear system, so only the
/// exponent is searched. A yield stress that would be negative is zero.
pub fn fit_herschel_bulkley(samples: &[Sample]) -> Result<Fit, FitError> {
    let good = |v: f64| v.is_finite() && v > 0.0;
    let bad = |s: &Sample| !(good(s.shear_rate) && good(s.stress.si()));
    if let Some(k) = samples.iter().position(bad) {
        return Err(FitError::Sample(k + 1));
    }
    let mut rates: Vec<f64> = samples.iter().map(|s| s.shear_rate).collect();
    rates.sort_by(f64::total_cmp);
    rates.dedup();
    if rates.len() < 4 {
        return Err(FitError::TooFew);
    }
    let range = [rates[0], rates[rates.len() - 1]];

    // error, yield stress and consistency for an exponent
    let solve = |n: f64| -> (f64, f64, f64) {
        let (mut a, mut b, mut c, mut p, mut q) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for s in samples {
            // rows (1/τ, γⁿ/τ) with the right-hand side 1; γ relative to the largest rate
            let x = 1.0 / s.stress.si();
            let y = (s.shear_rate / range[1]).powf(n) * x;
            a += x * x;
            b += x * y;
            c += y * y;
            p += x;
            q += y;
        }
        let determinant = a * c - b * b;
        let (mut t, mut k) = ((p * c - q * b) / determinant, (a * q - b * p) / determinant);
        if t < 0.0 || t.is_nan() {
            (t, k) = (0.0, q / c);
        }
        let off = |s: &Sample| {
            let stress = t + k * (s.shear_rate / range[1]).powf(n);
            (stress / s.stress.si() - 1.0).powi(2)
        };
        let error = (samples.iter().map(off).sum::<f64>() / samples.len() as f64).sqrt();
        (error, t, k)
    };
    // a coarse search first: the error may have more than one minimum
    const GRID: usize = 60;
    let exponent = |k: usize| 0.05 * (2.0f64 / 0.05).powf(k as f64 / GRID as f64);
    let best = (0..=GRID).min_by(|&a, &b| solve(exponent(a)).0.total_cmp(&solve(exponent(b)).0));
    let best = best.unwrap_or(0);
    let (mut low, mut high) = (
        exponent(best.saturating_sub(1)),
        exponent((best + 1).min(GRID)),
    );
    for _ in 0..80 {
        let third = (high - low) / 3.0;
        if solve(low + third).0 < solve(high - third).0 {
            high -= third;
        } else {
            low += third;
        }
    }
    let n = 0.5 * (low + high);
    let (error, yield_stress, k) = solve(n);
    // `k` is the stress that the highest rate adds; a flat curve has rounding there
    if k <= 1e-6 * yield_stress || k.is_nan() {
        return Err(FitError::NotAFluid);
    }
    if !(exponent(0) * 1.001..exponent(GRID) * 0.999).contains(&n) {
        return Err(FitError::Exponent);
    }
    Ok(Fit {
        rheology: Rheology::HerschelBulkley {
            consistency: k / range[1].powf(n),
            exponent: n,
            yield_stress,
            // well below the measurement, where the model says "nearly rigid" anyway
            min_shear_rate: 0.1 * range[0],
        },
        error,
        range,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(f: impl Fn(f64) -> f64) -> Vec<Sample> {
        let rate = |k: i32| 0.01 * 10f64.powf(f64::from(k) / 5.0);
        let sample = |k| Sample {
            shear_rate: rate(k),
            stress: Pressure::new(f(rate(k))),
        };
        (0..=20).map(sample).collect()
    }

    #[test]
    fn a_curve_gives_back_its_parameters() {
        for (yield_stress, consistency, exponent) in
            [(80.0, 12.0, 0.6), (0.0, 3.0, 0.4), (5.0, 0.02, 1.0)]
        {
            let samples = curve(|g| yield_stress + consistency * g.powf(exponent));
            let fit = fit_herschel_bulkley(&samples).unwrap();
            let Rheology::HerschelBulkley {
                consistency: k,
                exponent: n,
                yield_stress: t,
                ..
            } = fit.rheology
            else {
                panic!("{fit:?}");
            };
            assert!(fit.error < 1e-6, "{fit:?}");
            assert!((n - exponent).abs() < 1e-4 && (k / consistency - 1.0).abs() < 1e-3);
            assert!((t - yield_stress).abs() < 1e-3, "{fit:?}");
        }
    }

    /// Errors of 5 % in the stress move the curve by less than that.
    #[test]
    fn a_noisy_curve() {
        let clean = |g: f64| 40.0 + 8.0 * g.powf(0.5);
        let mut samples = curve(clean);
        for (k, s) in samples.iter_mut().enumerate() {
            s.stress = s.stress * (1.0 + 0.05 * (2.4 * k as f64).sin());
        }
        let fit = fit_herschel_bulkley(&samples).unwrap();
        assert!(fit.error > 0.01 && fit.error < 0.05, "{fit:?}");
        for g in [0.01, 0.1, 1.0, 10.0, 100.0] {
            let off = fit.rheology.stress(g) / clean(g) - 1.0;
            assert!(off.abs() < 0.05, "{g}: {off}");
        }
    }

    #[test]
    fn text_and_mistakes() {
        let text = "shear rate,stress\n# lotion\n0.1, 41\n1;48\n10\t65\n\n100 120\n";
        let samples = parse_curve(text).unwrap();
        assert_eq!(samples.len(), 4);
        assert_eq!(samples[2].stress.si(), 65.0);
        fit_herschel_bulkley(&samples).unwrap();
        assert_eq!(parse_curve("1,2\nx,3"), Err(FitError::Line(2)));
        assert_eq!(parse_curve("1,2,3"), Err(FitError::Line(1)));
        assert_eq!(fit_herschel_bulkley(&samples[..3]), Err(FitError::TooFew));
        let mut wrong = samples.clone();
        wrong[1].stress = Pressure::new(f64::NAN);
        assert_eq!(fit_herschel_bulkley(&wrong), Err(FitError::Sample(2)));
        // a mark at the start is no heading, and neither is a line with a mistake
        assert_eq!(parse_curve("\u{feff}1,2\n3,4\n").unwrap().len(), 2);
        assert_eq!(parse_curve("1.x,2\n3,4\n"), Err(FitError::Line(1)));
        let steep = curve(|g| 0.001 * g.powi(3));
        assert_eq!(fit_herschel_bulkley(&steep), Err(FitError::Exponent));
        let flat = curve(|_| 41.0);
        assert_eq!(fit_herschel_bulkley(&flat), Err(FitError::NotAFluid));
        let falling = curve(|g| 10.0 / (1.0 + g));
        assert_eq!(fit_herschel_bulkley(&falling), Err(FitError::NotAFluid));
    }
}
