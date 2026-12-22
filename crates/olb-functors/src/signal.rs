// SPDX-License-Identifier: GPL-3.0-or-later
//! Analysis of a periodic signal such as the lift of a cylinder.

/// Amplitude and frequency of the last periods of a signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oscillation {
    /// Largest value.
    pub max: f64,
    /// Smallest value.
    pub min: f64,
    /// Periods per sample.
    pub frequency: f64,
    /// First sample of the evaluated periods.
    pub first: usize,
    /// One past their last sample.
    pub end: usize,
}

impl Oscillation {
    /// Evaluate the last `periods` periods. A period starts where the signal rises through
    /// its mean; crossings are interpolated between samples.
    ///
    /// `None` if there are fewer periods, or if they differ in length or height by more than
    /// a tenth: a decaying disturbance is not an oscillation.
    pub fn of(signal: &[f64], periods: usize) -> Option<Self> {
        let mean = signal.iter().sum::<f64>() / signal.len().max(1) as f64;
        let rises: Vec<f64> = signal
            .windows(2)
            .enumerate()
            .filter(|(_, w)| w[0] < mean && w[1] >= mean)
            .map(|(k, w)| k as f64 + (mean - w[0]) / (w[1] - w[0]))
            .collect();
        let rises = &rises[rises.len().checked_sub(periods + 1)?..];
        if periods == 0 {
            return None;
        }
        let range = |from: f64, to: f64| {
            let (first, end) = (from as usize, to.ceil() as usize + 1);
            let part = signal[first..end].iter().copied();
            (
                first,
                end,
                part.clone().fold(f64::MAX, f64::min),
                part.fold(f64::MIN, f64::max),
            )
        };
        let alike = |values: Vec<f64>| {
            let low = values.iter().copied().fold(f64::MAX, f64::min);
            let high = values.iter().copied().fold(f64::MIN, f64::max);
            low > 0.9 * high
        };
        let height = |w: &[f64]| {
            let (_, _, min, max) = range(w[0], w[1]);
            max - min
        };
        let lengths = rises.windows(2).map(|w| w[1] - w[0]).collect();
        if !alike(lengths) || !alike(rises.windows(2).map(height).collect()) {
            return None;
        }
        let (from, to) = (rises[0], rises[periods]);
        let (first, end, min, max) = range(from, to);
        Some(Self {
            max,
            min,
            frequency: periods as f64 / (to - from),
            first,
            end,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sine_is_measured() {
        let f = 0.0123;
        let s = |k: usize| 0.2 + 1.5 * (std::f64::consts::TAU * f * k as f64).sin();
        let signal: Vec<f64> = (0..2000).map(s).collect();
        let o = Oscillation::of(&signal, 5).unwrap();
        assert!((o.frequency - f).abs() < 1e-5);
        assert!((o.max - 1.7).abs() < 2e-3 && (o.min + 1.3).abs() < 2e-3);
        assert_eq!(Oscillation::of(&signal[..100], 5), None);
        assert_eq!(Oscillation::of(&[], 1), None);
    }

    #[test]
    fn a_disturbance_that_dies_out_is_no_oscillation() {
        let wave = |k: usize| (0.1 * k as f64).sin();
        let decay: Vec<f64> = (0..2000)
            .map(|k| 1.0 + wave(k) * (-1e-3 * k as f64).exp())
            .collect();
        assert_eq!(Oscillation::of(&decay, 5), None);
        // rounding noise crosses the mean at irregular intervals
        let mut state = 1u64;
        let noise: Vec<f64> = (0..2000)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 40) as f64
            })
            .collect();
        assert_eq!(Oscillation::of(&noise, 5), None);
        // neither does a trend with a ripple on it
        let drift: Vec<f64> = (0..2000).map(|k| 0.05 * k as f64 + wave(k)).collect();
        assert_eq!(Oscillation::of(&drift, 5), None);
    }
}
