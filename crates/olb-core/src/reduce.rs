// SPDX-License-Identifier: GPL-3.0-or-later
//! Reproducible summation (SPECS.md, proposition 13).

/// Sum over a pairwise tree whose shape depends only on the number of values.
///
/// The tree splits at the largest power of two below the length, so the result does not
/// depend on how the values were distributed over blocks, threads or ranks.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    match values {
        [] => 0.0,
        [v] => *v,
        [a, b] => a + b,
        _ => {
            let split = values.len().next_power_of_two() / 2;
            let (left, right) = values.split_at(split);
            pairwise_sum(left) + pairwise_sum(right)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_for_integers_and_accurate_for_tenths() {
        let ints: Vec<f64> = (1..=1000).map(f64::from).collect();
        assert_eq!(pairwise_sum(&ints), 500_500.0);
        let tenths = vec![0.1; 1 << 20];
        let naive: f64 = tenths.iter().sum();
        let exact = 0.1 * f64::from(1 << 20);
        assert!((pairwise_sum(&tenths) - exact).abs() <= (naive - exact).abs());
        assert_eq!(pairwise_sum(&[]), 0.0);
    }
}
