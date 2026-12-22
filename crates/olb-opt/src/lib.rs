// SPDX-License-Identifier: GPL-3.0-or-later
//! Finds the parameters for which a number that depends on a flow is smallest.
//!
//! The method is L-BFGS with bounds: directions from the last gradients, projected onto the
//! admissible box, with a line search that accepts only a sufficient decrease.
//! J. Nocedal and S. J. Wright, Numerical Optimization, 2nd ed. (2006), sections 7.2 and 16.7.
//!
//! Upstream: src/optimization/optimizers/optimizerLBFGS.h @ 11b5b76e has the same purpose. The
//! gradient may come from `olb-ad` or from any other source.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// Settings of the search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lbfgs {
    /// Number of past gradients that shape a direction.
    pub memory: usize,
    /// Largest number of accepted steps.
    pub iterations: usize,
    /// Done when the largest component of the projected gradient is this fraction of that at
    /// the start.
    pub tolerance: f64,
    /// Length of the first step: the largest change of a parameter.
    pub first_step: f64,
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self {
            memory: 10,
            iterations: 100,
            tolerance: 1e-6,
            first_step: 1.0,
        }
    }
}

/// Why the search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// The gradient is as small as requested.
    Converged,
    /// The number of steps is used up.
    Iterations,
    /// No step along the direction lowers the value: rounding, or a wrong gradient.
    Stalled,
}

/// Result of a search.
#[derive(Clone, Debug, PartialEq)]
pub struct Minimum {
    /// The parameters.
    pub at: Vec<f64>,
    /// The value there.
    pub value: f64,
    /// Values of all accepted steps, with the start.
    pub history: Vec<f64>,
    /// How often the function was evaluated.
    pub evaluations: usize,
    /// Why it ended.
    pub end: End,
}

/// Why a search cannot run.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum OptError<E> {
    /// The function failed at the start. Later failures count as an infinite value.
    #[error(transparent)]
    Function(E),
    /// The value or the gradient at the start is not finite.
    #[error("the value or the gradient at the start is not finite")]
    NotFinite,
    /// The lists do not fit each other.
    #[error("start, bounds and gradient need the same length, and lower bounds below upper ones")]
    Shape,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl Lbfgs {
    /// Search from `start`. `f` returns the value and the gradient. Every parameter stays
    /// within its pair in `bounds`; an empty list means no bounds.
    pub fn minimise<E>(
        &self,
        start: &[f64],
        bounds: &[[f64; 2]],
        mut f: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), E>,
    ) -> Result<Minimum, OptError<E>> {
        let n = start.len();
        // a NaN is no bound either
        let ordered = bounds.iter().all(|[lo, hi]| lo <= hi);
        if !ordered || !(bounds.is_empty() || bounds.len() == n) {
            return Err(OptError::Shape);
        }
        let limit = |k: usize| bounds.get(k).copied().unwrap_or([f64::MIN, f64::MAX]);
        let project = |k: usize, v: f64| v.clamp(limit(k)[0], limit(k)[1]);
        let mut x: Vec<f64> = (0..n).map(|k| project(k, start[k])).collect();
        let (mut value, mut gradient) = f(&x).map_err(OptError::Function)?;
        if gradient.len() != n {
            return Err(OptError::Shape);
        }
        if !value.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
            return Err(OptError::NotFinite);
        }
        let mut result = Minimum {
            at: Vec::new(),
            value,
            history: vec![value],
            evaluations: 1,
            end: End::Iterations,
        };
        // changes of the parameters and of the gradient
        let mut pairs: VecDeque<(Vec<f64>, Vec<f64>)> = VecDeque::new();
        // a parameter at a bound that wants to leave the box does not take part
        let free = |x: &[f64], g: &[f64]| -> Vec<f64> {
            let held = |k: usize| {
                let [lo, hi] = limit(k);
                (x[k] <= lo && g[k] > 0.0) || (x[k] >= hi && g[k] < 0.0)
            };
            (0..n).map(|k| if held(k) { 0.0 } else { g[k] }).collect()
        };
        let largest = |g: &[f64]| g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let goal = self.tolerance * largest(&free(&x, &gradient));
        for _ in 0..self.iterations {
            let g = free(&x, &gradient);
            if largest(&g) <= goal {
                result.end = End::Converged;
                break;
            }
            let mut accepted = None;
            // if the shaped direction fails, once more with the gradient itself
            for _ in 0..2 {
                let direction = self.direction(&g, &pairs);
                // against rounding: always downhill
                let downhill = dot(&direction, &g) < 0.0;
                let direction = if downhill {
                    direction
                } else {
                    pairs.clear();
                    self.direction(&g, &pairs)
                };
                let mut length = 1.0;
                for _ in 0..40 {
                    let to = |k: usize| project(k, x[k] + length * direction[k]);
                    let next: Vec<f64> = (0..n).map(to).collect();
                    let moved: Vec<f64> = next.iter().zip(&x).map(|(a, b)| a - b).collect();
                    result.evaluations += 1;
                    if let Ok((v, g)) = f(&next)
                        && v <= value + 1e-4 * dot(&moved, &gradient)
                        && v < value
                        && g.iter().all(|g| g.is_finite())
                    {
                        accepted = Some((next, moved, v, g));
                        break;
                    }
                    length *= 0.5;
                }
                if accepted.is_some() || pairs.is_empty() {
                    break;
                }
                pairs.clear();
            }
            let Some((next, moved, v, g)) = accepted else {
                result.end = End::Stalled;
                break;
            };
            let change: Vec<f64> = g.iter().zip(&gradient).map(|(a, b)| a - b).collect();
            // without positive curvature the pair would spoil the direction
            if dot(&moved, &change)
                > 1e-10 * dot(&change, &change).sqrt() * dot(&moved, &moved).sqrt()
            {
                pairs.push_back((moved, change));
                if pairs.len() > self.memory {
                    pairs.pop_front();
                }
            }
            (x, value, gradient) = (next, v, g);
            result.history.push(value);
        }
        if result.end == End::Iterations && largest(&free(&x, &gradient)) <= goal {
            result.end = End::Converged;
        }
        result.at = x;
        result.value = value;
        Ok(result)
    }

    /// `−H g` with the approximate inverse Hessian of the pairs.
    fn direction(&self, g: &[f64], pairs: &VecDeque<(Vec<f64>, Vec<f64>)>) -> Vec<f64> {
        let mut q = g.to_vec();
        let mut shares = Vec::with_capacity(pairs.len());
        for (s, y) in pairs.iter().rev() {
            let a = dot(s, &q) / dot(s, y);
            q.iter_mut().zip(y).for_each(|(q, y)| *q -= a * y);
            shares.push(a);
        }
        let scale = match pairs.back() {
            Some((s, y)) => dot(s, y) / dot(y, y),
            None => self.first_step / g.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs())),
        };
        q.iter_mut().for_each(|q| *q *= scale);
        for ((s, y), a) in pairs.iter().zip(shares.iter().rev()) {
            let b = dot(y, &q) / dot(s, y);
            q.iter_mut().zip(s).for_each(|(q, s)| *q += (a - b) * s);
        }
        // a parameter that is held at a bound stays there
        for (q, g) in q.iter_mut().zip(g) {
            *q = if *g == 0.0 { 0.0 } else { -*q };
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    fn rosenbrock(x: &[f64]) -> Result<(f64, Vec<f64>), Infallible> {
        let mut g = vec![0.0; x.len()];
        let mut v = 0.0;
        for k in 0..x.len() - 1 {
            let (a, b) = (1.0 - x[k], x[k + 1] - x[k] * x[k]);
            v += a * a + 100.0 * b * b;
            g[k] += -2.0 * a - 400.0 * x[k] * b;
            g[k + 1] += 200.0 * b;
        }
        Ok((v, g))
    }

    #[test]
    fn a_curved_valley() {
        let search = Lbfgs {
            iterations: 200,
            tolerance: 1e-9,
            ..Lbfgs::default()
        };
        let m = search
            .minimise(&[-1.2, 1.0, -0.5, 0.8], &[], rosenbrock)
            .unwrap();
        println!(
            "{} steps, {} evaluations",
            m.history.len() - 1,
            m.evaluations
        );
        assert_eq!(m.end, End::Converged);
        assert!(m.at.iter().all(|x| (x - 1.0).abs() < 1e-7), "{:?}", m.at);
        assert!(m.history.windows(2).all(|w| w[1] < w[0]));
    }

    /// With x ≤ 0.5 the minimum of the valley in two dimensions is at (0.5, 0.25).
    #[test]
    fn a_minimum_on_a_bound() {
        let bounds = [[-2.0, 0.5], [-2.0, 2.0]];
        let m = Lbfgs::default().minimise(&[-1.2, 1.0], &bounds, |x| {
            assert!(x[0] <= 0.5);
            rosenbrock(x)
        });
        let m = m.unwrap();
        assert_eq!((m.end, m.at[0]), (End::Converged, 0.5));
        assert!((m.at[1] - 0.25).abs() < 1e-6, "{:?}", m.at);
    }

    #[test]
    fn mistakes_are_errors() {
        let l = Lbfgs::default();
        let shape = Err(OptError::Shape);
        assert_eq!(l.minimise(&[0.0; 2], &[[0.0, 1.0]], rosenbrock), shape);
        assert_eq!(l.minimise(&[0.0; 2], &[[1.0, 0.0]; 2], rosenbrock), shape);
        let nan = l.minimise(&[f64::NAN; 2], &[], rosenbrock);
        assert_eq!(nan, Err(OptError::NotFinite));
        let failed = l.minimise(&[0.0], &[], |_| Err("diverged"));
        assert_eq!(failed, Err(OptError::Function("diverged")));
        // a gradient with the wrong sign cannot lower the value
        let wrong = l.minimise(&[1.0], &[], |x| {
            Ok::<_, Infallible>((x[0] * x[0], vec![-x[0]]))
        });
        assert_eq!(wrong.unwrap().end, End::Stalled);
    }
}
