// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2025 Mingliang Zhong, Stephan Simonis
//! How uncertain is a result if the inputs are uncertain?
//!
//! Generalised polynomial chaos after D. Xiu and G. E. Karniadakis, SIAM J. Sci. Comput. 24
//! (2002), 619: run the model at the points of a Gauss rule ([`Chaos::samples`]), then write
//! the result as a sum of orthogonal polynomials of the inputs ([`Chaos::fit`]). Mean,
//! deviation and the share of every input follow from the coefficients. A few runs do what
//! takes thousands with random numbers, as long as the result depends smoothly on few inputs.
#![forbid(unsafe_code)]

mod study;
pub use study::{Output, Study, StudyError, study};

/// What cannot be done.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum UqError {
    /// A distribution needs finite numbers and a positive width.
    #[error("input {0} has no valid distribution")]
    Input(usize),
    /// No inputs, or more runs than anyone can want.
    #[error("{inputs} inputs with {points} points each cannot be sampled (limit {LIMIT} runs)")]
    Size {
        /// Number of inputs.
        inputs: usize,
        /// Points per input.
        points: usize,
    },
    /// A Gauss rule with n points knows polynomials below degree n only.
    #[error("order {order} needs at least {} points per input", order + 1)]
    Order {
        /// Highest degree asked for.
        order: usize,
    },
    /// One result for every sample.
    #[error("{got} results for {want} samples, or results of different length")]
    Results {
        /// Results that came.
        got: usize,
        /// Samples there are.
        want: usize,
    },
}

/// Largest number of runs.
const LIMIT: usize = 100_000;

/// Distribution of an input. Inputs are independent of each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    /// All values between two bounds are equally likely.
    Uniform {
        /// Lower bound.
        low: f64,
        /// Upper bound.
        high: f64,
    },
    /// Normal distribution.
    Normal {
        /// Mean.
        mean: f64,
        /// Standard deviation.
        deviation: f64,
    },
}

impl Input {
    fn is_valid(&self) -> bool {
        let (a, b, width) = match *self {
            Self::Uniform { low, high } => (low, high, high - low),
            Self::Normal { mean, deviation } => (mean, deviation, deviation),
        };
        a.is_finite() && b.is_finite() && width > 0.0 && width.is_finite()
    }

    /// Value of the input for a value of the standard variable.
    fn scale(&self, x: f64) -> f64 {
        match *self {
            Self::Uniform { low, high } => 0.5 * (high - low) * x + 0.5 * (low + high),
            Self::Normal { mean, deviation } => mean + deviation * x,
        }
    }

    fn to_standard(self, v: f64) -> f64 {
        match self {
            Self::Uniform { low, high } => (2.0 * v - low - high) / (high - low),
            Self::Normal { mean, deviation } => (v - mean) / deviation,
        }
    }

    /// Legendre polynomials for a uniform input, those of Hermite (the ones of probability
    /// theory) for a normal one: all degrees up to `n`.
    fn polynomials(&self, n: usize, x: f64) -> Vec<f64> {
        let mut p = vec![1.0, x];
        for k in 1..n {
            let (j, a, b) = (k as f64, p[k], p[k - 1]);
            p.push(match self {
                Self::Uniform { .. } => ((2.0 * j + 1.0) * x * a - j * b) / (j + 1.0),
                Self::Normal { .. } => x * a - j * b,
            });
        }
        p.truncate(n + 1);
        p
    }

    /// Mean square of the polynomial of a degree.
    fn norm(&self, n: usize) -> f64 {
        match self {
            Self::Uniform { .. } => 1.0 / (2.0 * n as f64 + 1.0),
            Self::Normal { .. } => (1..=n).map(|k| k as f64).product(),
        }
    }

    /// Points and weights of the Gauss rule. The points are the roots of the polynomial of
    /// degree `n`; those of the degree before lie between them.
    fn gauss(&self, n: usize) -> Vec<(f64, f64)> {
        let edge = match self {
            Self::Uniform { .. } => 1.0,
            // all roots lie closer to 0
            Self::Normal { .. } => 2.0 * (n as f64).sqrt() + 1.0,
        };
        let mut roots: Vec<f64> = Vec::new();
        for degree in 1..=n {
            let mut ends = vec![-edge];
            ends.append(&mut roots);
            ends.push(edge);
            let sign = |x: f64| self.polynomials(degree, x)[degree] > 0.0;
            for w in ends.windows(2) {
                let (mut low, mut high) = (w[0], w[1]);
                let rises = sign(high);
                while let mid = 0.5 * (low + high)
                    && low < mid
                    && mid < high
                {
                    if sign(mid) == rises {
                        high = mid;
                    } else {
                        low = mid;
                    }
                }
                roots.push(0.5 * (low + high));
            }
        }
        let weight = |x: f64| {
            let p = self.polynomials(n - 1, x);
            let sum = |(k, p): (usize, &f64)| p * p / self.norm(k);
            1.0 / p.iter().enumerate().map(sum).sum::<f64>()
        };
        roots.into_iter().map(|x| (x, weight(x))).collect()
    }
}

/// The plan of a study.
#[derive(Clone, Debug)]
pub struct Chaos {
    inputs: Vec<Input>,
    /// Degrees of the polynomials of every term.
    terms: Vec<Vec<usize>>,
    /// Standard variables and weight of every sample.
    points: Vec<(Vec<f64>, f64)>,
}

impl Chaos {
    /// Polynomials up to a total degree `order`, from `points` runs per input.
    ///
    /// Upstream: GeneralizedPolynomialChaos in src/uq/generalizedPolynomialChaos.hh @ 11b5b76e
    pub fn new(inputs: &[Input], order: usize, points: usize) -> Result<Self, UqError> {
        if let Some(k) = inputs.iter().position(|i| !i.is_valid()) {
            return Err(UqError::Input(k));
        }
        let size = UqError::Size {
            inputs: inputs.len(),
            points,
        };
        let runs = u32::try_from(inputs.len()).ok();
        let runs = runs.and_then(|n| points.checked_pow(n));
        if inputs.is_empty() || points == 0 || runs.is_none_or(|n| n > LIMIT) {
            return Err(size);
        }
        if order >= points {
            return Err(UqError::Order { order });
        }
        let mut samples = vec![(Vec::new(), 1.0)];
        for input in inputs {
            let rule = input.gauss(points);
            let next = samples.iter().flat_map(|(x, w)| {
                rule.iter().map(move |(y, v)| {
                    let mut x: Vec<f64> = x.clone();
                    x.push(*y);
                    (x, w * v)
                })
            });
            samples = next.collect();
        }
        let mut terms = Vec::new();
        for total in 0..=order {
            split(total, inputs.len(), &mut Vec::new(), &mut terms);
        }
        Ok(Self {
            inputs: inputs.to_vec(),
            terms,
            points: samples,
        })
    }

    /// Values of the inputs for every run.
    pub fn samples(&self) -> Vec<Vec<f64>> {
        let value = |(x, i): (&f64, &Input)| i.scale(*x);
        let points = self.points.iter();
        points
            .map(|(x, _)| x.iter().zip(&self.inputs).map(value).collect())
            .collect()
    }

    /// Weight of every run in the mean.
    pub fn weights(&self) -> Vec<f64> {
        self.points.iter().map(|p| p.1).collect()
    }

    /// Value of every term at a point of the standard variables.
    fn evaluate(&self, x: &[f64]) -> Vec<f64> {
        let order = self.terms.iter().flatten().copied().max().unwrap_or(0);
        let inputs = self.inputs.iter().zip(x);
        let p: Vec<Vec<f64>> = inputs.map(|(i, x)| i.polynomials(order, *x)).collect();
        let term = |t: &Vec<usize>| t.iter().zip(&p).map(|(&n, p)| p[n]).product();
        self.terms.iter().map(term).collect()
    }

    /// Fit the results of all runs, in the order of the samples. A result may be a single
    /// number or a whole field.
    pub fn fit(&self, results: &[Vec<f64>]) -> Result<Expansion, UqError> {
        let len = results.first().map_or(0, Vec::len);
        if results.len() != self.points.len() || results.iter().any(|r| r.len() != len) {
            return Err(UqError::Results {
                got: results.len(),
                want: self.points.len(),
            });
        }
        let norm = |t: &Vec<usize>| -> f64 {
            let pairs = t.iter().zip(&self.inputs);
            pairs.map(|(&n, i)| i.norm(n)).product()
        };
        let norms: Vec<f64> = self.terms.iter().map(norm).collect();
        let mut coefficients = vec![vec![0.0; len]; self.terms.len()];
        for ((x, w), result) in self.points.iter().zip(results) {
            let values = self.evaluate(x);
            for ((c, v), n) in coefficients.iter_mut().zip(values).zip(&norms) {
                let share = w * v / n;
                c.iter_mut().zip(result).for_each(|(c, r)| *c += share * r);
            }
        }
        Ok(Expansion {
            chaos: self.clone(),
            norms,
            coefficients,
        })
    }
}

/// All ways to write a total as a sum of `parts` degrees, the last one first to grow small.
fn split(total: usize, parts: usize, before: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if parts == 1 {
        let mut term = before.clone();
        term.push(total);
        out.push(term);
        return;
    }
    for first in 0..=total {
        before.push(first);
        split(total - first, parts - 1, before, out);
        before.pop();
    }
}

/// A result as a polynomial of the inputs.
#[derive(Clone, Debug)]
pub struct Expansion {
    chaos: Chaos,
    norms: Vec<f64>,
    coefficients: Vec<Vec<f64>>,
}

impl Expansion {
    /// Coefficients with the degrees of the polynomials they belong to.
    pub fn coefficients(&self) -> impl Iterator<Item = (&[usize], &[f64])> {
        let terms = self.chaos.terms.iter().map(Vec::as_slice);
        terms.zip(self.coefficients.iter().map(Vec::as_slice))
    }

    /// Mean of every number of the result.
    pub fn mean(&self) -> &[f64] {
        &self.coefficients[0]
    }

    /// Variance from the terms that a function selects.
    fn variance_of(&self, select: impl Fn(&[usize]) -> bool) -> Vec<f64> {
        let mut sum = vec![0.0; self.mean().len()];
        let all = self.coefficients().zip(&self.norms).skip(1);
        for ((_, c), n) in all.filter(|((t, _), _)| select(t)) {
            sum.iter_mut().zip(c).for_each(|(s, c)| *s += n * c * c);
        }
        sum
    }

    /// Standard deviation of every number of the result.
    pub fn deviation(&self) -> Vec<f64> {
        let v = self.variance_of(|_| true);
        v.into_iter().map(f64::sqrt).collect()
    }

    /// Share of the variance that would remain if all other inputs were known: the total
    /// index of I. M. Sobol. It is 0 where the result does not vary at all.
    pub fn sensitivity(&self, input: usize) -> Vec<f64> {
        let part = self.variance_of(|t| t.get(input).is_some_and(|&n| n > 0));
        let all = self.variance_of(|_| true);
        let share = |(p, a): (f64, f64)| if a > 0.0 { p / a } else { 0.0 };
        part.into_iter().zip(all).map(share).collect()
    }

    /// The result for other values of the inputs, without a run. It is an interpolation: do
    /// not use it far outside of the samples.
    pub fn at(&self, inputs: &[f64]) -> Result<Vec<f64>, UqError> {
        let c = &self.chaos;
        if inputs.len() != c.inputs.len() {
            return Err(UqError::Results {
                got: inputs.len(),
                want: c.inputs.len(),
            });
        }
        let pairs = c.inputs.iter().zip(inputs);
        let x: Vec<f64> = pairs.map(|(i, v)| i.to_standard(*v)).collect();
        let mut sum = vec![0.0; self.mean().len()];
        for (value, term) in c.evaluate(&x).iter().zip(&self.coefficients) {
            sum.iter_mut().zip(term).for_each(|(s, t)| *s += value * t);
        }
        Ok(sum)
    }
}
