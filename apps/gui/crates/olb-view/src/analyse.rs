// SPDX-License-Identifier: GPL-3.0-or-later
//! Numbers from fields: lines through them, statistics, comparison.

use crate::grid::Scalar;
use std::fmt::Write;

/// Columns of numbers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    /// Name of each column, with its unit.
    pub columns: Vec<String>,
    /// The rows; NaN where there is no value.
    pub rows: Vec<Vec<f64>>,
}

impl Table {
    /// As comma-separated values. Numbers keep all their digits; gaps stay empty.
    pub fn csv(&self) -> String {
        let quoted = |c: &String| {
            if c.contains(['"', ',', '\n']) {
                format!("\"{}\"", c.replace('"', "\"\""))
            } else {
                c.clone()
            }
        };
        let mut out = self
            .columns
            .iter()
            .map(quoted)
            .collect::<Vec<_>>()
            .join(",");
        out.push('\n');
        for row in &self.rows {
            for (k, v) in row.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                if !v.is_nan() {
                    let _ = write!(out, "{v}"); // writing to a string cannot fail
                }
            }
            out.push('\n');
        }
        out
    }
}

/// Round numbers between two values for an axis, about `n` of them.
pub fn ticks(low: f64, high: f64, n: usize) -> Vec<f64> {
    let span = high - low;
    if !(span > 0.0 && span.is_finite()) {
        return vec![low];
    }
    let rough = span / n.max(1) as f64;
    let ten = 10f64.powf(rough.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].map(|k| k * ten);
    let step = step.into_iter().find(|s| *s >= rough).unwrap_or(10.0 * ten);
    let (first, last) = ((low / step).ceil() as i64, (high / step).floor() as i64);
    let at = |k: i64| (k as f64 * step).clamp(low, high);
    (first..=last).map(at).collect()
}

/// Why two fields cannot be combined.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the fields have different grids: {0:?} and {1:?} points")]
pub struct DifferentGrids([usize; 3], [usize; 3]);

fn same_grid(a: &Scalar, b: &Scalar) -> Result<(), DifferentGrids> {
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-6 * a.points.spacing;
    let (p, q) = (&a.points, &b.points);
    let same = p.size == q.size
        && near(p.spacing, q.spacing)
        && p.origin.iter().zip(&q.origin).all(|(x, y)| near(*x, *y));
    same.then_some(()).ok_or(DifferentGrids(p.size, q.size))
}

/// The first minus the second.
pub fn difference(a: &Scalar, b: &Scalar) -> Result<Scalar, DifferentGrids> {
    same_grid(a, b)?;
    let values = a.values.iter().zip(b.values.iter()).map(|(x, y)| x - y);
    Ok(Scalar::new(a.points, values.collect()))
}

/// Mean and standard deviation (of the whole population) of several fields at each point.
/// `None` without a field.
pub fn mean_and_deviation(all: &[&Scalar]) -> Option<Result<[Scalar; 2], DifferentGrids>> {
    let first = all.first()?;
    for s in all {
        if let Err(e) = same_grid(first, s) {
            return Some(Err(e));
        }
    }
    let n = all.len() as f64;
    let (mut mean, mut deviation) = (Vec::new(), Vec::new());
    for k in 0..first.values.len() {
        let value = |s: &&Scalar| f64::from(s.values[k]);
        let m = all.iter().map(value).sum::<f64>() / n;
        let d = all.iter().map(|s| (value(s) - m).powi(2)).sum::<f64>() / n;
        mean.push(m as f32);
        deviation.push(d.sqrt() as f32);
    }
    Some(Ok([mean, deviation].map(|v| Scalar::new(first.points, v))))
}

/// What is known about the values in the fluid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Statistics {
    /// Points in the fluid.
    pub points: usize,
    /// Smallest value.
    pub low: f64,
    /// Largest value.
    pub high: f64,
    /// Mean.
    pub mean: f64,
    /// Standard deviation of all values.
    pub deviation: f64,
    /// Root of the mean square.
    pub rms: f64,
}

/// Statistics of a field; `None` if everything is solid.
pub fn statistics(s: &Scalar) -> Option<Statistics> {
    let values = || {
        s.values
            .iter()
            .filter(|v| !v.is_nan())
            .map(|&v| f64::from(v))
    };
    let points = values().count();
    if points == 0 {
        return None;
    }
    let n = points as f64;
    let mean = values().sum::<f64>() / n;
    Some(Statistics {
        points,
        low: values().fold(f64::INFINITY, f64::min),
        high: values().fold(f64::NEG_INFINITY, f64::max),
        mean,
        deviation: (values().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt(),
        rms: (values().map(|v| v * v).sum::<f64>() / n).sqrt(),
    })
}

/// Number of values in each of `bins` equal parts of the range; the middle of each part and
/// the number.
pub fn histogram(s: &Scalar, bins: usize) -> Vec<[f64; 2]> {
    let bins = bins.clamp(1, 1000);
    let [low, high] = s.range.map(f64::from);
    let width = (high - low) / bins as f64;
    let mut n = vec![0.0; bins];
    for &v in s.values.iter().filter(|v| !v.is_nan()) {
        let k = if width > 0.0 {
            ((f64::from(v) - low) / width) as usize
        } else {
            0
        };
        n[k.min(bins - 1)] += 1.0;
    }
    let middle = |k: usize| low + (k as f64 + 0.5) * width;
    n.into_iter()
        .enumerate()
        .map(|(k, n)| [middle(k), n])
        .collect()
}

/// Values along an axis through the points next to a place, which is given in shares of the
/// box. Each entry is the position in m and the value; NaN in solids.
pub fn profile(s: &Scalar, axis: usize, place: [f32; 3]) -> Vec<[f64; 2]> {
    let (axis, points) = (axis.min(2), &s.points);
    if points.is_empty() {
        return Vec::new();
    }
    let near = |d: usize| {
        let last = points.size[d] - 1;
        ((place[d].clamp(0.0, 1.0) * last as f32).round() as usize).min(last)
    };
    let mut r = [near(0), near(1), near(2)];
    (0..points.size[axis])
        .map(|k| {
            r[axis] = k;
            let x = points.origin[axis] + points.spacing * k as f64;
            [x, f64::from(s.values[points.index(r)])]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::tests::grid;

    fn field(f: impl Fn([f64; 3]) -> f64) -> Scalar {
        let g = grid([5, 4, 3], 0.5, |_| [0.0; 3], f);
        Scalar::new(g.points, g.pressure)
    }

    #[test]
    fn statistics_of_known_values() {
        let s = field(|[x, y, _]| if y > 0.7 { f64::NAN } else { x });
        let t = statistics(&s).unwrap();
        // x = -1, -0.5, 0, 0.5, 1 on three of four rows and three layers
        assert_eq!((t.points, t.low, t.high, t.mean), (45, -1.0, 1.0, 0.0));
        assert!((t.deviation - 0.5f64.sqrt()).abs() < 1e-12 && t.rms == t.deviation);
        assert!(statistics(&field(|_| f64::NAN)).is_none());
        let h = histogram(&s, 5);
        assert_eq!(h.iter().map(|b| b[1]).collect::<Vec<_>>(), [9.0; 5]);
        assert!((h[0][0] + 0.8).abs() < 1e-6);
        assert_eq!(histogram(&field(|_| 2.0), 3)[0][1], 60.0);
    }

    #[test]
    fn comparison_needs_equal_grids() {
        let (a, b) = (field(|[x, _, _]| x + 1.0), field(|[x, _, _]| x - 1.0));
        let d = difference(&a, &b).unwrap();
        assert!(d.values.iter().all(|v| *v == 2.0));
        let [m, s] = mean_and_deviation(&[&a, &b]).unwrap().unwrap();
        assert_eq!((m.values[4], s.values[4]), (1.0, 1.0));
        let mut other = a.clone();
        other.points.spacing = 1.0;
        assert!(difference(&a, &other).is_err());
        assert!(mean_and_deviation(&[&a, &other]).unwrap().is_err());
        assert!(mean_and_deviation(&[]).is_none());
    }

    #[test]
    fn a_profile_follows_its_axis() {
        let s = field(|[x, y, z]| x + 10.0 * y + 100.0 * z);
        let p = profile(&s, 1, [1.0, 0.3, 0.0]);
        assert_eq!(p.len(), 4);
        let want = |y: f64| 1.0 + 10.0 * y - 50.0;
        for [y, v] in p {
            assert!((v - want(y)).abs() < 1e-4, "{y} {v}");
        }
    }

    #[test]
    fn csv_keeps_digits_and_gaps() {
        let t = Table {
            columns: vec!["x, m".into(), "u".into()],
            rows: vec![vec![0.1, f64::NAN], vec![1.0 / 3.0, 2.0]],
        };
        assert_eq!(t.csv(), "\"x, m\",u\n0.1,\n0.3333333333333333,2\n");
    }

    #[test]
    fn ticks_are_round() {
        assert_eq!(
            ticks(0.0, 1.0, 5),
            [0.0, 0.2, 0.4, 0.6000000000000001, 0.8, 1.0]
        );
        assert_eq!(ticks(-3.0, 14.0, 4), [0.0, 5.0, 10.0]);
        assert_eq!(ticks(2.0, 2.0, 4), [2.0]);
        assert_eq!(ticks(f64::NAN, 2.0, 4).len(), 1);
        for (a, b) in [(1e-9, 3e-9), (-1e6, 2.5e6), (99.0, 99.5)] {
            let t = ticks(a, b, 5);
            assert!((2..=7).contains(&t.len()), "{t:?}");
            assert!(t.iter().all(|v| (a..=b).contains(v)));
        }
    }
}
