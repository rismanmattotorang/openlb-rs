// SPDX-License-Identifier: GPL-3.0-or-later
//! A field model from proper orthogonal decomposition: a flow is the mean of the training
//! flows plus a few shapes, whose strengths follow from the parameters by interpolation.
//!
//! L. Sirovich, Quart. Appl. Math. 45 (1987), 561-590, for the shapes from the correlations
//! of the snapshots. The strengths come from cubic radial functions and a plane, which pass
//! through all samples and have no parameter to tune.

use crate::{FieldModel, ModelError, ModelSpec, Prediction, Tensors, invalid};
use olb_case::Flow;
use olb_data::{Manifest, Split};
use std::path::Path;

/// See the module.
#[derive(Clone, Debug, PartialEq)]
pub struct Pod {
    spec: ModelSpec,
    /// Per parameter: is its logarithm used?
    log: Vec<bool>,
    /// Scaled parameters of the samples.
    points: Vec<Vec<f64>>,
    mean: Vec<f64>,
    /// Shapes, one after the other.
    shapes: Vec<f64>,
    /// Per shape: a weight for every sample, a constant and a slope for every parameter.
    weights: Vec<Vec<f64>>,
    /// Pressure is stored in units of density times velocity squared.
    pressure_unit: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Eigenvalues and eigenvectors of a symmetric matrix by Jacobi rotations, largest first.
fn eigen(mut a: Vec<Vec<f64>>) -> Vec<(f64, Vec<f64>)> {
    let n = a.len();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for _ in 0..100 {
        let off: f64 = (0..n)
            .map(|i| (0..i).map(|j| a[i][j].powi(2)).sum::<f64>())
            .sum();
        let all: f64 = (0..n).map(|i| a[i][i].powi(2)).sum();
        if off <= 1e-30 * all {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut a {
                    let (x, y) = (row[p], row[q]);
                    (row[p], row[q]) = (c * x - s * y, s * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    (a[p][k], a[q][k]) = (c * x - s * y, s * x + c * y);
                    let (x, y) = (v[p][k], v[q][k]);
                    (v[p][k], v[q][k]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    let mut out: Vec<_> = v
        .into_iter()
        .enumerate()
        .map(|(k, v)| (a[k][k], v))
        .collect();
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// Solve a linear system for several right-hand sides, with pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let size = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    for k in 0..n {
        let pivot = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[pivot][k].abs() <= 1e-13 * size {
            return None;
        }
        a.swap(k, pivot);
        b.iter_mut().for_each(|b| b.swap(k, pivot));
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b.iter_mut().for_each(|b| b[i] -= f * b[k]);
        }
    }
    for b in &mut b {
        for k in (0..n).rev() {
            let known: f64 = (k + 1..n).map(|j| a[k][j] * b[j]).sum();
            b[k] = (b[k] - known) / a[k][k];
        }
    }
    Some(b)
}

impl Pod {
    /// Learn from the training samples of a data set: the last entry of each series. As many
    /// shapes are kept as hold all but the share `lost` of the variance.
    pub fn train(set: &Manifest, dir: &Path, lost: f64) -> Result<Self, ModelError> {
        let names: Vec<String> = set.recipe.vary.keys().cloned().collect();
        let mut samples = Vec::new();
        let mut size = None;
        for (k, sample) in set.samples.iter().enumerate() {
            if sample.split != Split::Train {
                continue;
            }
            if !sample.converged {
                return invalid(format!(
                    "sample {k} did not become steady; the model is for steady flows"
                ));
            }
            let (u, p) = (
                set.array(dir, k, "velocity")?,
                set.array(dir, k, "pressure")?,
            );
            let fits = matches!(u.shape(), [cells @ .., 3] if cells == p.shape());
            if !fits || u.is_empty() || p.len() != u.len() || size.is_some_and(|s| s != *u.shape())
            {
                return invalid("the samples have different grids or no entries");
            }
            size = Some(u.shape().to_vec());
            let value = |n: &String| sample.parameters.get(n).copied();
            let values: Option<Vec<f64>> = names.iter().map(value).collect();
            let Some(values) = values else {
                return invalid(format!("sample {k} has other parameters than the recipe"));
            };
            let velocity = u.read(u.len() - 1)?;
            let (velocity, _) = velocity.as_chunks::<3>();
            let flow = Flow {
                velocity: velocity.to_vec(),
                pressure: p.read(p.len() - 1)?,
            };
            samples.push((values, flow));
        }
        let log = |n: &String| set.recipe.vary[n].scale == olb_data::Scale::Log;
        let log = names.iter().map(log).collect();
        let Some(&[nx, ny, nz, 3]) = size.as_deref() else {
            return invalid("the data set has no samples to learn from");
        };
        let unit = |path: &str| olb_data::parameter(&set.case, path);
        let velocity = unit("physics.velocity")?;
        let density = unit("physics.density").unwrap_or(1.0);
        let spec = |ranges: Vec<[f64; 2]>| ModelSpec {
            kind: "pod",
            parameters: names.iter().cloned().zip(ranges).collect(),
            size: [nx, ny, nz],
            case: set.case.clone(),
        };
        Self::fit(&samples, log, lost, density * velocity, spec)
    }

    fn fit(
        samples: &[(Vec<f64>, Flow)],
        log: Vec<bool>,
        lost: f64,
        pressure_unit: f64,
        spec: impl Fn(Vec<[f64; 2]>) -> ModelSpec,
    ) -> Result<Self, ModelError> {
        let (n, d) = (samples.len(), log.len());
        if n < d + 1 || d == 0 {
            return invalid("needs a parameter, and more samples than parameters");
        }
        let range = |k: usize| {
            let values = samples.iter().map(|(p, _)| p[k]);
            let low = values.clone().fold(f64::INFINITY, f64::min);
            [low, values.fold(f64::NEG_INFINITY, f64::max)]
        };
        let ranges: Vec<[f64; 2]> = (0..d).map(range).collect();
        let mut model = Self {
            spec: spec(ranges),
            log,
            points: Vec::new(),
            mean: Vec::new(),
            shapes: Vec::new(),
            weights: Vec::new(),
            pressure_unit,
        };
        model.points = samples.iter().map(|(p, _)| model.scaled(p)).collect();
        let flat = |f: &Flow| -> Vec<f64> {
            let p = f.pressure.iter().map(|p| p / pressure_unit);
            f.velocity.iter().flatten().copied().chain(p).collect()
        };
        let mut snapshots: Vec<Vec<f64>> = samples.iter().map(|(_, f)| flat(f)).collect();
        let length = snapshots[0].len();
        model.mean = (0..length)
            .map(|i| snapshots.iter().map(|s| s[i]).sum::<f64>() / n as f64)
            .collect();
        for s in &mut snapshots {
            s.iter_mut().zip(&model.mean).for_each(|(s, m)| *s -= m);
        }
        let product = |i: usize| (0..n).map(|j| dot(&snapshots[i], &snapshots[j])).collect();
        let modes = eigen((0..n).map(product).collect());
        let total: f64 = modes.iter().map(|m| m.0.max(0.0)).sum();
        let mut rest = total;
        let mut strengths = Vec::new();
        for (value, vector) in &modes {
            // what is left is not asked for, or rounding
            if rest <= lost.max(1e-14) * total || *value <= 0.0 {
                break;
            }
            rest -= value;
            let mut shape = vec![0.0; length];
            for (w, s) in vector.iter().zip(&snapshots) {
                let w = w / value.sqrt();
                shape.iter_mut().zip(s).for_each(|(a, s)| *a += w * s);
            }
            strengths.push(
                snapshots
                    .iter()
                    .map(|s| dot(s, &shape))
                    .collect::<Vec<f64>>(),
            );
            model.shapes.extend(shape);
        }
        // every shape: values at the samples, and weights without a linear part
        let m = n + d + 1;
        let mut a = vec![vec![0.0; m]; m];
        for i in 0..n {
            for j in 0..n {
                a[i][j] = cube(&model.points[i], &model.points[j]);
            }
            for (k, v) in std::iter::once(1.0)
                .chain(model.points[i].iter().copied())
                .enumerate()
            {
                a[i][n + k] = v;
                a[n + k][i] = v;
            }
        }
        for s in &mut strengths {
            s.resize(m, 0.0);
        }
        let weights = solve(a, strengths);
        model.weights = weights.ok_or_else(|| {
            ModelError::Invalid("two samples are the same, or all lie on a line".into())
        })?;
        Ok(model)
    }

    /// Parameters between 0 and 1 over the range of the training.
    fn scaled(&self, parameters: &[f64]) -> Vec<f64> {
        let of = |k: usize| {
            let f = |v: f64| if self.log[k] { v.ln() } else { v };
            let [low, high] = self.spec.parameters[k].1.map(f);
            (f(parameters[k]) - low) / (high - low).max(f64::MIN_POSITIVE)
        };
        (0..self.log.len()).map(of).collect()
    }

    /// Number of shapes.
    pub fn shapes(&self) -> usize {
        self.weights.len()
    }

    /// As arrays for a file.
    pub fn to_tensors(&self) -> Tensors {
        let mut t = Tensors::default();
        let names: Vec<&str> = self.spec.parameters.iter().map(|p| &*p.0).collect();
        t.meta.insert("kind".into(), "olb-pod".into());
        t.meta.insert("parameters".into(), names.join("\n"));
        t.meta.insert("case".into(), self.spec.case.clone());
        let (n, d) = (self.points.len(), self.log.len());
        let mut put = |name: &str, shape: Vec<usize>, data: Vec<f64>| {
            t.arrays.insert(name.into(), (shape, data));
        };
        let ranges = self.spec.parameters.iter().flat_map(|p| p.1).collect();
        put("ranges", vec![d, 2], ranges);
        let log = self.log.iter().map(|&l| f64::from(u8::from(l))).collect();
        put("log", vec![d], log);
        put("size", vec![3], self.spec.size.map(|n| n as f64).to_vec());
        put("points", vec![n, d], self.points.concat());
        put("mean", vec![self.mean.len()], self.mean.clone());
        put(
            "shapes",
            vec![self.shapes(), self.mean.len()],
            self.shapes.clone(),
        );
        put(
            "weights",
            vec![self.shapes(), n + d + 1],
            self.weights.concat(),
        );
        put("pressure_unit", vec![1], vec![self.pressure_unit]);
        t
    }

    /// From the arrays of a file.
    pub fn from_tensors(t: &Tensors) -> Result<Self, ModelError> {
        if t.text("kind")? != "olb-pod" {
            return Err(ModelError::Format("another kind of model".into()));
        }
        let names: Vec<String> = t.text("parameters")?.split('\n').map(Into::into).collect();
        let d = names.len();
        let (_, ranges) = t.array("ranges", 2)?;
        let (_, log) = t.array("log", 1)?;
        let (_, size) = t.array("size", 1)?;
        let (points_shape, points) = t.array("points", 2)?;
        let (_, mean) = t.array("mean", 1)?;
        let (shapes_shape, shapes) = t.array("shapes", 2)?;
        let (weights_shape, weights) = t.array("weights", 2)?;
        let (_, unit) = t.array("pressure_unit", 1)?;
        let (n, modes) = (points_shape[0], shapes_shape[0]);
        let size: Vec<usize> = size.iter().map(|&v| v as usize).collect();
        let cells = size.iter().try_fold(4usize, |n, &m| n.checked_mul(m));
        let fits = ranges.len() == 2 * d
            && log.len() == d
            && size.len() == 3
            && cells == Some(mean.len())
            && !mean.is_empty()
            && points_shape[1] == d
            && shapes_shape[1] == mean.len()
            && *weights_shape == [modes, n + d + 1]
            && unit.len() == 1;
        if !fits {
            return Err(ModelError::Format(
                "the arrays do not fit each other".into(),
            ));
        }
        let ranges = ranges.as_chunks::<2>().0.iter().copied();
        Ok(Self {
            spec: ModelSpec {
                kind: "pod",
                parameters: names.into_iter().zip(ranges).collect(),
                size: [size[0], size[1], size[2]],
                case: t.text("case")?.into(),
            },
            log: log.iter().map(|&l| l != 0.0).collect(),
            points: points.chunks(d).map(<[f64]>::to_vec).collect(),
            mean: mean.to_vec(),
            shapes: shapes.to_vec(),
            weights: weights.chunks(n + d + 1).map(<[f64]>::to_vec).collect(),
            pressure_unit: unit[0],
        })
    }
}

/// Cube of the distance.
fn cube(a: &[f64], b: &[f64]) -> f64 {
    let square: f64 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
    square * square.sqrt()
}

impl FieldModel for Pod {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn predict(&mut self, parameters: &[f64]) -> Result<Prediction, ModelError> {
        if parameters.len() != self.log.len() || parameters.iter().any(|v| !v.is_finite()) {
            return invalid(format!("the model takes {} numbers", self.log.len()));
        }
        let x = self.scaled(parameters);
        if x.iter().any(|v| !v.is_finite()) {
            return invalid("a parameter with a logarithmic range must be positive");
        }
        let basis: Vec<f64> = (self.points.iter().map(|p| cube(p, &x)))
            .chain(std::iter::once(1.0))
            .chain(x.iter().copied())
            .collect();
        let mut state = self.mean.clone();
        for (w, shape) in self.weights.iter().zip(self.shapes.chunks(self.mean.len())) {
            let strength = dot(w, &basis);
            state
                .iter_mut()
                .zip(shape)
                .for_each(|(s, v)| *s += strength * v);
        }
        let (velocity, pressure) = state.split_at(self.mean.len() / 4 * 3);
        let outside = |(k, (_, [low, high])): &(usize, &(String, [f64; 2]))| {
            let slack = 1e-9 * (high - low);
            !(low - slack..=high + slack).contains(&parameters[*k])
        };
        let named = self.spec.parameters.iter().enumerate().filter(outside);
        Ok(Prediction {
            flow: Flow {
                velocity: velocity.as_chunks::<3>().0.to_vec(),
                pressure: pressure.iter().map(|p| p * self.pressure_unit).collect(),
            },
            outside: named.map(|(_, (name, _))| name.clone()).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A family of flows with two shapes: strengths that are smooth in two parameters.
    fn family(a: f64, b: f64) -> Flow {
        let cell = |i: usize| {
            let x = i as f64 / 50.0;
            let s = [1.0 + a.ln() * x, a * b * x.sin(), 0.0];
            (s, a * x * x)
        };
        let (velocity, pressure) = (0..50).map(cell).unzip();
        Flow { velocity, pressure }
    }

    fn model() -> Pod {
        let mut samples = Vec::new();
        for i in 0..5 {
            for j in 0..5 {
                let (a, b) = (2f64.powi(i), f64::from(j) / 4.0);
                samples.push((vec![a, b], family(a, b)));
            }
        }
        let names = ["a", "b"].map(String::from);
        let spec = |r: Vec<[f64; 2]>| ModelSpec {
            kind: "pod",
            parameters: names.iter().cloned().zip(r).collect(),
            size: [50, 1, 1],
            case: String::new(),
        };
        Pod::fit(&samples, vec![true, false], 1e-10, 1.0, spec).unwrap()
    }

    #[test]
    fn few_shapes_carry_a_smooth_family() {
        let mut m = model();
        assert!((2..=3).contains(&m.shapes()), "{}", m.shapes());
        let error = |m: &mut Pod, a: f64, b: f64| {
            let (got, want) = (m.predict(&[a, b]).unwrap().flow, family(a, b));
            let pairs = got
                .velocity
                .iter()
                .flatten()
                .zip(want.velocity.iter().flatten());
            pairs.map(|(g, w)| (g - w).abs()).fold(0.0, f64::max)
        };
        assert!(error(&mut m, 4.0, 0.25) < 1e-3);
        assert!(error(&mut m, 5.7, 0.6) < 0.1);
        assert!(m.predict(&[4.0, 0.5]).unwrap().outside.is_empty());
        assert_eq!(m.predict(&[40.0, 0.5]).unwrap().outside, ["a"]);
        assert!(m.predict(&[4.0]).is_err() && m.predict(&[-1.0, 0.5]).is_err());
    }

    #[test]
    fn a_file_keeps_the_model() {
        let m = model();
        let t = Tensors::from_bytes(&m.to_tensors().to_bytes()).unwrap();
        assert_eq!(Pod::from_tensors(&t).unwrap(), m);
        for name in t.arrays.keys() {
            let mut broken = t.clone();
            broken.arrays.get_mut(name).unwrap().0.push(1);
            assert!(Pod::from_tensors(&broken).is_err(), "{name}");
        }
    }

    #[test]
    fn eigenvectors() {
        let a = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 0.0],
            vec![0.0, 0.0, 5.0],
        ];
        let e = eigen(a);
        let values: Vec<f64> = e.iter().map(|e| e.0).collect();
        assert!(
            values
                .iter()
                .zip([5.0, 3.0, 1.0])
                .all(|(a, b)| (a - b).abs() < 1e-14)
        );
        assert!((e[1].1[0] - e[1].1[1]).abs() < 1e-14 && e[1].1[2] == 0.0);
    }
}
