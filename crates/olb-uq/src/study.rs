// SPDX-License-Identifier: GPL-3.0-or-later
//! A case with uncertain inputs.

use crate::{Chaos, Input, UqError};
use olb_case::{Case, CaseError, Options, Report};

/// What cannot be done.
#[derive(Debug, thiserror::Error)]
pub enum StudyError {
    /// The case cannot be read or run.
    #[error(transparent)]
    Case(#[from] CaseError),
    /// The plan of the study is not sound.
    #[error(transparent)]
    Plan(#[from] UqError),
    /// The text is no TOML.
    #[error("{0}")]
    Text(#[from] toml::de::Error),
    /// The changed case cannot be written.
    #[error("{0}")]
    Write(#[from] toml::ser::Error),
    /// The case has no section `[uncertainty]`.
    #[error("the case names no uncertain inputs: add a section [uncertainty]")]
    Nothing,
    /// An input names no number of the case.
    #[error("uncertainty: {0} is no number in the case file")]
    Key(String),
    /// An input needs one distribution.
    #[error("uncertainty: {0} needs either uniform = [low, high] or normal = [mean, deviation]")]
    Distribution(String),
    /// The runs measure different things, or nothing.
    #[error("uncertainty: the runs give no numbers to compare, or not the same ones")]
    Outputs,
}

/// A measured number of the case over the uncertain inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    /// What it is.
    pub name: String,
    /// Mean.
    pub mean: f64,
    /// Standard deviation.
    pub deviation: f64,
    /// For every input the share of the variance that would remain if all others were known.
    pub sensitivity: Vec<f64>,
}

/// The result of a study.
#[derive(Clone, Debug, PartialEq)]
pub struct Study {
    /// Keys of the inputs.
    pub inputs: Vec<String>,
    /// Values of the inputs in every run.
    pub samples: Vec<Vec<f64>>,
    /// What the runs measured.
    pub outputs: Vec<Output>,
}

/// The place of a number in a table.
fn place<'a>(table: &'a mut toml::Table, key: &str) -> Option<&'a mut toml::Value> {
    let mut parts = key.split('.');
    let mut at = table.get_mut(parts.next()?)?;
    for part in parts {
        at = match at {
            toml::Value::Table(t) => t.get_mut(part)?,
            toml::Value::Array(a) => a.get_mut(part.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    matches!(at, toml::Value::Float(_) | toml::Value::Integer(_)).then_some(at)
}

/// The numbers of a report that a study follows.
fn numbers(r: &Report) -> Vec<(String, f64)> {
    let mut all = Vec::new();
    let mut add = |name: &str, x: f64| all.push((name.to_string(), x));
    if let Some(f) = &r.force {
        add("drag", f.drag);
        add("lift", f.lift);
    }
    if let Some(x) = r.reattachment {
        add("reattachment", x);
    }
    if let Some(p) = &r.particles {
        let count = p.count.max(1) as f64;
        add("deposited", p.deposited as f64 / count);
        for (k, n) in p.escaped.iter().enumerate() {
            add(&format!("escaped_{k}"), *n as f64 / count);
        }
    }
    if let Some(f) = &r.fluids {
        add("second_fluid", f.share);
    }
    for (k, b) in r.bodies.iter().enumerate() {
        for (d, axis) in ["x", "y", "z"].iter().enumerate() {
            add(&format!("body_{k}_{axis}"), b.position[d]);
            add(&format!("body_{k}_velocity_{axis}"), b.velocity[d]);
        }
    }
    all
}

/// Run a case at the points that its section `[uncertainty]` asks for, and fit polynomials of
/// the inputs to what the runs measure: forces, the reattachment length, the fate of
/// particles, the share of a second fluid, places and velocities of bodies. `progress` hears
/// the number of every finished run and of all runs.
///
/// The case comes as text and therefore cannot name geometry files.
pub fn study(
    text: &str,
    options: &Options,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Study, StudyError> {
    let case = Case::from_toml(text)?;
    let plan = case.uncertainty().ok_or(StudyError::Nothing)?;
    let mut inputs = Vec::new();
    for i in &plan.input {
        inputs.push(match (i.uniform, i.normal) {
            (Some([low, high]), None) => Input::Uniform { low, high },
            (None, Some([mean, deviation])) => Input::Normal { mean, deviation },
            _ => return Err(StudyError::Distribution(i.key.clone())),
        });
    }
    let chaos = Chaos::new(&inputs, plan.order, plan.points)?;
    let table: toml::Table = text.parse()?;
    let samples = chaos.samples();
    let (mut names, mut results) = (Vec::new(), Vec::new());
    for (k, sample) in samples.iter().enumerate() {
        let mut table = table.clone();
        for (i, value) in plan.input.iter().zip(sample) {
            let at = place(&mut table, &i.key).ok_or_else(|| StudyError::Key(i.key.clone()))?;
            *at = toml::Value::Float(*value);
        }
        let case = Case::from_toml(&toml::to_string(&table)?)?;
        let report = case.run(options, &mut |_| {})?;
        let (found, values): (Vec<_>, Vec<_>) = numbers(&report).into_iter().unzip();
        if k == 0 {
            names = found;
        } else if names != found {
            return Err(StudyError::Outputs);
        }
        results.push(values);
        progress(k + 1, samples.len());
    }
    if names.is_empty() {
        return Err(StudyError::Outputs);
    }
    let fit = chaos.fit(&results)?;
    let (mean, deviation) = (fit.mean(), fit.deviation());
    let shares: Vec<Vec<f64>> = (0..inputs.len()).map(|i| fit.sensitivity(i)).collect();
    let outputs = names.into_iter().enumerate().map(|(k, name)| Output {
        name,
        mean: mean[k],
        deviation: deviation[k],
        sensitivity: shares.iter().map(|s| s[k]).collect(),
    });
    Ok(Study {
        inputs: plan.input.iter().map(|i| i.key.clone()).collect(),
        samples,
        outputs: outputs.collect(),
    })
}
