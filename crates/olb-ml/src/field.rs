// SPDX-License-Identifier: GPL-3.0-or-later
//! What a field model takes and gives.

use crate::ModelError;
use olb_case::Flow;

/// Describes a model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    /// Kind of the model, for example `pod`.
    pub kind: &'static str,
    /// The parameters it takes, by their place in the case file, with the range that it was
    /// trained on.
    pub parameters: Vec<(String, [f64; 2])>,
    /// Cells of the grid that it predicts.
    pub size: [usize; 3],
    /// Text of the case that it was trained on.
    pub case: String,
}

/// A predicted flow.
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    /// Velocity in m/s and pressure in Pa on the grid of the case.
    pub flow: Flow,
    /// Names of the parameters that are outside the range of the training.
    pub outside: Vec<String>,
}

/// Predicts a flow. An implementation may run anywhere: here, or in another process.
pub trait FieldModel: Send {
    /// What the model takes and gives.
    fn spec(&self) -> &ModelSpec;
    /// Predict the flow for values of all parameters of the specification, in its order.
    fn predict(&mut self, parameters: &[f64]) -> Result<Prediction, ModelError>;

    /// Predict the flow of a case file. It may differ from the case of the training only in
    /// the parameters of the model, else the answer has no meaning.
    fn predict_case(&mut self, case: &str) -> Result<Prediction, ModelError> {
        let spec = self.spec();
        let mut values = std::collections::BTreeMap::new();
        for (path, _) in &spec.parameters {
            values.insert(path.clone(), olb_data::parameter(case, path)?);
        }
        let expected = olb_data::with_parameters(&spec.case, &values)?;
        if !same_physics(&expected, case)? {
            return crate::invalid(
                "the case differs from that of the training in more than the parameters of the model",
            );
        }
        let order: Vec<f64> = (spec.parameters.iter()).map(|(p, _)| values[p]).collect();
        self.predict(&order)
    }
}

/// Do two cases describe the same flow? Texts for people and the length of the run may
/// differ.
fn same_physics(a: &str, b: &str) -> Result<bool, ModelError> {
    let read = |text: &str| -> Result<toml::Value, olb_data::DataError> {
        let mut t: toml::Table = toml::from_str(text)?;
        for key in ["name", "description", "run", "reference"] {
            t.remove(key);
        }
        let mut all = toml::Value::Table(t);
        whole_to_real(&mut all);
        Ok(all)
    };
    Ok(read(a)? == read(b)?)
}

/// `1` and `1.0` are the same number.
fn whole_to_real(v: &mut toml::Value) {
    use toml::Value;
    match v {
        Value::Integer(n) => *v = Value::Float(*n as f64),
        Value::Array(a) => a.iter_mut().for_each(whole_to_real),
        Value::Table(t) => t.iter_mut().for_each(|(_, v)| whole_to_real(v)),
        _ => {}
    }
}
