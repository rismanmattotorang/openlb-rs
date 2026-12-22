// SPDX-License-Identifier: GPL-3.0-or-later
//! Files in the safetensors format: a length, a JSON header and the numbers. It cannot carry
//! code. <https://github.com/huggingface/safetensors>

use crate::ModelError;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// Named arrays and texts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensors {
    /// Texts, for example the kind of the model.
    pub meta: BTreeMap<String, String>,
    /// Shape and numbers of every array.
    pub arrays: BTreeMap<String, (Vec<usize>, Vec<f64>)>,
}

fn bad<T>(what: &str) -> Result<T, ModelError> {
    Err(ModelError::Format(what.into()))
}

/// Largest header that is read; the format itself allows 100 MB.
const HEADER: usize = 1 << 24;

impl Tensors {
    /// The file as bytes. All numbers are written with 64 bits.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut header = Map::new();
        if !self.meta.is_empty() {
            header.insert("__metadata__".into(), json!(self.meta));
        }
        let mut at = 0;
        for (name, (shape, data)) in &self.arrays {
            let end = at + 8 * data.len();
            let entry = json!({ "dtype": "F64", "shape": shape, "data_offsets": [at, end] });
            header.insert(name.clone(), entry);
            at = end;
        }
        let mut text = Value::Object(header).to_string().into_bytes();
        // the numbers start at a multiple of eight
        text.resize(text.len().next_multiple_of(8), b' ');
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend(text);
        for (_, data) in self.arrays.values() {
            data.iter().for_each(|v| out.extend(v.to_le_bytes()));
        }
        out
    }

    /// Read arrays of 32 or 64 bit floats.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let Some((length, rest)) = bytes.split_first_chunk::<8>() else {
            return bad("too short");
        };
        let length = usize::try_from(u64::from_le_bytes(*length)).unwrap_or(usize::MAX);
        if length > HEADER || length > rest.len() {
            return bad("the header is longer than the file");
        }
        let (text, data) = rest.split_at(length);
        let Ok(Value::Object(header)) = serde_json::from_slice(text) else {
            return bad("the header is not a JSON object");
        };
        let mut out = Self::default();
        for (name, entry) in header {
            if name == "__metadata__" {
                for (k, v) in entry.as_object().into_iter().flatten() {
                    if let Some(v) = v.as_str() {
                        out.meta.insert(k.clone(), v.into());
                    }
                }
                continue;
            }
            let sizes = |v: &Value| -> Option<Vec<usize>> {
                let one = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
                v.as_array()?.iter().map(one).collect()
            };
            let (Some(shape), Some(range)) =
                (sizes(&entry["shape"]), sizes(&entry["data_offsets"]))
            else {
                return bad("an array without a shape or a place");
            };
            let part = match range[..] {
                [from, to] => data.get(from..to),
                _ => None,
            };
            let count = shape.iter().try_fold(1usize, |n, &m| n.checked_mul(m));
            let numbers: Vec<f64> = match (part, entry["dtype"].as_str()) {
                (Some(b), Some("F64")) if b.len() % 8 == 0 => {
                    let (words, _) = b.as_chunks::<8>();
                    words.iter().map(|b| f64::from_le_bytes(*b)).collect()
                }
                (Some(b), Some("F32")) if b.len() % 4 == 0 => {
                    let (words, _) = b.as_chunks::<4>();
                    words
                        .iter()
                        .map(|b| f64::from(f32::from_le_bytes(*b)))
                        .collect()
                }
                _ => return bad("an array that is not of floats or not in the file"),
            };
            if count != Some(numbers.len()) {
                return bad("the shape of an array does not fit its data");
            }
            out.arrays.insert(name, (shape, numbers));
        }
        Ok(out)
    }

    /// Write a file.
    pub fn save(&self, path: &Path) -> Result<(), ModelError> {
        Ok(std::fs::write(path, self.to_bytes())?)
    }
    /// Read a file.
    pub fn load(path: &Path) -> Result<Self, ModelError> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// An array that must exist and have this number of dimensions.
    pub(crate) fn array(&self, name: &str, dim: usize) -> Result<(&[usize], &[f64]), ModelError> {
        match self.arrays.get(name) {
            Some((shape, data)) if shape.len() == dim => Ok((shape, data)),
            _ => bad(&format!("no array {name} with {dim} dimensions")),
        }
    }
    pub(crate) fn text(&self, name: &str) -> Result<&str, ModelError> {
        let text = self.meta.get(name).map(String::as_str);
        text.ok_or_else(|| ModelError::Format(format!("no text {name}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_and_back() {
        let mut t = Tensors::default();
        t.meta.insert("kind".into(), "test \"quoted\"".into());
        t.arrays
            .insert("a".into(), (vec![2, 3], (0..6).map(f64::from).collect()));
        t.arrays.insert("empty".into(), (vec![0], vec![]));
        let bytes = t.to_bytes();
        assert_eq!(Tensors::from_bytes(&bytes).unwrap(), t);
        // no cut and no changed length may panic or allocate without bounds
        for n in 0..bytes.len() {
            assert!(Tensors::from_bytes(&bytes[..n]).is_err(), "{n}");
        }
        let mut long = bytes.clone();
        long[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Tensors::from_bytes(&long).is_err());
    }

    /// As another program writes it.
    #[test]
    fn a_foreign_file() {
        let header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend(header);
        b.extend([1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()));
        let t = Tensors::from_bytes(&b).unwrap();
        assert_eq!(t.arrays["w"], (vec![2], vec![1.5, -2.0]));
    }
}
