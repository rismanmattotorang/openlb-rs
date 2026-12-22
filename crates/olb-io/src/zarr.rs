// SPDX-License-Identifier: GPL-3.0-or-later
//! Arrays in the Zarr format, version 3: a directory with JSON metadata and one file per
//! chunk. Data sets for learning and long time series use it, because Python, Julia and web
//! viewers read it piece by piece.
//!
//! Only the uncompressed core of the format is written: the `bytes` codec, a regular chunk
//! grid and the default names of chunks. <https://zarr-specs.readthedocs.io/en/latest/v3/core/>

use olb_core::Float;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

fn json(v: &[usize]) -> String {
    let v: Vec<String> = v.iter().map(usize::to_string).collect();
    format!("[{}]", v.join(", "))
}

/// Names end up in paths and in JSON.
fn check_name(name: &str) -> io::Result<()> {
    let ok = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    if name.is_empty() || !name.chars().all(ok) {
        return Err(invalid(
            "names of arrays and axes: letters, digits, '-' and '_' only",
        ));
    }
    Ok(())
}

/// Create a group: a directory for arrays. `attributes` is a JSON object, for example the
/// provenance of the data.
pub fn zarr_group(dir: &Path, attributes: &str) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let text = format!(
        "{{\n  \"zarr_format\": 3,\n  \"node_type\": \"group\",\n  \"attributes\": {attributes}\n}}\n"
    );
    fs::write(dir.join("zarr.json"), text)
}

/// An array whose first axis grows, one entry per call: a time series of fields. Without
/// further axes it is a list of numbers.
#[derive(Debug)]
pub struct ZarrSeries {
    dir: PathBuf,
    name: String,
    axes: Vec<String>,
    /// Shape of one entry.
    shape: Vec<usize>,
    chunk: Vec<usize>,
    unit: String,
    entries: usize,
}

impl ZarrSeries {
    /// Create an array in a group. `axes` names the axes of an entry, slowest first; an
    /// entry is stored in chunks of at most `edge` along each of them.
    pub fn create(
        group: &Path,
        name: &str,
        axes: &[&str],
        shape: &[usize],
        edge: usize,
        unit: &str,
    ) -> io::Result<Self> {
        check_name(name)?;
        axes.iter().try_for_each(|a| check_name(a))?;
        if axes.len() != shape.len() || shape.contains(&0) || edge == 0 {
            return Err(invalid("every axis needs a name and a length"));
        }
        if unit.contains(['"', '\\']) || unit.contains(char::is_control) {
            return Err(invalid(
                "the unit contains characters that JSON would have to escape",
            ));
        }
        let dir = group.join(name);
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            name: name.to_string(),
            axes: axes.iter().map(|a| a.to_string()).collect(),
            shape: shape.to_vec(),
            chunk: shape.iter().map(|&n| n.min(edge)).collect(),
            unit: unit.to_string(),
            entries: 0,
        })
    }

    /// Append one entry, the last axis fastest.
    pub fn push<R: Float>(&mut self, values: &[R]) -> io::Result<()> {
        if values.len() != self.shape.iter().product::<usize>() {
            return Err(invalid("the entry does not have the shape of the array"));
        }
        let grid: Vec<usize> = (self.shape.iter().zip(&self.chunk))
            .map(|(n, c)| n.div_ceil(*c))
            .collect();
        for k in 0..grid.iter().product() {
            let at = unravel(k, &grid);
            let mut bytes = Vec::new();
            for j in 0..self.chunk.iter().product() {
                let inside = unravel(j, &self.chunk);
                let mut index = Some(0);
                for d in 0..self.shape.len() {
                    let r = at[d] * self.chunk[d] + inside[d];
                    // a chunk at the end of an axis is full size; the rest is never read
                    index = index
                        .filter(|_| r < self.shape[d])
                        .map(|i: usize| i * self.shape[d] + r);
                }
                index.map_or(R::zero(), |i| values[i]).write_le(&mut bytes);
            }
            let mut path = self.dir.join("c").join(self.entries.to_string());
            path.extend(at.iter().map(usize::to_string));
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, bytes)?;
        }
        self.entries += 1;
        // last: a reader that looks earlier sees the shorter array
        self.describe::<R>()
    }

    fn describe<R: Float>(&self) -> io::Result<()> {
        let kind = if R::BYTES == 4 { "float32" } else { "float64" };
        let shape = [&[self.entries], &self.shape[..]].concat();
        let chunk = [&[1], &self.chunk[..]].concat();
        let names = std::iter::once("time").chain(self.axes.iter().map(String::as_str));
        let axes: Vec<String> = names.map(|a| format!("\"{a}\"")).collect();
        let text = format!(
            r#"{{
  "zarr_format": 3,
  "node_type": "array",
  "shape": {},
  "data_type": "{kind}",
  "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": {}}}}},
  "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
  "fill_value": 0,
  "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
  "attributes": {{"units": "{}"}},
  "dimension_names": [{}]
}}
"#,
            json(&shape),
            json(&chunk),
            self.unit,
            axes.join(", ")
        );
        let new = self.dir.join("zarr.json.new");
        fs::write(&new, text)?;
        fs::rename(new, self.dir.join("zarr.json"))
    }

    /// Read an entry back.
    pub fn read<R: Float>(&self, entry: usize) -> io::Result<Vec<R>> {
        if entry >= self.entries {
            return Err(invalid(&format!("{} has no entry {entry}", self.name)));
        }
        let mut out = vec![R::zero(); self.shape.iter().product()];
        let mut chunks = std::collections::HashMap::new();
        for (i, v) in out.iter_mut().enumerate() {
            let r = unravel(i, &self.shape);
            let key: Vec<usize> = r.iter().zip(&self.chunk).map(|(r, c)| r / c).collect();
            if !chunks.contains_key(&key) {
                let mut path = self.dir.join("c").join(entry.to_string());
                path.extend(key.iter().map(usize::to_string));
                chunks.insert(key.clone(), fs::read(path)?);
            }
            let inside = r.iter().zip(&self.chunk).fold(0, |i, (r, c)| i * c + r % c);
            let bytes = chunks[&key].get(inside * R::BYTES..(inside + 1) * R::BYTES);
            *v = (bytes.and_then(R::read_le)).ok_or_else(|| invalid("a chunk is too short"))?;
        }
        Ok(out)
    }
}

fn unravel(mut k: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for d in (0..shape.len()).rev() {
        out[d] = k % shape[d];
        k /= shape[d];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_series_survives_the_disk() {
        let dir = std::env::temp_dir().join(format!("olb-zarr-{}", std::process::id()));
        zarr_group(&dir, r#"{"case": "test"}"#).unwrap();
        let axes = ["component", "z", "y", "x"];
        let mut s = ZarrSeries::create(&dir, "velocity", &axes, &[3, 2, 5, 7], 4, "m/s").unwrap();
        let entry = |t: usize| -> Vec<f32> { (0..210).map(|i| (i + 1000 * t) as f32).collect() };
        for t in 0..3 {
            s.push(&entry(t)).unwrap();
        }
        for t in 0..3 {
            assert_eq!(s.read::<f32>(t).unwrap(), entry(t));
        }
        // one chunk checked by hand: component 1, z 0, y 4, x 4..7 and a filled rest
        let c = fs::read(dir.join("velocity/c/2/0/0/1/1")).unwrap();
        assert_eq!(c.len(), 3 * 2 * 4 * 4 * 4);
        let at = |i: usize| f32::read_le(&c[4 * i..4 * i + 4]).unwrap();
        assert_eq!([at(32), at(34), at(35)], [2070.0 + 28.0 + 4.0, 2104.0, 0.0]);
        let meta = fs::read_to_string(dir.join("velocity/zarr.json")).unwrap();
        assert!(meta.contains("\"shape\": [3, 3, 2, 5, 7]"), "{meta}");
        assert!(meta.contains("\"chunk_shape\": [1, 3, 2, 4, 4]"), "{meta}");

        assert!(s.push(&[0.0f32; 3]).is_err() && s.read::<f32>(3).is_err());
        for bad in ["", "../x", "a b"] {
            assert!(ZarrSeries::create(&dir, bad, &["x"], &[1], 1, "").is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
