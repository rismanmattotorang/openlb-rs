// SPDX-License-Identifier: GPL-3.0-or-later
//! Reads the Zarr arrays that `olb_io::ZarrSeries` writes.

use crate::{DataError, invalid};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// A time series on disk. The last axis is the fastest.
#[derive(Clone, Debug)]
pub struct Array {
    dir: PathBuf,
    entries: usize,
    shape: Vec<usize>,
    chunk: Vec<usize>,
    bytes: usize,
}

fn sizes(v: &Value) -> Option<Vec<usize>> {
    let one = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
    v.as_array()?.iter().map(one).collect()
}

impl Array {
    /// Open an array, for example `velocity` in the group of a run.
    pub fn open(dir: &Path) -> Result<Self, DataError> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("zarr.json"))?)?;
        let bytes = match meta["data_type"].as_str() {
            Some("float32") => 4,
            Some("float64") => 8,
            _ => return invalid(format!("{}: not an array of floats", dir.display())),
        };
        let shape = sizes(&meta["shape"]);
        let chunk = sizes(&meta["chunk_grid"]["configuration"]["chunk_shape"]);
        let codecs = meta["codecs"].as_array().map(Vec::len);
        let (Some(shape), Some(chunk)) = (shape, chunk) else {
            return invalid(format!("{}: incomplete metadata", dir.display()));
        };
        let whole = shape.len() == chunk.len() && !chunk.contains(&0) && chunk.first() == Some(&1);
        // no array may claim more than a disk can hold
        let count = |v: &[usize]| v.iter().try_fold(8usize, |n, &m| n.checked_mul(m));
        if !whole || codecs != Some(1) || count(&shape).is_none() || count(&chunk).is_none() {
            return invalid(format!(
                "{}: only uncompressed series with one entry per chunk can be read",
                dir.display()
            ));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            entries: shape[0],
            shape: shape[1..].to_vec(),
            chunk: chunk[1..].to_vec(),
            bytes,
        })
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries
    }
    /// Is there no entry?
    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }
    /// Shape of one entry.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Read one entry.
    pub fn read(&self, entry: usize) -> Result<Vec<f64>, DataError> {
        if entry >= self.entries {
            return invalid(format!("{} has no entry {entry}", self.dir.display()));
        }
        let pairs = || self.shape.iter().zip(&self.chunk);
        let grid: Vec<usize> = pairs().map(|(n, c)| n.div_ceil(*c)).collect();
        let size: usize = self.chunk.iter().product();
        let file = |k: usize| {
            let at = unravel(k, &grid);
            let mut path = self.dir.join("c").join(entry.to_string());
            path.extend(at.iter().map(usize::to_string));
            (at, path)
        };
        let files = grid.iter().product();
        // the files prove the size before any memory is reserved for it
        for k in 0..files {
            let (_, path) = file(k);
            if std::fs::metadata(&path)?.len() != (size * self.bytes) as u64 {
                return invalid(format!("{}: wrong size", path.display()));
            }
        }
        let mut out = vec![0.0; self.shape.iter().product()];
        for k in 0..files {
            let (at, path) = file(k);
            let data = std::fs::read(&path)?;
            if data.len() != size * self.bytes {
                return invalid(format!("{}: wrong size", path.display()));
            }
            for (j, b) in data.chunks_exact(self.bytes).enumerate() {
                let inside = unravel(j, &self.chunk);
                let mut index = 0;
                let mut there = true;
                for d in 0..self.shape.len() {
                    let r = at[d] * self.chunk[d] + inside[d];
                    // the end of the last chunk of an axis is filling
                    there &= r < self.shape[d];
                    index = index * self.shape[d] + r;
                }
                if there {
                    out[index] = match *b {
                        [a, b, c, d] => f64::from(f32::from_le_bytes([a, b, c, d])),
                        [a, b, c, d, e, f, g, h] => f64::from_le_bytes([a, b, c, d, e, f, g, h]),
                        _ => 0.0,
                    };
                }
            }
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
