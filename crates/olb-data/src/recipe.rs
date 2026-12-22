// SPDX-License-Identifier: GPL-3.0-or-later
//! From a recipe to a data set and back.

use crate::{Array, DataError, invalid};
use olb_case::{Case, CaseError, Options};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use toml::Value;

/// How values spread over a range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    /// Evenly.
    #[default]
    Linear,
    /// Evenly in the logarithm; both ends must be positive.
    Log,
}

/// Values of a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Range {
    /// Smallest value.
    pub from: f64,
    /// Largest value.
    pub to: f64,
    /// Spacing.
    #[serde(default)]
    pub scale: Scale,
}

impl Range {
    /// The value at a share between 0 and 1.
    fn at(&self, share: f64) -> f64 {
        match self.scale {
            Scale::Linear => self.from + share * (self.to - self.from),
            Scale::Log => self.from * (self.to / self.from).powf(share),
        }
    }
}

/// What to simulate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    /// Name of the data set.
    pub name: String,
    /// The case file, relative to the recipe. It must not name other files.
    pub case: PathBuf,
    /// Number of simulations.
    pub samples: usize,
    /// The same seed gives the same samples.
    pub seed: u64,
    /// Share of the samples that is set apart for tests.
    #[serde(default)]
    pub test: f64,
    /// Largest size of the files, GiB.
    #[serde(default = "max_gib")]
    pub max_gib: f64,
    /// Parameters of the case by their place in the file, for example `physics.viscosity`
    /// or `opening.0.velocity.0`.
    pub vary: BTreeMap<String, Range>,
}

fn max_gib() -> f64 {
    10.0
}

/// What a sample is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// For learning.
    Train,
    /// For judging what was learned.
    Test,
}

/// One simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    /// Purpose.
    pub split: Split,
    /// The varied values.
    pub parameters: BTreeMap<String, f64>,
    /// Time steps.
    pub steps: u64,
    /// Did the flow become steady?
    pub converged: bool,
    /// SHA-256 of every file of the arrays, by its path in the directory of the sample.
    pub files: BTreeMap<String, String>,
}

/// Describes a data set. It contains all that is needed to make the set again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Version of openlb-rs that ran the simulations.
    pub version: String,
    /// The recipe.
    pub recipe: Recipe,
    /// Text of the case file.
    pub case: String,
    /// The samples; sample `k` is in the directory `k`.
    pub samples: Vec<Sample>,
}

/// Steele, Lea and Flood, OOPSLA 2014: a generator with 64 bits of state.
struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// In [0, 1).
    fn real(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn shuffled(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            v.swap(k, (self.real() * (k + 1) as f64) as usize);
        }
        v
    }
}

fn place<'a>(root: &'a mut Value, path: &str) -> Option<&'a mut Value> {
    path.split('.').try_fold(root, |v, key| match v {
        Value::Table(t) => t.get_mut(key),
        Value::Array(a) => key.parse::<usize>().ok().and_then(|k| a.get_mut(k)),
        _ => None,
    })
}

/// A number in a case file by its place, for example `physics.viscosity`.
pub fn parameter(case: &str, path: &str) -> Result<f64, DataError> {
    let mut root: Value = toml::from_str(case)?;
    match place(&mut root, path) {
        Some(Value::Float(v)) => Ok(*v),
        Some(Value::Integer(v)) => Ok(*v as f64),
        _ => invalid(format!("{path}: the case has no such number")),
    }
}

/// The text of a case with other values at some places. A value without a fraction stays an
/// integer where the case has one.
pub fn with_parameters(case: &str, values: &BTreeMap<String, f64>) -> Result<String, DataError> {
    let mut root: Value = toml::from_str(case)?;
    for (path, &v) in values {
        match place(&mut root, path) {
            Some(Value::Float(old)) => *old = v,
            Some(Value::Integer(old)) if v.fract() == 0.0 && v.abs() < 1e15 => *old = v as i64,
            Some(old @ Value::Integer(_)) => *old = Value::Float(v),
            _ => return invalid(format!("{path}: the case has no such number")),
        }
    }
    Ok(toml::to_string(&root)?)
}

/// Does a case accept only whole numbers at a place? A `1` in the file may stand for `1.0`.
fn whole_number(case: &str, path: &str, near: f64) -> Result<bool, DataError> {
    // values that make no sense are another matter: only the type counts here
    let reads = |v: f64| -> Result<bool, DataError> {
        let text = with_parameters(case, &BTreeMap::from([(path.to_string(), v)]))?;
        Ok(!matches!(Case::from_toml(&text), Err(CaseError::Syntax(_))))
    };
    Ok(!reads(near.floor() + 0.5)? && reads(near.floor())?)
}

impl Recipe {
    /// Read a recipe file with its case. The result can be generated anywhere.
    pub fn from_file(path: &Path) -> Result<Manifest, DataError> {
        let recipe: Self = toml::from_str(&std::fs::read_to_string(path)?)?;
        // a recipe is data from anywhere: it may name only a file next to it or below
        let normal = |c: Component| matches!(c, Component::Normal(_));
        if !recipe.case.components().all(normal) {
            return invalid("the case must be a relative path below the directory of the recipe");
        }
        let dir = path.parent().unwrap_or(Path::new(""));
        let case = std::fs::read_to_string(dir.join(&recipe.case))?;
        recipe.plan(case)
    }

    /// Choose the samples for a case. Nothing runs yet, so steps and files are empty.
    pub fn plan(self, case: String) -> Result<Manifest, DataError> {
        if !(1..=100_000).contains(&self.samples) || !(0.0..1.0).contains(&self.test) {
            return invalid("samples must be 1 to 100000 and test a share below 1");
        }
        for (path, r) in &self.vary {
            let positive = r.scale == Scale::Linear || r.from > 0.0;
            if !(r.from.is_finite() && r.to.is_finite() && r.from <= r.to && positive) {
                return invalid(format!("{path}: not a range"));
            }
        }
        // a Latin hypercube: each value visits every one of `samples` equal parts once
        let mut random = SplitMix(self.seed);
        let mut columns = BTreeMap::new();
        for (path, range) in &self.vary {
            let parts = random.shuffled(self.samples);
            let value = |k: usize| range.at((k as f64 + random.real()) / self.samples as f64);
            let mut values: Vec<f64> = parts.into_iter().map(value).collect();
            // the manifest records what runs, so whole numbers are rounded here
            if whole_number(&case, path, range.from)? {
                values.iter_mut().for_each(|v| *v = v.round());
            }
            columns.insert(path, values);
        }
        let tests = (self.test * self.samples as f64).round() as usize;
        let rank = random.shuffled(self.samples);
        let samples = (0..self.samples).map(|k| Sample {
            split: if rank[k] < tests {
                Split::Test
            } else {
                Split::Train
            },
            parameters: columns.iter().map(|(p, v)| (p.to_string(), v[k])).collect(),
            steps: 0,
            converged: false,
            files: BTreeMap::new(),
        });
        let manifest = Manifest {
            version: env!("CARGO_PKG_VERSION").into(),
            samples: samples.collect(),
            recipe: self,
            case,
        };
        // all mistakes show before the first run
        let mut bytes = 0.0;
        for k in 0..manifest.samples.len() {
            bytes += manifest
                .sample(k)?
                .check()
                .map_err(|e| DataError::Case(k, e))?
                .output_bytes;
        }
        let gib = bytes / f64::from(1 << 30);
        if gib > manifest.recipe.max_gib {
            return invalid(format!(
                "the data set needs up to {gib:.1} GiB, more than max_gib = {}",
                manifest.recipe.max_gib
            ));
        }
        Ok(manifest)
    }
}

const FILE: &str = "manifest.json";

impl Manifest {
    /// Text of the case of a sample. It always writes a series.
    pub fn case_text(&self, k: usize) -> Result<String, DataError> {
        let sample = self.samples.get(k);
        let sample = sample.ok_or_else(|| DataError::Invalid(format!("no sample {k}")))?;
        let mut root: Value = toml::from_str(&with_parameters(&self.case, &sample.parameters)?)?;
        if let Some(run) = root.get_mut("run").and_then(Value::as_table_mut) {
            run.insert("series".into(), Value::Boolean(true));
        }
        Ok(toml::to_string(&root)?)
    }

    fn sample(&self, k: usize) -> Result<Case, DataError> {
        Case::from_toml(&self.case_text(k)?).map_err(|e| DataError::Case(k, e))
    }

    /// Run all simulations and write them into a new directory. `done` hears of every sample.
    pub fn generate(
        mut self,
        dir: &Path,
        done: &mut dyn FnMut(usize, &Sample),
    ) -> Result<Self, DataError> {
        std::fs::create_dir_all(dir)?;
        if std::fs::read_dir(dir)?.next().is_some() {
            return invalid(format!("{} is not empty", dir.display()));
        }
        for k in 0..self.samples.len() {
            self.samples[k] = self.simulate(k, &dir.join(k.to_string()))?;
            done(k, &self.samples[k]);
        }
        // last: a directory without a manifest is not finished
        std::fs::write(dir.join(FILE), serde_json::to_string_pretty(&self)?)?;
        Ok(self)
    }

    fn simulate(&self, k: usize, out: &Path) -> Result<Sample, DataError> {
        let case = self.sample(k)?;
        let options = Options {
            output: Some(out.to_path_buf()),
            ..Options::default()
        };
        let report = case.run(&options, &mut |_| {});
        let report = report.map_err(|e| DataError::Case(k, e))?;
        let mut files = BTreeMap::new();
        // image and checkpoint repeat what the series has
        for file in &report.files {
            if file.is_dir() {
                files.extend(checksums(out, std::slice::from_ref(file))?);
            } else {
                std::fs::remove_file(file)?;
            }
        }
        Ok(Sample {
            steps: report.steps,
            converged: report.converged,
            files,
            ..self.samples[k].clone()
        })
    }

    /// Read the manifest of a data set.
    pub fn open(dir: &Path) -> Result<Self, DataError> {
        let set: Self = serde_json::from_str(&std::fs::read_to_string(dir.join(FILE))?)?;
        let names = || set.recipe.vary.keys();
        for (k, s) in set.samples.iter().enumerate() {
            if !s.parameters.keys().eq(names()) || s.parameters.values().any(|v| !v.is_finite()) {
                return invalid(format!(
                    "sample {k}: the parameters are not those of the recipe"
                ));
            }
        }
        Ok(set)
    }

    /// Compare the files of all samples with the manifest. A missing or an additional file is
    /// an error too. Only files below `dir` are read, whatever the manifest says.
    pub fn verify(&self, dir: &Path) -> Result<(), DataError> {
        for (k, sample) in self.samples.iter().enumerate() {
            let out = dir.join(k.to_string());
            let found = checksums(&out, std::slice::from_ref(&out))?;
            let names = sample.files.keys().chain(found.keys());
            let differs = |n: &&String| sample.files.get(*n) != found.get(*n);
            if let Some(name) = names.into_iter().find(differs) {
                return Err(DataError::Changed(out.join(name).display().to_string()));
            }
            if found.is_empty() {
                return invalid(format!("sample {k} has no files"));
            }
        }
        Ok(())
    }

    /// Run a sample again in the empty directory `scratch` and compare all bits.
    pub fn reproduce(&self, k: usize, scratch: &Path) -> Result<(), DataError> {
        let again = self.simulate(k, scratch)?;
        let old = &self.samples[k];
        let differs = |name: &&String| old.files.get(*name) != again.files.get(*name);
        let names = old.files.keys().chain(again.files.keys());
        if let Some(name) = names.into_iter().find(differs) {
            return Err(DataError::Changed(format!("sample {k}: {name}")));
        }
        Ok(())
    }

    /// An array of a sample: `velocity`, `pressure`, `time` or `temperature`.
    pub fn array(&self, dir: &Path, k: usize, name: &str) -> Result<Array, DataError> {
        let case = self.sample(k)?;
        let group = dir
            .join(k.to_string())
            .join(format!("{}.zarr", case.name()));
        Array::open(&group.join(name))
    }
}

fn hash(path: &Path) -> std::io::Result<String> {
    let mut sum = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut sum)?;
    let sum = sum.finalize();
    Ok(sum.iter().map(|b| format!("{b:02x}")).collect())
}

/// SHA-256 of files, and of all files in directories, by their path below `root`. Links and
/// devices are refused.
pub fn checksums(root: &Path, paths: &[PathBuf]) -> std::io::Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    let mut open = paths.to_vec();
    while let Some(path) = open.pop() {
        let kind = std::fs::symlink_metadata(&path)?;
        if kind.is_dir() {
            for entry in std::fs::read_dir(path)? {
                open.push(entry?.path());
            }
        } else if !kind.is_file() {
            let what = format!("{} is not a regular file", path.display());
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, what));
        } else if path.file_name().is_some_and(|n| n != ".DS_Store") {
            let parts = path.strip_prefix(root).unwrap_or(&path).iter();
            let name: Vec<_> = parts.map(|p| p.to_string_lossy()).collect();
            out.insert(name.join("/"), hash(&path)?);
        }
    }
    Ok(out)
}
