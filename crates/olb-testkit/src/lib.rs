// SPDX-License-Identifier: GPL-3.0-or-later
//! Test support: the golden-data reader and the generators shared with `oracle/common.h`.
//!
//! This crate is a dev-dependency only and therefore stands outside the layer rule.
#![forbid(unsafe_code)]

use std::path::PathBuf;

/// SplitMix64 finaliser, identical to `oracle::mix`.
pub fn mix(z: u64) -> u64 {
    let z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const UNIT: f64 = 1.0 / (1u64 << 53) as f64;

/// Position-keyed uniform value in `[0, 1)`, identical to `oracle::at`.
pub fn at(p: [i32; 3], k: u64) -> f64 {
    let key = |v: i32| i64::from(v + 64) as u64;
    let h = mix(key(p[0]));
    let h = mix(h ^ key(p[1]));
    let h = mix(h ^ key(p[2]));
    (mix(h ^ k) >> 11) as f64 * UNIT
}

/// Sequential generator, identical to `oracle::Rng`.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);
impl Rng {
    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let r = mix(self.0);
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        r
    }
    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next_u64() >> 11) as f64 * UNIT)
    }
}

/// Word-wise FNV-1a over IEEE-754 bit patterns, identical to `oracle::Hash`.
#[derive(Clone, Copy, Debug)]
pub struct Hash(pub u64);
impl Default for Hash {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}
impl Hash {
    /// Mix in one value.
    pub fn add(&mut self, v: f64) {
        self.0 = (self.0 ^ v.to_bits()).wrapping_mul(0x100_0000_01b3);
    }
}

/// One line of a golden file.
#[derive(Clone, Debug)]
pub struct Line {
    /// First word.
    pub key: String,
    /// Remaining words.
    pub words: Vec<String>,
}
impl Line {
    /// Word `i` as an integer.
    pub fn int(&self, i: usize) -> i64 {
        self.words[i]
            .parse()
            .unwrap_or_else(|e| panic!("{} word {i}: {e}", self.key))
    }
    /// All words as integers.
    pub fn ints(&self) -> Vec<i64> {
        (0..self.words.len()).map(|i| self.int(i)).collect()
    }
    /// Word `i` as a 64-bit pattern.
    pub fn bits(&self, i: usize) -> u64 {
        u64::from_str_radix(&self.words[i], 16)
            .unwrap_or_else(|e| panic!("{} word {i}: {e}", self.key))
    }
    /// Word `i` as a double.
    pub fn real(&self, i: usize) -> f64 {
        f64::from_bits(self.bits(i))
    }
    /// All words as doubles.
    pub fn reals(&self) -> Vec<f64> {
        (0..self.words.len()).map(|i| self.real(i)).collect()
    }
}

/// A golden file recorded by `cargo xtask oracle record`.
#[derive(Clone, Debug)]
pub struct Golden {
    /// Unit name, for example `collide/d3q19/bgk`.
    pub unit: String,
    /// Lines after the header.
    pub lines: Vec<Line>,
}

impl Golden {
    /// Load `tests/golden/<unit>.golden`, with `/` in the unit written as `-`.
    pub fn load(unit: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/golden")
            .join(format!("{}.golden", unit.replace('/', "-")));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("{}: {e}. Run `cargo xtask oracle record`.", path.display())
        });
        let mut lines = text.lines().map(|l| {
            let mut w = l.split_ascii_whitespace().map(str::to_owned);
            Line {
                key: w.next().unwrap_or_default(),
                words: w.collect(),
            }
        });
        let mut header = |key: &str| {
            let l = lines
                .next()
                .unwrap_or_else(|| panic!("{unit}: truncated header"));
            assert_eq!(l.key, key, "{unit}: header");
            l.words.join(" ")
        };
        assert_eq!(header("olb-golden"), "1", "{unit}: format version");
        let name = header("unit");
        assert_eq!(name, unit);
        assert_eq!(
            header("upstream"),
            "11b5b76e8c756623efbb815f796849f0f734ab60"
        );
        header("compiler");
        let mut lines: Vec<Line> = lines.collect();
        assert_eq!(
            lines.pop().map(|l| l.key).as_deref(),
            Some("eof"),
            "{unit}: truncated file"
        );
        Self { unit: name, lines }
    }
    /// Lines with a given key.
    pub fn all(&self, key: &str) -> std::vec::IntoIter<&Line> {
        self.lines
            .iter()
            .filter(|l| l.key == key)
            .collect::<Vec<_>>()
            .into_iter()
    }
    /// The first line with a given key.
    pub fn one(&self, key: &str) -> &Line {
        self.all(key)
            .next()
            .unwrap_or_else(|| panic!("{}: no `{key}`", self.unit))
    }
}

/// Assert bitwise equality and name the first mismatch.
#[track_caller]
pub fn assert_bits(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what}: value {i} is {g:e}, expected {w:e} (difference {:e})",
            g - w
        );
    }
}
