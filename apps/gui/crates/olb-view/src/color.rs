// SPDX-License-Identifier: GPL-3.0-or-later
//! Colour maps and transfer functions.

use serde::{Deserialize, Serialize};

/// A colour map from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Map {
    /// Dark blue to yellow with even steps of lightness, for magnitudes (S. van der Walt and
    /// N. Smith, 2015, CC0).
    #[default]
    Viridis,
    /// Black to light yellow, same authors.
    Inferno,
    /// Blue over grey to red, for signed quantities (K. Moreland, 2009).
    CoolWarm,
    /// Black to white.
    Grey,
}

type Rgb = [u8; 3];

impl Map {
    /// All maps.
    pub const ALL: [Self; 4] = [Self::Viridis, Self::Inferno, Self::CoolWarm, Self::Grey];

    /// Name for people.
    pub fn name(self) -> &'static str {
        match self {
            Self::Viridis => "Viridis",
            Self::Inferno => "Inferno",
            Self::CoolWarm => "Cool to warm",
            Self::Grey => "Grey",
        }
    }

    fn anchors(self) -> &'static [Rgb] {
        match self {
            Self::Viridis => &[
                [68, 1, 84],
                [71, 45, 123],
                [59, 82, 139],
                [44, 114, 142],
                [33, 145, 140],
                [40, 174, 128],
                [94, 201, 98],
                [173, 220, 48],
                [253, 231, 37],
            ],
            Self::Inferno => &[
                [0, 0, 4],
                [33, 12, 74],
                [86, 16, 110],
                [136, 34, 106],
                [187, 55, 84],
                [227, 89, 50],
                [249, 140, 10],
                [249, 201, 50],
                [252, 255, 164],
            ],
            Self::CoolWarm => &[
                [59, 76, 192],
                [141, 176, 254],
                [221, 221, 221],
                [244, 154, 123],
                [180, 4, 38],
            ],
            Self::Grey => &[[0, 0, 0], [255, 255, 255]],
        }
    }

    /// Colour at `t` in sRGB, each part from 0 to 1. Values outside 0 to 1 get the end
    /// colours.
    pub fn at(self, t: f32) -> [f32; 3] {
        let a = self.anchors();
        let x = t.clamp(0.0, 1.0) * (a.len() - 1) as f32;
        let k = (x as usize).min(a.len() - 2);
        let part = x - k as f32;
        std::array::from_fn(|c| {
            let [low, high] = [a[k][c], a[k + 1][c]].map(f32::from);
            (low + (high - low) * part) / 255.0
        })
    }
}

/// Range for the colours of a quantity: signed ones are centred on zero, so that zero has
/// the middle colour. Never empty.
pub fn color_range([low, high]: [f32; 2], signed: bool) -> [f32; 2] {
    let [low, high] = if signed {
        let most = low.abs().max(high.abs());
        [-most, most]
    } else {
        [low, high]
    };
    if high > low {
        [low, high]
    } else {
        let some = low.abs().max(1e-6);
        [low - some, low + some]
    }
}

/// Place of a value in a range, 0 to 1.
pub fn normalise(v: f32, [low, high]: [f32; 2]) -> f32 {
    ((v - low) / (high - low)).clamp(0.0, 1.0)
}

/// Number of entries of a sampled transfer function.
pub const ENTRIES: usize = 256;

/// Colour and opacity of a volume.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    /// The colours.
    pub map: Map,
    /// Places from 0 to 1 and the opacity there, in ascending order; linear in between.
    points: Vec<[f32; 2]>,
}

impl Default for Transfer {
    fn default() -> Self {
        Self {
            map: Map::Viridis,
            points: vec![[0.0, 0.0], [1.0, 0.6]],
        }
    }
}

impl Transfer {
    /// From places and opacities in any order. Values outside 0 to 1 are moved to the ends;
    /// numbers that are not finite are dropped.
    pub fn new(map: Map, points: &[[f32; 2]]) -> Self {
        let mut t = Self {
            map,
            points: points.to_vec(),
        };
        t.repair();
        t
    }

    /// Opaque at the ends of the range, clear in the middle: shows both signs of a quantity.
    pub fn signed() -> Self {
        Self::new(
            Map::CoolWarm,
            &[[0.0, 0.8], [0.4, 0.0], [0.6, 0.0], [1.0, 0.8]],
        )
    }

    /// The points. The first is at 0 and the last at 1.
    pub fn points(&self) -> &[[f32; 2]] {
        &self.points
    }

    fn repair(&mut self) {
        self.points.retain(|p| p.iter().all(|v| v.is_finite()));
        self.points
            .iter_mut()
            .flatten()
            .for_each(|v| *v = v.clamp(0.0, 1.0));
        self.points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        match self.points.first().copied() {
            None => self.points = vec![[0.0, 0.0], [1.0, 0.0]],
            Some([x, a]) if x > 0.0 => self.points.insert(0, [0.0, a]),
            _ => {}
        }
        if let Some([x, a]) = self.points.last().copied()
            && (x < 1.0 || self.points.len() == 1)
        {
            self.points.push([1.0, a]);
        }
    }

    /// Add a point and return its number.
    pub fn insert(&mut self, x: f32, opacity: f32) -> usize {
        let x = x.clamp(0.0, 1.0);
        let at = self.points.partition_point(|p| p[0] <= x);
        let at = at.clamp(1, self.points.len() - 1);
        self.points.insert(at, [x, opacity.clamp(0.0, 1.0)]);
        at
    }
    /// Move a point. It cannot pass its neighbours; the first and the last keep their place.
    pub fn set(&mut self, k: usize, x: f32, opacity: f32) {
        let last = self.points.len() - 1;
        if k > last {
            return;
        }
        let x = match k {
            0 => 0.0,
            k if k == last => 1.0,
            k => x.clamp(self.points[k - 1][0], self.points[k + 1][0]),
        };
        self.points[k] = [x, opacity.clamp(0.0, 1.0)];
    }
    /// Remove a point, but not the first or the last.
    pub fn remove(&mut self, k: usize) {
        if k > 0 && k + 1 < self.points.len() {
            self.points.remove(k);
        }
    }

    /// Opacity at `x`.
    pub fn opacity(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        let k = self.points.partition_point(|p| p[0] <= x);
        let k = k.clamp(1, self.points.len() - 1);
        let ([x0, a0], [x1, a1]) = (self.points[k - 1], self.points[k]);
        if x1 > x0 {
            a0 + (a1 - a0) * ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
        } else {
            a1
        }
    }

    /// Sampled at the middles of [`ENTRIES`] equal parts: red, green, blue, opacity.
    pub fn table(&self) -> Vec<[f32; 4]> {
        let place = |k: usize| (k as f32 + 0.5) / ENTRIES as f32;
        (0..ENTRIES)
            .map(place)
            .map(|x| {
                let [r, g, b] = self.map.at(x);
                [r, g, b, self.opacity(x)]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_hit_their_ends() {
        assert_eq!(
            Map::Viridis.at(0.0),
            [68.0 / 255.0, 1.0 / 255.0, 84.0 / 255.0]
        );
        assert_eq!(Map::Viridis.at(2.0), Map::Viridis.at(1.0));
        assert_eq!(Map::Grey.at(0.5), [0.5; 3]);
        let [r, g, b] = Map::CoolWarm.at(0.5);
        assert!(r == g && g == b);
    }

    #[test]
    fn lightness_of_viridis_grows() {
        let light = |t: f32| {
            let [r, g, b] = Map::Viridis.at(t);
            0.2126 * r + 0.7152 * g + 0.0722 * b
        };
        assert!((0..100).all(|k| light(k as f32 / 100.0) < light((k + 1) as f32 / 100.0)));
    }

    #[test]
    fn ranges_are_never_empty() {
        assert_eq!(color_range([-1.0, 3.0], true), [-3.0, 3.0]);
        assert_eq!(color_range([1.0, 3.0], false), [1.0, 3.0]);
        for r in [[0.0, 0.0], [5.0, 5.0]] {
            let [low, high] = color_range(r, false);
            assert!(low < high);
        }
    }

    #[test]
    fn a_transfer_function_stays_in_order() {
        let mut t = Transfer::new(Map::Grey, &[[0.7, 2.0], [0.2, 0.5], [f32::NAN, 0.0]]);
        assert_eq!(t.points(), [[0.0, 0.5], [0.2, 0.5], [0.7, 1.0], [1.0, 1.0]]);
        assert_eq!(t.opacity(0.45), 0.75);
        let k = t.insert(0.5, 0.0);
        assert_eq!(k, 2);
        t.set(k, 0.9, 0.1);
        assert_eq!(t.points()[k], [0.7, 0.1]);
        t.set(0, 0.5, 0.0);
        assert_eq!(t.points()[0], [0.0, 0.0]);
        t.remove(0);
        t.remove(k);
        assert_eq!(t.points().len(), 4);
        assert_eq!(Transfer::new(Map::Grey, &[]).points().len(), 2);
        assert_eq!(Transfer::new(Map::Grey, &[[1.0, 1.0]]).points().len(), 2);
        assert_eq!(t.table().len(), ENTRIES);
    }
}
