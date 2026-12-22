// SPDX-License-Identifier: GPL-3.0-or-later
//! Labelled voxel images, such as the segmentation of a CT scan.

use crate::{Indicator, Point};
use olb_core::units::Length;

/// A label for every voxel of a box.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    /// Voxels per axis.
    pub size: [usize; 3],
    /// Edge lengths of a voxel.
    pub spacing: Point,
    /// Centre of the first voxel.
    pub origin: Point,
    /// Labels, x fastest.
    pub labels: Vec<u16>,
}

impl Mask {
    /// Label of the voxel around a point; `None` outside the image.
    pub fn label(&self, p: Point) -> Option<u16> {
        let (p, o, h) = (p.si(), self.origin.si(), self.spacing.si());
        let mut cell = [0; 3];
        for d in 0..3 {
            let k = ((p[d] - o[d]) / h[d] + 0.5).floor();
            if !(k >= 0.0 && k < self.size[d] as f64) {
                return None;
            }
            cell[d] = k as usize;
        }
        let [x, y, z] = cell;
        (self.labels.get(x + self.size[0] * (y + self.size[1] * z))).copied()
    }
    /// The box around the voxels.
    pub fn bounds(&self) -> [Point; 2] {
        let (o, h) = (self.origin.si(), self.spacing.si());
        let at = |f: &dyn Fn(usize) -> f64| {
            Point(std::array::from_fn(|d| {
                Length::new(o[d] + h[d] * (f(d) - 0.5))
            }))
        };
        [at(&|_| 0.0), at(&|d| self.size[d] as f64)]
    }
    /// The region with one label.
    pub fn region(&self, label: u16) -> impl Indicator + '_ {
        move |p: Point| self.label(p) == Some(label)
    }
}
