// SPDX-License-Identifier: GPL-3.0-or-later
// Point-in-shape tests follow OpenLB:
//   Copyright (C) 2014-2016 Cyril Masquelier, Mathias J. Krause, Benjamin Foerster
//! Point-in-shape predicates.
//!
//! Upstream: src/functors/analytical/indicator/indicatorF{2D,3D}.hh @ 11b5b76e

use olb_core::units::Length;

/// A position in physical space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point(pub [Length; 3]);

impl Point {
    /// From coordinates in metres.
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self([Length::new(x), Length::new(y), Length::new(z)])
    }
    /// Coordinates in metres.
    pub fn si(self) -> [f64; 3] {
        self.0.map(Length::si)
    }
}

/// A region of space.
pub trait Indicator: Send + Sync {
    /// Does the region contain the point?
    fn contains(&self, p: Point) -> bool;
}

/// The shapes a case file can name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Axis-aligned box from `origin` with edge lengths `extent`.
    Cuboid {
        /// Corner with the smallest coordinates.
        origin: Point,
        /// Edge lengths.
        extent: Point,
    },
    /// Ball. In two dimensions it is a disc.
    Sphere {
        /// Centre.
        center: Point,
        /// Radius.
        radius: Length,
    },
    /// Solid cylinder between two axis points.
    Cylinder {
        /// Start of the axis.
        from: Point,
        /// End of the axis.
        to: Point,
        /// Radius.
        radius: Length,
    },
}

/// A body whose surface can be hit by a ray.
pub trait Surface: Indicator {
    /// Distance from `from` along `direction` to the surface.
    ///
    /// The default looks for a crossing between `from`, which must be outside, and
    /// `from + direction`, which must be inside, by bisection to machine precision.
    fn distance(&self, from: Point, direction: Point) -> Option<Length> {
        let (a, v) = (from.si(), direction.si());
        let at = |s: f64| Point(std::array::from_fn(|d| Length::new(a[d] + s * v[d])));
        if self.contains(at(0.0)) || !self.contains(at(1.0)) {
            return None;
        }
        let (mut outside, mut inside) = (0.0, 1.0);
        for _ in 0..52 {
            let middle = 0.5 * (outside + inside);
            if self.contains(at(middle)) {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        let norm = v.iter().map(|v| v * v).sum::<f64>().sqrt();
        Some(Length::new(inside * norm))
    }
}

impl<F: Fn(Point) -> bool + Send + Sync> Surface for F {}

impl Surface for Shape {
    fn distance(&self, from: Point, direction: Point) -> Option<Length> {
        match *self {
            Self::Sphere { center, radius } => sphere_distance(center, radius, from, direction),
            // the default through a closure: a trait method cannot call its own default
            _ => (|p: Point| self.contains(p)).distance(from, direction),
        }
    }
}

/// In two dimensions this is the circle. Unlike upstream it does not report distance zero
/// when the length of `direction` happens to equal the radius (finding F17).
///
/// Upstream: IndicatorCircle2D::distance and IndicatorSphere3D::distance in
/// src/functors/analytical/indicator/indicatorF{2,3}D.hh @ 11b5b76e
fn sphere_distance(center: Point, radius: Length, from: Point, v: Point) -> Option<Length> {
    let (o, r, x, v) = (center.si(), radius.si(), from.si(), v.si());
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let p: [f64; 3] = std::array::from_fn(|d| x[d] - o[d]);
    let b = 2.0 * (p[0] * v[0] + p[1] * v[1] + p[2] * v[2]) / norm;
    let c = -(r * r) + p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    let d = b * b - 4.0 * c;
    if d < 0.0 {
        return None;
    }
    let (far, near) = ((-b + d.sqrt()) * 0.5, (-b - d.sqrt()) * 0.5);
    if near >= 0.0 {
        Some(Length::new(near))
    } else {
        (far > 0.0).then(|| Length::new(far))
    }
}

/// Absolute tolerance scaled to the magnitude of `v`. A cell centre that lies on a face up
/// to rounding must count as inside, otherwise walls get holes.
fn tolerance(v: f64) -> f64 {
    1e-12 * v.abs().max(1e-3)
}

impl Indicator for Shape {
    fn contains(&self, p: Point) -> bool {
        let x = p.si();
        match *self {
            Self::Cuboid { origin, extent } => {
                let (o, e) = (origin.si(), extent.si());
                (0..3).all(|d| {
                    let hi = o[d] + e[d];
                    let eps = tolerance(o[d].abs().max(hi.abs()));
                    o[d] - eps < x[d] && x[d] < hi + eps
                })
            }
            Self::Sphere { center, radius } => {
                let (c, r) = (center.si(), radius.si());
                let d2: f64 = (0..3).map(|d| (x[d] - c[d]) * (x[d] - c[d])).sum();
                d2 <= r * r + tolerance(r * r)
            }
            Self::Cylinder { from, to, radius } => {
                let (a, b, r) = (from.si(), to.si(), radius.si());
                let axis = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let pa = [x[0] - a[0], x[1] - a[1], x[2] - a[2]];
                let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                let h = dot(pa, axis) / dot(axis, axis);
                if !(-1e-12..=1.0 + 1e-12).contains(&h) {
                    return false;
                }
                let q = [
                    pa[0] - h * axis[0],
                    pa[1] - h * axis[1],
                    pa[2] - h * axis[2],
                ];
                dot(q, q) <= r * r + tolerance(r * r)
            }
        }
    }
}

impl<F: Fn(Point) -> bool + Send + Sync> Indicator for F {
    fn contains(&self, p: Point) -> bool {
        self(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed form and bisection agree, and both hit the surface.
    #[test]
    fn distances_end_on_the_surface() {
        let r = Length::new(0.5);
        let ball = Shape::Sphere {
            center: Point::new(0.1, 0.2, 0.3),
            radius: r,
        };
        let (from, direction) = (Point::new(0.75, 0.3, 0.3), Point::new(-0.4, -0.3, 0.1));
        let exact = ball.distance(from, direction).unwrap().si();
        let search = (|p: Point| ball.contains(p)).distance(from, direction);
        assert!((exact - search.unwrap().si()).abs() < 1e-10);
        let away = Point::new(0.4, 0.3, 0.0);
        assert!(ball.distance(from, away).is_none());

        let tube = Shape::Cylinder {
            from: Point::default(),
            to: Point::new(0.0, 0.0, 2.0),
            radius: r,
        };
        let d = tube.distance(Point::new(0.75, 0.0, 1.0), Point::new(-0.5, 0.0, 0.0));
        assert!((d.unwrap().si() - 0.25).abs() < 1e-12);
        let cube = Shape::Cuboid {
            origin: Point::default(),
            extent: Point::new(1.0, 1.0, 1.0),
        };
        let d = cube.distance(Point::new(1.3, 0.5, 0.5), Point::new(-0.4, 0.0, 0.0));
        assert!((d.unwrap().si() - 0.3).abs() < 1e-11);
        // a miss is no hit
        let d = cube.distance(Point::new(1.3, 0.5, 0.5), Point::new(0.4, 0.0, 0.0));
        assert!(d.is_none());
    }

    #[test]
    fn faces_belong_to_the_shape() {
        let c = Shape::Cuboid {
            origin: Point::default(),
            extent: Point::new(0.3, 1.0, 0.0),
        };
        // 3 * 0.1 is larger than 0.3 in binary floating point
        assert!(c.contains(Point::new(3.0 * 0.1, 1.0, 0.0)));
        assert!(!c.contains(Point::new(0.31, 0.5, 0.0)));
        let s = Shape::Sphere {
            center: Point::new(1.0, 0.0, 0.0),
            radius: Length::new(0.5),
        };
        assert!(s.contains(Point::new(1.5, 0.0, 0.0)) && !s.contains(Point::new(1.51, 0.0, 0.0)));
        let p = Shape::Cylinder {
            from: Point::default(),
            to: Point::new(2.0, 0.0, 0.0),
            radius: Length::new(1.0),
        };
        assert!(p.contains(Point::new(2.0, 1.0, 0.0)) && !p.contains(Point::new(2.1, 0.0, 0.0)));
    }
}
