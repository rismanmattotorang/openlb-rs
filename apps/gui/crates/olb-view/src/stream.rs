// SPDX-License-Identifier: GPL-3.0-or-later
//! Streamlines: Runge-Kutta of fourth order along the direction of the velocity.

use crate::grid::{Grid, Points, Scalar};

/// Lines through the scene.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lines {
    /// The lines; each has at least two points with a position and the value for the colour.
    pub lines: Vec<Vec<([f32; 3], f32)>>,
}

impl Lines {
    /// Number of all pieces between two points.
    pub fn segments(&self) -> usize {
        self.lines.iter().map(|l| l.len() - 1).sum()
    }
}

/// How lines are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Trace {
    /// Length of a step in distances of two points.
    pub step: f32,
    /// Most steps in each direction.
    pub steps: usize,
}

impl Default for Trace {
    fn default() -> Self {
        Self {
            step: 0.5,
            steps: 2000,
        }
    }
}

/// Places on the grid in even distances over the plane at the share `place` of an axis:
/// about `count` of them. In two dimensions they lie on a line.
pub fn seeds(points: &Points, axis: usize, place: f32, count: usize) -> Vec<[f32; 3]> {
    let axis = axis.min(2);
    let last = points.size.map(|n| n.saturating_sub(1) as f32);
    let others = [[1, 2], [0, 2], [0, 1]][axis];
    let [a, b] = others.map(|d| last[d]);
    let count = count.clamp(1, 10_000) as f32;
    // squares of equal size
    let [m, n] = if a > 0.0 && b > 0.0 {
        let m = (count * a / b).sqrt().round().max(1.0);
        [m, (count / m).round().max(1.0)]
    } else {
        [
            if a > 0.0 { count } else { 1.0 },
            if b > 0.0 { count } else { 1.0 },
        ]
    };
    let mut out = Vec::new();
    for j in 0..n as usize {
        for i in 0..m as usize {
            let mut r = [0.0; 3];
            r[axis] = place.clamp(0.0, 1.0) * last[axis];
            r[others[0]] = (i as f32 + 0.5) / m * a;
            r[others[1]] = (j as f32 + 0.5) / n * b;
            out.push(r);
        }
    }
    out
}

/// Streamlines through places on the grid, coloured by a quantity on the same grid. Seeds in
/// solids and in fluid at rest give no line.
pub fn streamlines(g: &Grid, seeds: &[[f32; 3]], color: &Scalar, how: Trace) -> Lines {
    let fastest = g
        .velocity
        .iter()
        .map(|u| u.iter().map(|v| v * v).sum::<f32>());
    let rest = 1e-4 * fastest.fold(0.0, f32::max).sqrt();
    let direction = |r: [f32; 3]| {
        let u = g.velocity_at(r)?;
        let speed = u.iter().map(|v| v * v).sum::<f32>().sqrt();
        (speed > rest).then(|| u.map(|v| v / speed))
    };
    let direction = &direction;
    let half = |from: [f32; 3], sign: f32| {
        let h = sign * how.step;
        let go = |r: [f32; 3], k: [f32; 3], s: f32| std::array::from_fn(|d| r[d] + s * k[d]);
        let next = move |r: [f32; 3]| {
            let a = direction(r)?;
            let b = direction(go(r, a, 0.5 * h))?;
            let c = direction(go(r, b, 0.5 * h))?;
            let d = direction(go(r, c, h))?;
            let to = std::array::from_fn(|k| r[k] + h / 6.0 * (a[k] + 2.0 * (b[k] + c[k]) + d[k]));
            direction(to).map(|_| to)
        };
        std::iter::successors(Some(from), move |&r| next(r)).take(how.steps + 1)
    };
    let mut out = Lines::default();
    for &seed in seeds.iter().filter(|s| direction(**s).is_some()) {
        let mut line: Vec<_> = half(seed, -1.0).collect();
        line.reverse();
        line.extend(half(seed, 1.0).skip(1));
        if line.len() < 2 {
            continue;
        }
        let point = |r: [f32; 3]| {
            let v = color.sample(r);
            (
                g.points.to_scene(r),
                if v.is_nan() { color.range[0] } else { v },
            )
        };
        out.lines.push(line.into_iter().map(point).collect());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derive::Quantity;
    use crate::grid::tests::grid;

    #[test]
    fn a_vortex_has_circles() {
        let g = grid([65, 65, 1], 1.0, |[x, y, _]| [-y, x, 0.0], |_| 0.0);
        let speed = Quantity::Speed.of(&g);
        let how = Trace {
            step: 0.5,
            steps: 400,
        };
        let l = streamlines(&g, &[[52.0, 32.0, 0.0]], &speed, how);
        assert_eq!((l.lines.len(), l.segments()), (1, 800));
        for &(p, v) in &l.lines[0] {
            // the scene is 64 distances long
            let r = 64.0 * (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!(
                (r - 20.0).abs() < 1e-2 && (v - 20.0).abs() < 0.05,
                "{r} {v}"
            );
        }
    }

    #[test]
    fn lines_end_at_solids_and_borders() {
        let mut g = grid([21, 5, 5], 1.0, |_| [1.0, 0.0, 0.0], |_| 0.0);
        let wall: Vec<usize> = (0..25).map(|k| 21 * k + 15).collect();
        for k in wall {
            (g.pressure[k], g.velocity[k]) = (f32::NAN, [0.0; 3]);
        }
        let u = Quantity::U.of(&g);
        let l = streamlines(
            &g,
            &[[5.0, 2.0, 2.0], [15.0, 2.0, 2.0]],
            &u,
            Trace::default(),
        );
        assert_eq!(l.lines.len(), 1);
        let ends = [l.lines[0].first(), l.lines[0].last()].map(|p| 20.0 * (p.unwrap().0[0] + 0.5));
        assert!(
            ends[0] <= 0.5 && ends[1] > 13.9 && ends[1] < 14.6,
            "{ends:?}"
        );
    }

    #[test]
    fn seeds_cover_a_plane() {
        let g = grid([41, 21, 11], 1.0, |_| [0.0; 3], |_| 0.0);
        let s = seeds(&g.points, 0, 0.5, 50);
        assert_eq!(s.len(), 50);
        assert!(
            s.iter()
                .all(|r| r[0] == 20.0 && g.points.nearest(*r).is_some())
        );
        let flat = grid([41, 21, 1], 1.0, |_| [0.0; 3], |_| 0.0);
        assert_eq!(seeds(&flat.points, 0, 0.0, 7).len(), 7);
        let still = Quantity::Speed.of(&g);
        assert!(
            streamlines(&g, &s, &still, Trace::default())
                .lines
                .is_empty()
        );
    }
}
