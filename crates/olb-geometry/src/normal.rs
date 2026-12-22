// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2020 Alexander Schulz, Davide Dapelo, Adrian Kummerlaender
//! Classification of wall cells: flat, edge or corner, and the outward normal.
//!
//! Upstream: src/geometry/discreteNormals.hh @ 11b5b76e

use crate::LatticeR;

/// Kind of a wall cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryType {
    /// Flat wall. With a zero normal: not classified.
    Flat = 0,
    /// The fluid touches the cell only across a corner.
    ExternalCorner = 1,
    /// Fluid on two (2D) or three (3D) faces.
    InternalCorner = 2,
    /// The fluid touches the cell only across an edge (3D).
    ExternalEdge = 3,
    /// Fluid on two faces (3D).
    InternalEdge = 4,
}

const SIGNS: [i8; 2] = [-1, 1];

/// Classify a cell from the materials around it. `at(offset)` returns the material number at
/// an offset with components in `{-1, 0, 1}`.
///
/// In 3D the first match wins, except for internal edges, where the last one does. Two
/// external-edge rules are laxer than the others about cells outside the domain. Both
/// properties are upstream behaviour and are kept (golden test `geometry/normals3d`).
pub fn discrete_normal(dim: usize, at: impl Fn(LatticeR) -> u16) -> (BoundaryType, [i8; 3]) {
    let v = |c: [i8; 3]| c.map(i32::from);
    let fluid = |c: [i8; 3]| at(v(c)) == 1;
    // neither fluid nor outside
    let wall = |c: [i8; 3]| at(v(c)) > 1;
    let none = (BoundaryType::Flat, [0i8; 3]);
    if !wall([0; 3]) {
        return none;
    }
    if dim == 2 {
        flat_and_corners_2d(fluid, wall)
    } else {
        classify_3d(fluid, wall)
    }
}

fn flat_and_corners_2d(
    fluid: impl Fn([i8; 3]) -> bool,
    wall: impl Fn([i8; 3]) -> bool,
) -> (BoundaryType, [i8; 3]) {
    let mut found = (BoundaryType::Flat, [0i8; 3]);
    // later rules overwrite earlier ones
    for s in SIGNS {
        if wall([0, 1, 0]) && wall([0, -1, 0]) && fluid([-s, 0, 0]) {
            found = (BoundaryType::Flat, [s, 0, 0]);
        }
    }
    for s in SIGNS {
        if wall([1, 0, 0]) && wall([-1, 0, 0]) && fluid([0, -s, 0]) {
            found = (BoundaryType::Flat, [0, s, 0]);
        }
    }
    for x in SIGNS {
        for y in SIGNS {
            if wall([-x, 0, 0]) && wall([0, -y, 0]) && fluid([-x, -y, 0]) {
                found = (BoundaryType::ExternalCorner, [x, y, 0]);
            }
        }
    }
    for x in SIGNS {
        for y in SIGNS {
            if wall([x, 0, 0]) && wall([0, y, 0]) && !fluid([x, y, 0]) && fluid([-x, -y, 0]) {
                found = (BoundaryType::InternalCorner, [x, y, 0]);
            }
        }
    }
    found
}

/// Unit vector along `axis` scaled by `s`.
fn e(axis: usize, s: i8) -> [i8; 3] {
    std::array::from_fn(|d| if d == axis { s } else { 0 })
}
fn plus(a: [i8; 3], b: [i8; 3]) -> [i8; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn classify_3d(
    fluid: impl Fn([i8; 3]) -> bool,
    wall: impl Fn([i8; 3]) -> bool,
) -> (BoundaryType, [i8; 3]) {
    let mut found = (BoundaryType::Flat, [0i8; 3]);
    let first = |found: &mut (BoundaryType, [i8; 3]), kind, n| {
        if *found == (BoundaryType::Flat, [0; 3]) {
            *found = (kind, n);
        }
    };
    let axis_is_wall = |a: usize| wall(e(a, 1)) && wall(e(a, -1));

    for axis in 0..3 {
        if axis_is_wall((axis + 1) % 3) && axis_is_wall((axis + 2) % 3) {
            for s in SIGNS {
                if fluid(e(axis, -s)) {
                    first(&mut found, BoundaryType::Flat, e(axis, s));
                }
            }
        }
    }

    // External corners, in upstream order.
    for n in [
        [-1, -1, -1],
        [-1, 1, -1],
        [-1, 1, 1],
        [-1, -1, 1],
        [1, 1, 1],
        [1, -1, 1],
        [1, -1, -1],
        [1, 1, -1],
    ] {
        let (x, y, z) = (e(0, -n[0]), e(1, -n[1]), e(2, -n[2]));
        let shell = [x, y, z, plus(x, y), plus(x, z), plus(y, z)];
        if shell.iter().all(|&c| wall(c)) && fluid([-n[0], -n[1], -n[2]]) {
            first(&mut found, BoundaryType::ExternalCorner, n);
        }
    }

    // Internal corners are mutually exclusive.
    for x in SIGNS {
        for y in SIGNS {
            for z in SIGNS {
                let n = [x, y, z];
                if (0..3).all(|a| fluid(e(a, -n[a])) && wall(e(a, n[a]))) {
                    first(&mut found, BoundaryType::InternalCorner, n);
                }
            }
        }
    }

    // External edges along x.
    for z in SIGNS {
        let inner = e(2, -z);
        if axis_is_wall(0)
            && wall(inner)
            && !fluid(plus(inner, e(0, 1)))
            && !fluid(plus(inner, e(0, -1)))
        {
            for y in [-z, z] {
                let side = e(1, -y);
                // upstream omits the outside test for z > 0
                let side_ok = if z < 0 { wall(side) } else { !fluid(side) };
                if fluid(plus(inner, side)) && side_ok {
                    first(&mut found, BoundaryType::ExternalEdge, [0, y, z]);
                }
            }
        }
    }
    // External edges along y.
    for z in SIGNS {
        let inner = e(2, -z);
        if axis_is_wall(1) && wall(inner) {
            for x in SIGNS {
                let side = e(0, -x);
                if fluid(plus(inner, side)) && wall(side) && !fluid(e(0, x)) && !fluid(e(2, z)) {
                    first(&mut found, BoundaryType::ExternalEdge, [x, 0, z]);
                }
            }
        }
    }
    // External edges along z.
    for y in SIGNS {
        let inner = e(1, -y);
        if axis_is_wall(2) && wall(inner) {
            for x in [y, -y] {
                let side = e(0, -x);
                if !fluid(side) && fluid(plus(inner, side)) {
                    first(&mut found, BoundaryType::ExternalEdge, [x, y, 0]);
                }
            }
        }
    }

    // Internal edges overwrite whatever was found before.
    let back = |a: [i8; 3], axis: usize| {
        wall(a) && wall(plus(a, e(axis, 1))) && wall(plus(a, e(axis, -1)))
    };
    for z in SIGNS {
        for y in SIGNS {
            if axis_is_wall(0)
                && wall(e(2, z))
                && fluid(e(2, -z))
                && fluid(e(1, -y))
                && back(e(1, y), 0)
            {
                found = (BoundaryType::InternalEdge, [0, y, z]);
            }
        }
    }
    for x in [1, -1] {
        for z in [1, -1] {
            if axis_is_wall(1)
                && wall(e(0, x))
                && fluid(e(0, -x))
                && fluid(e(2, -z))
                && back(e(2, z), 1)
            {
                found = (BoundaryType::InternalEdge, [x, 0, z]);
            }
        }
    }
    for y in [1, -1] {
        for x in [1, -1] {
            if axis_is_wall(2)
                && wall(e(1, y))
                && fluid(e(1, -y))
                && fluid(e(0, -x))
                && fluid([-x, -y, 0])
            {
                found = (BoundaryType::InternalEdge, [x, y, 0]);
            }
        }
    }
    found
}
