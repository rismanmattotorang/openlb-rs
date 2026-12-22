// SPDX-License-Identifier: GPL-3.0-or-later
//! T0: material operations and discrete normals equal OpenLB's.
use olb_core::units::Length;
use olb_geometry::*;
use olb_testkit::Golden;

fn normals(dim: usize) {
    let g = Golden::load(&format!("geometry/normals{dim}d"));
    let (mut fields, mut materials, mut normals) =
        (g.all("field"), g.all("material"), g.all("normal"));
    let mut seen = [0usize; 5];
    for _ in 0..6 {
        let n = fields.next().unwrap().int(1) as usize;
        let mat = materials.next().unwrap().ints();
        let want = normals.next().unwrap().ints();
        let size = [n, n, if dim == 3 { n } else { 1 }];
        let grid = CuboidDecomposition::new(dim, Point::default(), Length::new(1.0), size).unwrap();
        let mut it = mat.iter();
        let geometry = SuperGeometry::from_fn(grid, |_| *it.next().unwrap() as u16);
        for (r, want) in geometry.grid().iter().zip(want) {
            let (kind, v) = geometry.normal(r);
            let code = v.iter().fold(0, |a, &c| a * 3 + i64::from(c) + 1) + 27 * kind as i64;
            assert_eq!(code, want, "{dim}D cell {r:?}: {kind:?} {v:?}");
            if v != [0; 3] {
                seen[kind as usize] += 1;
            }
        }
    }
    // the random fields must exercise every class
    let classes = if dim == 2 { 3 } else { 5 };
    assert!(seen[..classes].iter().all(|&c| c > 10), "{seen:?}");
}

#[test]
fn normals_2d() {
    normals(2);
}

#[test]
fn normals_3d() {
    normals(3);
}

fn operations(dim: usize) {
    let g = Golden::load(&format!("geometry/ops{dim}d"));
    let dx = 0.1;
    let z = if dim == 3 { 1.0 } else { 0.0 };
    let extent = Point::new(2.0, 1.0, z);
    let grid =
        CuboidDecomposition::covering(dim, Point::default(), extent, Length::new(dx)).unwrap();
    assert_eq!(g.one("size").ints(), grid.size().map(|n| n as i64));
    let mut geometry = SuperGeometry::new(grid);
    let mut states = g.all("after");
    let mut check = |label: &str, geometry: &SuperGeometry| {
        let l = states.next().unwrap();
        assert_eq!(l.words[0], label);
        for (i, r) in geometry.grid().iter().enumerate() {
            assert_eq!(
                l.int(i + 1),
                i64::from(geometry.get(r)),
                "{dim}D {label} {r:?}"
            );
        }
    };
    let slab = Point::new(0.25 * dx, 1.0, z);
    let solid = if dim == 2 {
        Shape::Sphere {
            center: Point::new(0.83, 0.47, 0.0),
            radius: Length::new(0.21),
        }
    } else {
        Shape::Sphere {
            center: Point::new(0.83, 0.47, 0.52),
            radius: Length::new(0.27),
        }
    };
    geometry.rename(0, 2);
    check("fill", &geometry);
    geometry.rename_interior(2, 1, 1);
    check("shrink", &geometry);
    geometry.rename_opening(
        2,
        3,
        1,
        &Shape::Cuboid {
            origin: Point::default(),
            extent: slab,
        },
    );
    check("inflow", &geometry);
    let out = Point::new(2.0 - dx / 4.0, 0.0, 0.0);
    geometry.rename_opening(
        2,
        4,
        1,
        &Shape::Cuboid {
            origin: out,
            extent: slab,
        },
    );
    check("outflow", &geometry);
    geometry.rename_in(1, 5, &solid);
    check("solid", &geometry);
    geometry.clean();
    check("clean", &geometry);
    geometry.inner_clean();
    check("inner_clean", &geometry);
    assert_eq!(!geometry.errors().is_empty(), g.one("errors").int(0) == 1);
}

#[test]
fn operations_2d() {
    operations(2);
}

#[test]
fn operations_3d() {
    operations(3);
}
