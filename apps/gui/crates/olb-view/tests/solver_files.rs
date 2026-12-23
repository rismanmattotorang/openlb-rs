// SPDX-License-Identifier: GPL-3.0-or-later
//! The reader against the solver's own writer.
#![forbid(unsafe_code)]

use olb_case::{Case, Frame, Observer, Options};
use olb_core::units::Length;
use olb_io::{Field, VtiWriter};

#[test]
fn the_files_of_the_solver_are_read() {
    let size = [3, 4, 5];
    let at = |x: usize, y: usize, z: usize| [x as f32, 10.0 * y as f32, 100.0 * z as f32];
    let mut velocity = Vec::new();
    for x in 0..3 {
        for y in 0..4 {
            (0..5).for_each(|z| velocity.push(at(x, y, z)));
        }
    }
    let pressure: Vec<f32> = velocity.iter().map(|u| u.iter().sum()).collect();
    let mut material = vec![1; 60];
    material[59] = 2;
    let writer = VtiWriter {
        size,
        origin: [0.25, -0.5, 1e-3].map(Length::new),
        spacing: Length::new(0.1),
    };
    let mut bytes = Vec::new();
    let fields = [
        Field::Vector("velocity", velocity),
        Field::Scalar("pressure", pressure),
        Field::Material(material),
        Field::Scalar("temperature", vec![0.0; 60]),
    ];
    writer.write(&mut bytes, &fields).unwrap();
    let g = olb_view::vti::read(&bytes).unwrap();
    assert_eq!((g.points.size, g.points.spacing), (size, 0.1));
    assert_eq!(g.points.origin, [0.25, -0.5, 1e-3]);
    let k = g.points.index([1, 2, 3]);
    assert_eq!((g.velocity[k], g.pressure[k]), (at(1, 2, 3), 321.0));
    let k = g.points.index([2, 3, 4]);
    assert!(g.solid(k));
    // as in the pictures of the server: lines go on until the wall
    assert_eq!(g.velocity[k], [0.0; 3]);
    assert!(
        g.velocity_at([1.4, 2.4, 3.4])
            .unwrap()
            .iter()
            .all(|u| u.is_finite())
    );
}

struct Last(Option<Frame>);
impl Observer for Last {
    fn frame_cells(&self) -> usize {
        1 << 20
    }
    fn frame(&mut self, f: Frame) {
        self.0 = Some(f);
    }
}

/// From the solver through the bytes of a picture to a profile: the parabola of Poiseuille.
#[test]
fn a_channel_has_the_exact_profile() {
    let text = include_str!("../../../../../cases/poiseuille2d.toml");
    let case = Case::from_toml(text).unwrap().with_resolution(20);
    let mut last = Last(None);
    case.observe(&Options::default(), &mut last).unwrap();
    let g = olb_view::protocol::frame(&last.0.unwrap().to_bytes()).unwrap();
    let speed = olb_view::Quantity::Speed.of(&g);
    let points = olb_view::analyse::profile(&speed, 1, [0.5; 3]);
    let fluid: Vec<_> = points.iter().filter(|p| !p[1].is_nan()).collect();
    assert!(fluid.len() >= 19, "{points:?}");
    for [y, u] in fluid {
        let exact = 4.0 * y * (1.0 - y);
        assert!((u - exact).abs() < 0.01, "at {y} m: {u} instead of {exact}");
    }
}
