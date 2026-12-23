// SPDX-License-Identifier: GPL-3.0-or-later
//! The shader against the ray caster on the CPU, and what must be in front of what. Without a
//! GPU the tests say so and pass; `OLB_NEEDS_GPU=1` turns that into a failure.

use olb_render::{Renderer, Scene};
use olb_view::cast::{Look, cast};
use olb_view::stream::Lines;
use olb_view::{Camera, Image, Map, Points, Scalar, Transfer, iso};

fn renderer() -> Option<Renderer> {
    match pollster::block_on(Renderer::new()) {
        Ok(r) => {
            eprintln!("GPU: {}", r.name());
            Some(r)
        }
        Err(e) => {
            assert!(std::env::var_os("OLB_NEEDS_GPU").is_none(), "{e}");
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn field(size: [usize; 3], f: impl Fn([f32; 3]) -> f32) -> Scalar {
    let points = Points {
        size,
        spacing: 1.0,
        origin: [0.0; 3],
    };
    let mut v = Vec::new();
    for z in 0..size[2] {
        for y in 0..size[1] {
            for x in 0..size[0] {
                v.push(f(points.to_scene([x as f32, y as f32, z as f32])));
            }
        }
    }
    Scalar::new(points, v)
}

fn scene(s: &Scalar, look: &Look) -> Scene {
    Scene {
        points: s.points,
        look: look.clone(),
        line_width: 4.0,
        outline: false,
    }
}

fn draw(r: &mut Renderer, scene: &Scene, camera: &Camera, n: usize) -> Image {
    pollster::block_on(r.draw(scene, camera, n, n).unwrap().image()).unwrap()
}

fn pixel(image: &Image, x: usize, y: usize) -> [u8; 4] {
    let k = 4 * (x + image.width * y);
    image.bgra[k..k + 4].try_into().unwrap()
}

#[test]
fn the_shader_draws_what_the_cpu_draws() {
    let Some(mut r) = renderer() else { return };
    // waves around a solid ball
    let s = field([40, 24, 32], |[x, y, z]| {
        if x * x + y * y + z * z < 0.02 {
            f32::NAN
        } else {
            3.0 + (9.0 * x).sin() * (7.0 * y).cos() + z
        }
    });
    let mut look = Look::new([2.2, 4.1]);
    look.transfer = Transfer::new(
        Map::CoolWarm,
        &[[0.0, 0.3], [0.4, 0.0], [0.6, 0.02], [1.0, 0.5]],
    );
    look.background = [0.1, 0.2, 0.7];
    r.set_field(Some(&s));
    let mut camera = Camera::default();
    for (turn, clip) in [(0.0, [0.0, 1.0]), (2.1, [0.25, 0.8]), (4.0, [0.0, 0.5])] {
        camera.turn(turn, -0.2);
        look.clip[0] = clip;
        let want = cast(&s, &look, &camera, 128, 128);
        let got = draw(&mut r, &scene(&s, &look), &camera, 128);
        let (mut sum, mut empty) = ([0u64; 4], 0);
        for (a, b) in want
            .bgra
            .as_chunks::<4>()
            .0
            .iter()
            .zip(got.bgra.as_chunks::<4>().0)
        {
            empty += usize::from(*a == [179, 51, 26, 255]);
            for d in 0..4 {
                sum[d] += u64::from(a[d].abs_diff(b[d]));
            }
        }
        let mean = sum.map(|s| s as f64 / (128.0 * 128.0));
        eprintln!("mean difference {mean:?}, {empty} pixels without volume");
        assert!(mean.iter().all(|m| *m < 2.0), "{mean:?}");
        assert!(empty > 1000 && empty < 15_000, "{empty}");
    }
}

#[test]
fn surfaces_hide_what_is_behind_them() {
    let Some(mut r) = renderer() else { return };
    let ball = field([33; 3], |p| p.iter().map(|x| x * x).sum::<f32>().sqrt());
    let one = Scalar::new(ball.points, vec![1.0; ball.points.len()]);
    let mesh = iso::isosurface(&ball, 0.3, &one);
    assert!(r.set_surfaces(&[(&mesh, Map::Inferno, [0.0, 1.0])]));
    // a line in front of the ball and one behind it, seen from +x
    let line = |x: f32, z: f32| vec![([x, -0.5, z], 0.0), ([x, 0.5, z], 0.0)];
    let lines = Lines {
        lines: vec![line(0.45, 0.1), line(-0.45, -0.1)],
    };
    assert!(r.set_lines(&[(&lines, Map::Inferno, [0.0, 1.0])]));
    let camera = Camera {
        yaw: 0.0,
        pitch: 0.0,
        ..Camera::default()
    };
    let mut look = Look::new([-1.0, -0.5]);
    look.background = [0.0, 1.0, 0.0];
    let n = 200;
    let image = draw(&mut r, &scene(&ball, &look), &camera, n);
    let row = |z: f32, x: f32| {
        let [_, y] = camera.project([x, 0.0, z], 1.0).unwrap();
        ((1.0 - y) / 2.0 * n as f32) as usize
    };
    let bright = |p: [u8; 4]| p[1] > 150 && p[2] > 150;
    let middle = |image: &Image| pixel(image, n / 2, n / 2);
    assert!(bright(middle(&image)), "{:?}", middle(&image));
    let dark = pixel(&image, n / 2, row(0.1, 0.45));
    assert!(dark[1] < 40 && dark[2] < 40, "the line in front: {dark:?}");
    let behind = pixel(&image, n / 2, row(-0.1, -0.45));
    assert!(bright(behind), "the line behind: {behind:?}");
    assert_eq!(pixel(&image, 2, 2), [0, 255, 0, 255]);

    // cut away: the front half of the ball goes, its inside is lit as well
    look.clip[0] = [0.0, 0.5];
    let image = draw(&mut r, &scene(&ball, &look), &camera, n);
    let inside = pixel(&image, n / 2, row(0.1, 0.45));
    assert!(bright(inside), "the line went with it: {inside:?}");
    look.clip[0] = [0.9, 1.0];
    let image = draw(&mut r, &scene(&ball, &look), &camera, n);
    assert_eq!(middle(&image), [0, 255, 0, 255], "nothing is left");

    // an opaque volume in front hides the ball
    look.clip[0] = [0.0, 1.0];
    look.transfer = Transfer::new(Map::Grey, &[[0.0, 1.0], [1.0, 1.0]]);
    r.set_field(Some(&ball));
    let image = draw(&mut r, &scene(&ball, &look), &camera, n);
    assert!(middle(&image)[0] > 240, "{:?}", middle(&image));
}

#[test]
fn impossible_pictures_are_refused() {
    let Some(mut r) = renderer() else { return };
    let s = field([3; 3], |p| p[0]);
    let mut scene = scene(&s, &Look::new([0.0, 1.0]));
    let camera = Camera::default();
    assert!(r.draw(&scene, &camera, 0, 10).is_err());
    assert!(r.draw(&scene, &camera, 1 << 20, 10).is_err());
    // nothing to draw yet
    let image = draw(&mut r, &scene, &camera, 65);
    assert!(
        image
            .bgra
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [0, 0, 0, 255])
    );
    scene.outline = true;
    let image = draw(&mut r, &scene, &camera, 65);
    let grey = image.bgra.as_chunks::<4>().0.iter().filter(|p| p[0] == 128);
    assert!(grey.count() > 100);
}

/// Without a GPU at least the grammar and the types of the shader are checked.
#[test]
fn the_shader_is_valid() {
    let text = include_str!("../src/scene.wgsl");
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| {
        panic!("{}", e.emit_to_string(text));
    });
    let flags = naga::valid::ValidationFlags::all();
    let mut check = naga::valid::Validator::new(flags, naga::valid::Capabilities::empty());
    check.validate(&module).unwrap();
}
