// SPDX-License-Identifier: GPL-3.0-or-later
//! Frame rate of the volume view while the scene turns (requirement R-Q1): 128³ points,
//! 1280 × 720 pixels, with reading back, as in the window.
//!
//!     cargo run --release -p olb-render --example frames
#![forbid(unsafe_code)]

use olb_render::{Renderer, Scene};
use olb_view::cast::Look;
use olb_view::{Camera, Points, Scalar};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 128;
    let points = Points {
        size: [n; 3],
        spacing: 1.0,
        origin: [0.0; 3],
    };
    // Taylor and Green's vortices
    let w = 2.0 * std::f32::consts::PI / n as f32;
    let speed = |k: usize| {
        let [x, y, z] = [k % n, k / n % n, k / n / n].map(|i| i as f32 * w);
        let (u, v) = (x.sin() * y.cos() * z.cos(), x.cos() * y.sin() * z.cos());
        (u * u + v * v).sqrt()
    };
    let field = Scalar::new(points, (0..points.len()).map(speed).collect());
    let mut gpu = pollster::block_on(Renderer::new())?;
    gpu.set_field(Some(&field));
    let scene = Scene {
        points,
        look: Look::new(field.range),
        line_width: 1.0,
        outline: true,
    };
    let mut camera = Camera::default();
    let mut times = Vec::new();
    for _ in 0..200 {
        camera.turn(0.03, 0.0);
        let start = Instant::now();
        pollster::block_on(gpu.draw(&scene, &camera, 1280, 720)?.image())?;
        times.push(start.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    let at = |q: f64| 1e3 * times[(q * (times.len() - 1) as f64) as usize];
    println!(
        "{}: {:.1} frames/s in the median; time of a frame {:.1} ms, 90 % below {:.1} ms",
        gpu.name(),
        1e3 / at(0.5),
        at(0.5),
        at(0.9)
    );
    Ok(())
}
