// SPDX-License-Identifier: GPL-3.0-or-later
//! Finished pictures in the window, their legend, and numbers for people.

use gpui_kit::component::{ActiveTheme as _, h_flex, v_flex};
use gpui_kit::{
    App, Bounds, Div, IntoElement, ParentElement as _, Pixels, RenderImage, Rgba, Styled as _,
    canvas, div, fill, point, px, size,
};
use image::{Frame, RgbaImage};
use olb_view::{Image, Map};
use std::sync::Arc;

/// A picture that is replaced again and again.
#[derive(Default)]
pub struct Picture {
    image: Option<Arc<RenderImage>>,
    size: [usize; 2],
}

impl Picture {
    /// Show another picture; the old one leaves the memory of the GPU.
    pub fn replace(&mut self, image: Image, cx: &mut App) {
        let size = [image.width, image.height];
        // GPUI wants blue first in this buffer
        let pixels = RgbaImage::from_raw(size[0] as u32, size[1] as u32, image.bgra);
        self.clear(cx);
        if let Some(pixels) = pixels {
            self.image = Some(Arc::new(RenderImage::new([Frame::new(pixels)])));
            self.size = size;
        }
    }
    /// Show nothing.
    pub fn clear(&mut self, cx: &mut App) {
        if let Some(old) = self.image.take() {
            cx.drop_image(old, None);
        }
    }
    /// The picture for an element.
    pub fn image(&self) -> Option<Arc<RenderImage>> {
        self.image.clone()
    }
    /// Pixels to the right and down.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }
}

/// The part of `outer` that a picture with this shape fills, centred.
pub fn contained(outer: Bounds<Pixels>, [w, h]: [f32; 2]) -> Bounds<Pixels> {
    let (width, height) = (f32::from(outer.size.width), f32::from(outer.size.height));
    let k = (width / w).min(height / h);
    if !k.is_finite() || k <= 0.0 {
        return outer;
    }
    let inner = size(px(w * k), px(h * k));
    let corner = point(px((width - w * k) / 2.0), px((height - h * k) / 2.0));
    Bounds::new(outer.origin + corner, inner)
}

/// A control in a row of tools. The kit's selects and sliders fill whatever holds them.
pub fn control(width: f32, element: impl IntoElement) -> Div {
    let inner = h_flex().size_full().child(element);
    div().flex_none().w(px(width)).h(px(26.0)).child(inner)
}

/// Colour of a map as the window needs it.
pub fn color(map: Map, x: f32) -> Rgba {
    let [r, g, b] = map.at(x);
    Rgba { r, g, b, a: 1.0 }
}

/// The colours of a map with the values at the ends and in the middle.
pub fn legend(map: Map, range: [f32; 2], title: String, cx: &App) -> Div {
    let bar = canvas(
        |_, _, _| {},
        move |b, _, window, _| {
            let n = 64;
            let h = b.size.height / n as f32;
            for k in 0..n {
                let at = b.origin + point(px(0.0), h * k as f32);
                let c = color(map, 1.0 - (k as f32 + 0.5) / n as f32);
                // one pixel more, so that no gaps show
                let part = Bounds::new(at, size(b.size.width, h + px(1.0)));
                window.paint_quad(fill(part, c));
            }
        },
    );
    let [low, high] = range;
    let label = |v: f32| div().child(number(f64::from(v)));
    v_flex()
        .gap_1()
        .text_xs()
        .text_color(cx.theme().muted_foreground)
        .child(title)
        .child(
            h_flex()
                .gap_1()
                .h(px(160.0))
                .items_stretch()
                .child(div().w(px(14.0)).h_full().child(bar.size_full()))
                .child(
                    v_flex()
                        .justify_between()
                        .child(label(high))
                        .child(label(0.5 * (low + high)))
                        .child(label(low)),
                ),
        )
}

/// A number with four digits.
pub fn number(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".into()
    } else if !v.is_finite() {
        "–".into()
    } else if (1e-3..1e5).contains(&a) {
        let digits = (3 - a.log10().floor() as i32).clamp(0, 6) as usize;
        let text = format!("{v:.digits$}");
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            text
        }
    } else {
        format!("{v:.3e}")
    }
}

/// A number of bytes.
pub fn bytes(v: f64) -> String {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let k = (v.max(1.0).log2() / 10.0).floor().min(4.0);
    format!("{} {}", number(v / 1024f64.powf(k)), units[k as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_short() {
        for (v, want) in [
            (0.0, "0"),
            (1.0, "1"),
            (0.1, "0.1"),
            (-12.345678, "-12.35"),
            (99999.0, "99999"),
            (100000.0, "1.000e5"),
            (0.00012, "1.200e-4"),
            (0.001234567, "0.001235"),
            (f64::NAN, "–"),
        ] {
            assert_eq!(number(v), want);
        }
        assert_eq!(bytes(0.0), "0 B");
        assert_eq!(bytes(1536.0), "1.5 KiB");
        assert_eq!(bytes(5e13), "45.47 TiB");
    }

    #[test]
    fn pictures_keep_their_shape() {
        let outer = Bounds::new(point(px(10.0), px(0.0)), size(px(200.0), px(100.0)));
        let b = contained(outer, [1.0, 1.0]);
        assert_eq!(b.origin, point(px(60.0), px(0.0)));
        assert_eq!(b.size, size(px(100.0), px(100.0)));
        assert_eq!(contained(outer, [0.0, 0.0]), outer);
    }
}
