// SPDX-License-Identifier: GPL-3.0-or-later
//! Curves over a true axis. The charts of the kit put values at equal distances, which is
//! wrong for samples with gaps and for two runs with different steps.

use crate::picture::number;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::{ActiveTheme as _, h_flex, v_flex};
use gpui_kit::{
    App, Bounds, Hsla, IntoElement, PathBuilder, Role, SharedString, canvas, div, fill, point,
    prelude::*, px, size,
};
use olb_view::analyse::ticks;

/// One curve.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve {
    /// Its name in the legend.
    pub name: String,
    /// Position and value; NaN makes a gap.
    pub points: Vec<[f64; 2]>,
}

/// The scales of a plot.
#[derive(Clone, Debug, PartialEq)]
struct Scales {
    x: [f64; 2],
    y: [f64; 2],
    log: bool,
}

impl Scales {
    /// Room for all curves; `None` if there is nothing to see. A logarithmic scale shows
    /// positive values only.
    fn new(curves: &[Curve], log: bool) -> Option<Self> {
        let usable = |p: &&[f64; 2]| p[0].is_finite() && p[1].is_finite() && (!log || p[1] > 0.0);
        let all = || curves.iter().flat_map(|c| &c.points).filter(usable);
        let range = |d: usize| {
            let v = || all().map(|p| p[d]);
            let (low, high) = (v().fold(f64::MAX, f64::min), v().fold(f64::MIN, f64::max));
            (low < high).then_some([low, high])
        };
        let x = range(0)?;
        let first = all().next()?[1];
        let mut y = range(1).unwrap_or(if log {
            [0.5 * first, 2.0 * first]
        } else {
            let d = (0.05 * first.abs()).max(1e-12);
            [first - d, first + d]
        });
        if log {
            y = y.map(f64::log10);
        }
        Some(Self { x, y, log })
    }

    /// Place of a point: from the left and from the top, 0 to 1.
    fn place(&self, [x, y]: [f64; 2]) -> Option<[f32; 2]> {
        let y = if self.log { y.log10() } else { y };
        let share = |v: f64, [a, b]: [f64; 2]| ((v - a) / (b - a)) as f32;
        let at = [share(x, self.x), 1.0 - share(y, self.y)];
        at.iter().all(|v| v.is_finite()).then_some(at)
    }

    /// Place from the top and text of the marks of the values.
    fn marks(&self) -> Vec<(f32, String)> {
        let [low, high] = self.y;
        let at = |v: f64| 1.0 - ((v - low) / (high - low)) as f32;
        let text = |v: f64| {
            if self.log {
                number(10f64.powf(v))
            } else {
                number(v)
            }
        };
        ticks(low, high, 4)
            .into_iter()
            .map(|v| (at(v), text(v)))
            .collect()
    }
}

/// Colour of curve number `k`.
fn color(k: usize, cx: &App) -> Hsla {
    let t = cx.theme();
    [t.chart_1, t.chart_2, t.chart_3, t.chart_4, t.chart_5][k % 5]
}

/// A plot with marks, legend and the ends of the axis below.
pub fn plot(
    id: SharedString,
    title: &str,
    axis: &str,
    curves: Vec<Curve>,
    log: bool,
    cx: &App,
) -> impl IntoElement + use<> {
    let muted = cx.theme().muted_foreground;
    let border = cx.theme().border;
    let scales = Scales::new(&curves, log);
    let colors: Vec<Hsla> = (0..curves.len()).map(|k| color(k, cx)).collect();
    let legend: Vec<_> = (curves.iter().zip(&colors))
        .filter(|(c, _)| !c.name.is_empty())
        .map(|(c, color)| {
            h_flex()
                .gap_1()
                .text_xs()
                .child(div().w(px(12.0)).h(px(2.0)).bg(*color))
                .child(c.name.clone())
        })
        .collect();
    let marks = scales.as_ref().map(Scales::marks).unwrap_or_default();
    let ends = scales.as_ref().map(|s| s.x.map(number));
    let labels: Vec<_> = marks
        .iter()
        .map(|(y, text)| {
            div()
                .absolute()
                .right(px(4.0))
                .top(gpui_kit::relative(*y))
                .mt(px(-7.0))
                .child(text.clone())
        })
        .collect();
    let lines = canvas(
        |_, _, _| {},
        move |b, (), window, _| {
            let Some(scales) = scales else { return };
            for (y, _) in &marks {
                let at = b.origin + point(px(0.0), b.size.height * *y);
                window.paint_quad(fill(Bounds::new(at, size(b.size.width, px(1.0))), border));
            }
            for (c, color) in curves.iter().zip(colors) {
                let mut path = PathBuilder::stroke(px(1.5));
                let (mut pen, mut pieces) = (false, 0);
                for p in &c.points {
                    let Some([x, y]) = scales.place(*p) else {
                        pen = false;
                        continue;
                    };
                    let at = b.origin + point(b.size.width * x, b.size.height * y);
                    if pen {
                        path.line_to(at);
                        pieces += 1;
                    } else {
                        path.move_to(at);
                    }
                    pen = true;
                }
                if pieces > 0
                    && let Ok(path) = path.build()
                {
                    window.paint_path(path, color);
                }
            }
        },
    );
    v_flex()
        .id(id)
        .test_support()
        .role(Role::Image)
        .aria_label(format!("Plot: {title}"))
        .gap_1()
        .child(
            h_flex()
                .gap_3()
                .flex_wrap()
                .child(div().text_sm().child(title.to_string()))
                .children(legend),
        )
        .child(
            h_flex()
                .h(px(150.0))
                .items_stretch()
                .text_xs()
                .child(
                    div()
                        .relative()
                        .w(px(64.0))
                        .text_color(muted)
                        .children(labels),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .border_l_1()
                        .border_b_1()
                        .border_color(border)
                        .child(lines.size_full()),
                ),
        )
        .children(ends.map(|[a, b]| {
            h_flex()
                .pl(px(64.0))
                .justify_between()
                .text_xs()
                .text_color(muted)
                .child(a)
                .child(axis.to_string())
                .child(b)
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(points: &[[f64; 2]]) -> Curve {
        let points = points.to_vec();
        Curve {
            name: String::new(),
            points,
        }
    }

    #[test]
    fn points_keep_their_distances() {
        let c = [
            curve(&[[0.0, 1.0], [1.0, 3.0]]),
            curve(&[[4.0, f64::NAN], [10.0, 2.0]]),
        ];
        let s = Scales::new(&c, false).unwrap();
        assert_eq!((s.x, s.y), ([0.0, 10.0], [1.0, 3.0]));
        assert_eq!(s.place([5.0, 1.0]), Some([0.5, 1.0]));
        assert_eq!(s.place([4.0, f64::NAN]), None);
    }

    #[test]
    fn logarithms_leave_out_what_they_cannot_show() {
        let c = [curve(&[[0.0, 0.0], [1.0, 1e-2], [2.0, 1e-6]])];
        let s = Scales::new(&c, true).unwrap();
        assert_eq!(s.x, [1.0, 2.0]);
        assert!(s.place([0.0, 0.0]).is_none());
        let [_, y] = s.place([1.5, 1e-4]).unwrap();
        assert!((y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn nothing_and_constants() {
        assert_eq!(Scales::new(&[], false), None);
        assert_eq!(Scales::new(&[curve(&[[1.0, 1.0]])], false), None);
        let s = Scales::new(&[curve(&[[0.0, 2.0], [1.0, 2.0]])], false).unwrap();
        assert_eq!(s.place([0.0, 2.0]), Some([0.0, 0.5]));
        assert!(Scales::new(&[curve(&[[0.0, 0.0], [1.0, 0.0]])], false).is_some());
    }
}
