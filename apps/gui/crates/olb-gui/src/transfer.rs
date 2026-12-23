// SPDX-License-Identifier: GPL-3.0-or-later
//! Editor for the opacity of a volume: click for a new point, drag to move it, right click
//! to remove it.

use crate::analysis::Analysis;
use crate::picture::color;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::ActiveTheme as _;
use gpui_kit::{
    Bounds, Context, Entity, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, PathBuilder, Pixels, Point, Render, Role, Window, canvas, div, fill, point,
    prelude::*, px, size,
};
use olb_view::net::{Id, Property};
use olb_view::{Map, Transfer};

/// The editor of one property.
pub struct Opacity {
    analysis: Entity<Analysis>,
    id: Id,
    name: &'static str,
    held: Option<usize>,
    /// The point that the keys move.
    chosen: usize,
    bounds: Bounds<Pixels>,
}

/// Distance in which a click takes a point, pixels.
const NEAR: f32 = 9.0;

impl Opacity {
    /// For a property of a processor.
    pub fn new(analysis: Entity<Analysis>, id: Id, name: &'static str) -> Self {
        Self {
            analysis,
            id,
            name,
            held: None,
            chosen: 0,
            bounds: Bounds::default(),
        }
    }

    fn transfer(&self, cx: &Context<Self>) -> Transfer {
        let points = match self.analysis.read(cx).net().get(self.id, self.name) {
            Some(Property::Points(p)) => p,
            _ => Vec::new(),
        };
        Transfer::new(self.map(cx), &points)
    }
    fn map(&self, cx: &Context<Self>) -> Map {
        match self.analysis.read(cx).net().get(self.id, "map") {
            Some(Property::Text(m)) => {
                let known = |k: &Map| serde_json::to_value(k).is_ok_and(|v| v == *m);
                Map::ALL.into_iter().find(known).unwrap_or_default()
            }
            _ => Map::default(),
        }
    }
    fn set(&self, t: &Transfer, cx: &mut Context<Self>) {
        let value = Property::Points(t.points().to_vec());
        self.analysis
            .update(cx, |a, cx| a.set(self.id, self.name, value, cx));
        cx.notify();
    }

    /// Arrows move a point, Page Up and Page Down choose another one, Insert or plus adds one
    /// behind it, Delete removes it.
    fn key(&mut self, e: &KeyDownEvent, cx: &mut Context<Self>) {
        let mut t = self.transfer(cx);
        let last = t.points().len() - 1;
        let k = self.chosen.min(last);
        let [x, a] = t.points()[k];
        match e.keystroke.key.as_str() {
            "left" => t.set(k, x - 0.02, a),
            "right" => t.set(k, x + 0.02, a),
            "up" => t.set(k, x, a + 0.05),
            "down" => t.set(k, x, a - 0.05),
            "pageup" => self.chosen = k.saturating_sub(1),
            "pagedown" => self.chosen = (k + 1).min(last),
            "insert" | "+" | "=" => {
                let from = k.min(last - 1);
                let x = 0.5 * (t.points()[from][0] + t.points()[from + 1][0]);
                self.chosen = t.insert(x, t.opacity(x));
            }
            "delete" | "backspace" => {
                t.remove(k);
                self.chosen = k.saturating_sub(1);
            }
            _ => return,
        }
        cx.stop_propagation();
        self.set(&t, cx);
    }

    fn at(&self, p: Point<Pixels>) -> [f32; 2] {
        let d = p - self.bounds.origin;
        [
            d.x / self.bounds.size.width,
            1.0 - d.y / self.bounds.size.height,
        ]
    }
    fn nearest(&self, t: &Transfer, p: Point<Pixels>) -> Option<usize> {
        let (w, h) = (self.bounds.size.width, self.bounds.size.height);
        let [x, y] = self.at(p);
        let distance = |q: &[f32; 2]| f32::from(w * (q[0] - x)).hypot(f32::from(h * (q[1] - y)));
        let all = t.points().iter().map(distance).enumerate();
        let best = all.min_by(|a, b| a.1.total_cmp(&b.1))?;
        (best.1 < NEAR).then_some(best.0)
    }
}

impl Render for Opacity {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.transfer(cx);
        let map = t.map;
        let points = t.points().to_vec();
        let this = cx.entity().downgrade();
        let ink = cx.theme().foreground;
        let (chosen, accent) = (self.chosen.min(points.len() - 1), cx.theme().primary);
        let editor = canvas(
            move |b, _, cx| {
                let _ = this.update(cx, |this, _| this.bounds = b);
            },
            move |b, (), window, _| {
                let place = |[x, a]: [f32; 2]| {
                    b.origin + point(b.size.width * x, b.size.height * (1.0 - a))
                };
                let n = 64;
                for k in 0..n {
                    let x = k as f32 / n as f32;
                    let a = t.opacity(x + 0.5 / n as f32);
                    let part = size(b.size.width / n as f32 + px(1.0), b.size.height * a);
                    let bar = Bounds::new(place([x, a]), part);
                    window.paint_quad(fill(bar, color(map, x)));
                }
                let mut line = PathBuilder::stroke(px(1.5));
                for (k, p) in points.iter().enumerate() {
                    if k == 0 {
                        line.move_to(place(*p));
                    } else {
                        line.line_to(place(*p));
                    }
                }
                if let Ok(line) = line.build() {
                    window.paint_path(line, ink);
                }
                for (k, p) in points.iter().enumerate() {
                    let r = px(if k == chosen { 5.0 } else { 4.0 });
                    let ink = if k == chosen { accent } else { ink };
                    let dot = Bounds::new(place(*p) - point(r, r), size(r * 2.0, r * 2.0));
                    window.paint_quad(fill(dot, ink).corner_radii(r));
                }
            },
        );
        div()
            .id(("opacity", self.id))
            .role(Role::Image)
            .aria_label("Opacity over the values. Arrows move a point, Page Up and Down choose one, plus adds and Delete removes one.")
            .tab_index(0)
            .focus_visible(|s| s.border_color(accent))
            .on_key_down(cx.listener(|this, e, _, cx| this.key(e, cx)))
            .test_support()
            .h(px(90.0))
            .w_full()
            .border_1()
            .border_color(cx.theme().border)
            .child(editor.size_full())
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e: &MouseDownEvent, _, cx| {
                    let mut t = this.transfer(cx);
                    let held = this.nearest(&t, e.position).unwrap_or_else(|| {
                        let [x, a] = this.at(e.position);
                        t.insert(x, a)
                    });
                    this.held = Some(held);
                    this.chosen = held;
                    this.set(&t, cx);
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, e: &MouseDownEvent, _, cx| {
                    let mut t = this.transfer(cx);
                    if let Some(k) = this.nearest(&t, e.position) {
                        t.remove(k);
                        this.set(&t, cx);
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                if e.pressed_button != Some(MouseButton::Left) {
                    this.held = None;
                }
                if let Some(k) = this.held {
                    let mut t = this.transfer(cx);
                    let [x, a] = this.at(e.position);
                    t.set(k, x, a);
                    this.set(&t, cx);
                }
            }))
    }
}
