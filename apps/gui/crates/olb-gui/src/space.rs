// SPDX-License-Identifier: GPL-3.0-or-later
//! The flow in space: turn with the left button, move with the right one, zoom with the
//! wheel.

use crate::analysis::Analysis;
use crate::picture::number;
use crate::properties::Properties;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::button::Button;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{ActiveTheme as _, Sizable as _, WindowExt as _, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Context, Div, Entity, IntoElement, KeyDownEvent, MouseButton, MouseMoveEvent,
    ObjectFit, Pixels, Point, Render, Rgba, Role, ScrollEvent, SharedString, Subscription, Task,
    Window, canvas, div, img, prelude::*, px, relative,
};
use olb_view::Camera;
use olb_view::net::{Id, Kind, Type};

/// The view.
pub struct Space {
    analysis: Entity<Analysis>,
    /// Controls of the quantity and of all layers.
    panels: Vec<(Id, Kind, Entity<Properties>)>,
    clip: [Entity<SliderState>; 3],
    last: Option<Point<Pixels>>,
    height: f32,
    _work: Task<()>,
    _subscriptions: Vec<Subscription>,
}

impl Space {
    /// A look at the network.
    pub fn new(analysis: Entity<Analysis>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut subscriptions = vec![cx.observe_in(&analysis, window, |this, _, window, cx| {
            this.arrange(window, cx);
            cx.notify();
        })];
        let clip = std::array::from_fn(|axis| {
            let state = SliderState::new().min(0.0).max(1.0).step(0.01);
            let state = cx.new(|_| state.default_value(0.0..1.0));
            subscriptions.push(cx.subscribe(&state, move |this: &mut Self, _, e, cx| {
                if let SliderEvent::Change(v) = e {
                    let part = [v.start(), v.end()];
                    this.analysis.update(cx, |a, cx| a.cut(axis, part, cx));
                }
            }));
            state
        });
        let mut space = Self {
            analysis,
            panels: Vec::new(),
            clip,
            last: None,
            height: 1.0,
            _work: Task::ready(()),
            _subscriptions: subscriptions,
        };
        space.arrange(window, cx);
        space
    }

    /// One panel per quantity and layer of the network.
    fn arrange(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let nodes = self.analysis.read(cx).net().nodes();
        let of_interest = |k: Kind| k == Kind::Quantity || k.output() == Type::Layer;
        let now: Vec<(Id, Kind)> = nodes
            .filter(|n| of_interest(n.kind))
            .map(|n| (n.id, n.kind))
            .collect();
        if now
            .iter()
            .copied()
            .eq(self.panels.iter().map(|p| (p.0, p.1)))
        {
            return;
        }
        self.panels = now
            .into_iter()
            .map(|(id, kind)| {
                let analysis = self.analysis.clone();
                let panel = cx.new(|cx| Properties::new(analysis, id, window, cx));
                (id, kind, panel)
            })
            .collect();
    }

    fn camera(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut Camera)) {
        self.analysis.update(cx, |a, cx| a.look(cx, f));
    }

    fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let analysis = self.analysis.read(cx);
        let Some(png) = analysis.image().map(|i| i.png()) else {
            return;
        };
        let api = analysis.store().read(cx).api().clone();
        let saved = match png {
            Ok(png) => api.save("picture.png".into(), png, cx),
            Err(e) => Task::ready(Err(e)),
        };
        self._work = cx.spawn_in(window, async move |this, cx| {
            if let Err(e) = saved.await {
                let _ = this.update_in(cx, |_, window, cx| window.push_notification(e, cx));
            }
        });
    }

    /// Names and lengths at the ends of the three edges that start at the low corner.
    fn axes(&self, cx: &Context<Self>) -> Vec<Div> {
        let a = self.analysis.read(cx);
        let (Some(points), [w, h]) = (a.points(), a.picture().size()) else {
            return Vec::new();
        };
        let aspect = w as f32 / h.max(1) as f32;
        let (half, clip) = (points.half(), a.clip());
        let end = |d: usize, k: usize| half[d] * (2.0 * clip[d][k] - 1.0);
        let axes = (0..3).filter(|&d| half[d] > 0.0);
        let label = |d: usize| {
            let mut p = [end(0, 0), end(1, 0), end(2, 0)];
            p[d] = end(d, 1);
            let [x, y] = a.camera().project(p, aspect)?;
            let shown = x.abs() < 0.95 && y.abs() < 0.95;
            let share = clip[d][1] - clip[d][0];
            let length = points.spacing * (points.size[d] - 1) as f64 * f64::from(share);
            let [r, g, b] = olb_render::AXES[d];
            let text = format!("{}, {} m", ["x", "y", "z"][d], number(length));
            shown.then(|| {
                div()
                    .absolute()
                    .left(relative(0.5 + 0.5 * x))
                    .top(relative(0.5 - 0.5 * y))
                    .text_xs()
                    .text_color(Rgba { r, g, b, a: 1.0 })
                    .child(text)
            })
        };
        axes.filter_map(label).collect()
    }

    fn picture(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let analysis = self.analysis.clone();
        let this = cx.entity().downgrade();
        let measure = canvas(
            move |b, window, cx| {
                let scale = window.scale_factor();
                let pixels = |v: Pixels| (f32::from(v) * scale).round().max(0.0) as usize;
                let size = [pixels(b.size.width), pixels(b.size.height)];
                let _ = this.update(cx, |this, _| {
                    this.height = f32::from(b.size.height).max(1.0)
                });
                // not during the layout that asks for the size
                cx.defer(move |cx| analysis.update(cx, |a, cx| a.resize(size, scale, cx)));
            },
            |_, _, _, _| {},
        );
        let image = self.analysis.read(cx).picture().image();
        div()
            .id("space")
            .role(Role::Image)
            .aria_label(
                "Flow in space. Arrow keys turn it, with Shift they move it; plus and minus zoom.",
            )
            .test_support()
            .tab_index(0)
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .children(image.map(|i| img(i).size_full().object_fit(ObjectFit::Fill)))
            .child(measure.absolute().size_full())
            .children(self.axes(cx))
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                let before = this.last.replace(e.position);
                let (Some(before), Some(button)) = (before, e.pressed_button) else {
                    return;
                };
                let shift = e.modifiers.shift;
                let d = e.position - before;
                let (x, y) = (f32::from(d.x) / this.height, f32::from(d.y) / this.height);
                this.camera(cx, |c| match button {
                    MouseButton::Left if !shift => c.turn(-3.0 * x, 3.0 * y),
                    _ => c.shift(-x, y),
                });
            }))
            .on_scroll(cx.listener(|this, e: &ScrollEvent, _, cx| {
                let d = f32::from(e.delta.pixel_delta(px(16.0)).y);
                this.camera(cx, |c| c.zoom((-0.004 * d).exp()));
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| {
                let key = e.keystroke.key.as_str();
                let turn = 0.1;
                let step: fn(&mut Camera, f32) = match key {
                    "left" if e.keystroke.modifiers.shift => |c, t| c.shift(t, 0.0),
                    "right" if e.keystroke.modifiers.shift => |c, t| c.shift(-t, 0.0),
                    "up" if e.keystroke.modifiers.shift => |c, t| c.shift(0.0, -t),
                    "down" if e.keystroke.modifiers.shift => |c, t| c.shift(0.0, t),
                    "left" => |c, t| c.turn(-t, 0.0),
                    "right" => |c, t| c.turn(t, 0.0),
                    "up" => |c, t| c.turn(0.0, t),
                    "down" => |c, t| c.turn(0.0, -t),
                    "+" | "=" => |c, t| c.zoom(1.0 - t),
                    "-" => |c, t| c.zoom(1.0 + t),
                    _ => return,
                };
                cx.stop_propagation();
                this.camera(cx, |c| step(c, turn));
            }))
    }

    fn side(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let border = cx.theme().border;
        let analysis = self.analysis.read(cx);
        let panels: Vec<_> = self
            .panels
            .iter()
            .map(|(id, kind, panel)| {
                let id = *id;
                let layer = kind.output() == Type::Layer;
                let shown = !layer || analysis.is_shown(id);
                let switch = layer.then(|| {
                    Switch::new(SharedString::from(format!("show-{id}")))
                        .small()
                        .accessibility_label(format!("Show {}", kind.name()))
                        .checked(shown)
                        .on_change(cx.listener(move |this, on: &bool, _, cx| {
                            this.analysis.update(cx, |a, cx| a.show(id, *on, cx));
                        }))
                });
                v_flex()
                    .gap_2()
                    .p_3()
                    .border_b_1()
                    .border_color(border)
                    .child(
                        h_flex()
                            .justify_between()
                            .child(kind.name())
                            .children(switch),
                    )
                    .when(shown, |v| v.child(panel.clone()))
            })
            .collect();
        let cut = |k: usize| {
            let name = ["x", "y", "z"][k];
            h_flex().gap_2().child(div().w(px(20.0)).child(name)).child(
                Slider::new(&self.clip[k])
                    .accessibility_label(format!("Shown part along {name}"))
                    .flex_1(),
            )
        };
        v_flex()
            .w(px(290.0))
            .h_full()
            .border_l_1()
            .border_color(border)
            .children(panels)
            .child(
                v_flex()
                    .p_3()
                    .gap_2()
                    .child("Shown part")
                    .children([0, 1, 2].map(cut)),
            )
            .overflow_y_scrollbar()
    }
}

impl Render for Space {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let a = self.analysis.read(cx);
        let problem = (a.net().nodes())
            .filter(|n| a.is_shown(n.id) || n.kind == Kind::View || n.kind == Kind::Source)
            .find_map(|n| Some(format!("{}: {}", n.kind.name(), a.problem(n.id)?)));
        let state = problem.unwrap_or_else(|| {
            let size = a
                .points()
                .map(|p| p.size.map(|n| n.to_string()).join(" × "));
            format!("{} points. {}", size.unwrap_or("0".into()), a.device())
        });
        v_flex()
            .size_full()
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .items_stretch()
                    .child(self.picture(cx))
                    .child(self.side(cx)),
            )
            .child(
                h_flex()
                    .justify_between()
                    .px_2()
                    .py_1()
                    .border_t_1()
                    .border_color(cx.theme().border)
                    .child(
                        div()
                            .id("space-state")
                            .role(Role::Status)
                            .aria_label(state.clone())
                            .test_support()
                            .text_sm()
                            .text_color(cx.theme().muted_foreground)
                            .child(state),
                    )
                    .child(
                        Button::new("save-picture")
                            .small()
                            .label("Save picture…")
                            .on_click(cx.listener(|this, _, window, cx| this.save(window, cx))),
                    )
                    .child(
                        Button::new("reset-camera")
                            .small()
                            .label("Reset view")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.camera(cx, |c| *c = Camera::default());
                            })),
                    ),
            )
    }
}
