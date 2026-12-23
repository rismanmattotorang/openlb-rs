// SPDX-License-Identifier: GPL-3.0-or-later
//! A plane of the flow with its legend and the value under the pointer.

use crate::picture::{Picture, contained, control, legend, number};
use crate::store::Store;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::component::{ActiveTheme as _, IndexPath, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Bounds, Context, Entity, IntoElement, MouseMoveEvent, ObjectFit, Pixels,
    Render, Role, SharedString, Subscription, Task, Window, canvas, div, img, prelude::*,
};
use olb_view::color::color_range;
use olb_view::{Grid, Map, Points, Quantity, Scalar, Slice};
use std::sync::Arc;

const AXES: [&str; 3] = ["x", "y", "z"];
type Names = Vec<SharedString>;

/// What the plane shows.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    quantity: Quantity,
    axis: usize,
    /// Place on the axis, 0 to 1.
    place: f32,
    /// `None`: blue to red for quantities with a sign, else viridis.
    map: Option<Map>,
    /// Ends of the colours; `None` follows the values.
    range: [Option<f32>; 2],
}

struct Shown {
    settings: Settings,
    points: Points,
    step: u64,
    time: f64,
    index: usize,
    slice: Slice,
    map: Map,
    range: [f32; 2],
}

/// The view.
pub struct Plane {
    store: Entity<Store>,
    settings: Settings,
    quantity: Entity<SelectState<Names>>,
    axis: Entity<SelectState<Names>>,
    map: Entity<SelectState<Names>>,
    place: Entity<SliderState>,
    ends: [Entity<InputState>; 2],
    /// The last quantity, so that moving the plane does not compute it again.
    field: Option<(Arc<Grid>, Quantity, Arc<Scalar>)>,
    shown: Option<Shown>,
    picture: Picture,
    pointer: Option<[f32; 2]>,
    bounds: Bounds<Pixels>,
    work: Option<Task<()>>,
    again: bool,
    _subscriptions: Vec<Subscription>,
}

fn shown_at(s: &Shown) -> String {
    match (s.step, s.time) {
        // from a file
        (0, 0.0) => format!(
            "{} points",
            s.points.size.map(|n| n.to_string()).join(" × ")
        ),
        (step, t) if t.is_nan() => format!("step {step}"),
        (step, t) => format!("step {step}, {} s", number(t)),
    }
}

impl Plane {
    /// A view of the selected run.
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut names = |all: Vec<&'static str>, first: usize, cx: &mut Context<Self>| {
            let all: Names = all.into_iter().map(SharedString::from).collect();
            cx.new(|cx| SelectState::new(all, Some(IndexPath::new(first)), window, cx))
        };
        let quantity = names(Quantity::ALL.map(Quantity::name).to_vec(), 0, cx);
        let axis = names(AXES.to_vec(), 2, cx);
        let maps = std::iter::once("Automatic colours").chain(Map::ALL.map(Map::name));
        let map = names(maps.collect(), 0, cx);
        let slider = SliderState::new().min(0.0).max(1.0).step(0.005);
        let place = cx.new(|_| slider.default_value(0.5));
        let mut subscriptions = vec![cx.observe(&store, |this: &mut Self, _, cx| this.refresh(cx))];
        subscriptions.push(cx.subscribe(&quantity, |this, _, e, cx| {
            let SelectEvent::Confirm(Some(name)) = e else {
                return;
            };
            let q = Quantity::ALL
                .into_iter()
                .find(|q| q.name() == name.as_ref());
            this.change(cx, |s| s.quantity = q.unwrap_or(s.quantity));
        }));
        subscriptions.push(cx.subscribe(&axis, |this, _, e, cx| {
            let SelectEvent::Confirm(Some(name)) = e else {
                return;
            };
            let axis = AXES.iter().position(|a| *a == name.as_ref());
            this.change(cx, |s| s.axis = axis.unwrap_or(s.axis));
        }));
        subscriptions.push(cx.subscribe(&map, |this, _, e, cx| {
            let SelectEvent::Confirm(Some(name)) = e else {
                return;
            };
            let map = Map::ALL.into_iter().find(|m| m.name() == name.as_ref());
            this.change(cx, |s| s.map = map);
        }));
        subscriptions.push(cx.subscribe(&place, |this, _, e: &SliderEvent, cx| {
            if let SliderEvent::Change(v) = e {
                let v = v.start();
                this.change(cx, |s| s.place = v);
            }
        }));
        let ends = [(0, "lowest"), (1, "highest")].map(|(k, name): (usize, _)| {
            let state = cx.new(|cx| InputState::new(window, cx).placeholder(name));
            subscriptions.push(cx.subscribe(&state, move |this, state, e, cx| {
                if matches!(e, InputEvent::Change) {
                    let typed: Option<f32> = state.read(cx).value().trim().parse().ok();
                    this.change(cx, |s| s.range[k] = typed.filter(|v| v.is_finite()));
                }
            }));
            state
        });
        let mut plane = Self {
            store,
            settings: Settings {
                quantity: Quantity::Speed,
                axis: 2,
                place: 0.5,
                map: None,
                range: [None; 2],
            },
            quantity,
            axis,
            map,
            place,
            ends,
            field: None,
            shown: None,
            picture: Picture::default(),
            pointer: None,
            bounds: Bounds::default(),
            work: None,
            again: false,
            _subscriptions: subscriptions,
        };
        plane.refresh(cx);
        plane
    }

    fn change(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut Settings)) {
        f(&mut self.settings);
        self.refresh(cx);
    }

    /// Show another quantity.
    pub fn show(&mut self, quantity: Quantity, cx: &mut Context<Self>) {
        self.change(cx, |s| s.quantity = quantity);
    }

    /// Paint in the background; one picture at a time.
    fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(grid) = self.store.read(cx).picture().cloned() else {
            if self.shown.take().is_some() {
                self.picture.clear(cx);
                self.field = None;
            }
            cx.notify();
            return;
        };
        if self.work.is_some() {
            self.again = true;
            return;
        }
        let settings = self.settings;
        let known = self.field.clone();
        let known = known.filter(|(g, q, _)| Arc::ptr_eq(g, &grid) && *q == settings.quantity);
        let work = cx.background_spawn(async move {
            let field = known.map(|k| k.2);
            let field = field.unwrap_or_else(|| Arc::new(settings.quantity.of(&grid)));
            let points = grid.points;
            let axis = if points.is_flat() { 2 } else { settings.axis };
            let last = points.size[axis].saturating_sub(1);
            let index = (settings.place * last as f32).round() as usize;
            let slice = Slice::new(&field, axis, index)?;
            let signed = settings.quantity.is_signed();
            let map = settings.map;
            let map = map.unwrap_or(if signed { Map::CoolWarm } else { Map::Viridis });
            let range = color_range(field.range, signed && map == Map::CoolWarm);
            let range = [0, 1].map(|k| settings.range[k].unwrap_or(range[k]));
            // also when only one end is given and lies beyond the values
            let range = color_range(range, false);
            let longest = slice.size[0].max(slice.size[1]).max(1);
            let image = slice
                .paint(map, range)
                .enlarged(1200usize.div_ceil(longest));
            let shown = Shown {
                settings,
                points,
                step: grid.step,
                time: grid.time,
                index,
                slice,
                map,
                range,
            };
            Some((shown, image, (grid, settings.quantity, field)))
        });
        self.work = Some(cx.spawn(async move |this, cx| {
            let done = work.await;
            let _ = this.update(cx, |this, cx| {
                this.work = None;
                if let Some((shown, image, field)) = done {
                    this.picture.replace(image, cx);
                    (this.shown, this.field) = (Some(shown), Some(field));
                    cx.notify();
                }
                if std::mem::take(&mut this.again) {
                    this.refresh(cx);
                }
            });
        }));
    }

    /// Position and value under the pointer.
    fn probe(&self) -> Option<String> {
        let shown = self.shown.as_ref()?;
        let [x, y] = self.pointer?;
        let ([i, j], v) = shown.slice.at(x, y)?;
        let mut r = [shown.index as f32; 3];
        r[shown.slice.axes[0]] = i as f32;
        r[shown.slice.axes[1]] = j as f32;
        let at = shown.points.position(r).map(number).join(", ");
        let q = shown.settings.quantity;
        Some(if v.is_nan() {
            format!("({at}) m: solid")
        } else {
            format!("({at}) m: {} {}", number(f64::from(v)), q.unit())
        })
    }

    fn picture(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let shape = self.picture.size().map(|n| n as f32);
        let this = cx.entity().downgrade();
        let measure = canvas(
            move |b, _, cx| {
                let _ = this.update(cx, |this, _| this.bounds = contained(b, shape));
            },
            |_, _, _, _| {},
        );
        div()
            .id("plane")
            .role(Role::Image)
            .aria_label("Plane of the flow")
            .test_support()
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .children(
                // absolute, so that the size of the image does not push the others away
                self.picture
                    .image()
                    .map(|i| img(i).absolute().size_full().object_fit(ObjectFit::Contain)),
            )
            .child(measure.absolute().size_full())
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                let at = e.position - this.bounds.origin;
                let size = this.bounds.size;
                this.pointer = Some([at.x / size.width, at.y / size.height]);
                cx.notify();
            }))
            .on_hover(cx.listener(|this, inside: &bool, _, cx| {
                if !inside {
                    this.pointer = None;
                    cx.notify();
                }
            }))
    }
}

impl Render for Plane {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let flat = self.shown.as_ref().is_none_or(|s| s.points.is_flat());
        let tools = h_flex()
            .flex_none()
            .gap_3()
            .p_2()
            .flex_wrap()
            .child(control(
                170.0,
                Select::new(&self.quantity)
                    .id("quantity")
                    .accessibility_label("Quantity")
                    .small(),
            ))
            .child(control(
                170.0,
                Select::new(&self.map)
                    .id("map")
                    .accessibility_label("Colours")
                    .small(),
            ))
            .children([0, 1].map(|k| {
                let name = ["Lowest colour", "Highest colour"][k];
                let input = Input::new(&self.ends[k]).id(("end", k)).small();
                control(80.0, input.aria_label(name))
            }))
            .when(!flat, |t| {
                t.child("normal to")
                    .child(control(
                        70.0,
                        Select::new(&self.axis)
                            .id("axis")
                            .accessibility_label("Axis")
                            .small(),
                    ))
                    .child(control(
                        200.0,
                        Slider::new(&self.place).accessibility_label("Place of the plane"),
                    ))
            });
        let state = match (&self.shown, self.probe()) {
            (_, Some(probe)) => probe,
            (Some(s), None) => shown_at(s),
            (None, None) => "The picture appears as soon as a run computes.".into(),
        };
        v_flex()
            .size_full()
            .child(tools)
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .p_2()
                    .gap_3()
                    .items_stretch()
                    .child(self.picture(cx))
                    .children(self.shown.as_ref().map(|s| {
                        let q = s.settings.quantity;
                        legend(s.map, s.range, format!("{}, {}", q.name(), q.unit()), cx)
                    })),
            )
            .child(
                div()
                    .id("plane-state")
                    .role(Role::Status)
                    .aria_label(state.clone())
                    .test_support()
                    .px_2()
                    .py_1()
                    .text_sm()
                    .text_color(cx.theme().muted_foreground)
                    .child(state),
            )
    }
}
