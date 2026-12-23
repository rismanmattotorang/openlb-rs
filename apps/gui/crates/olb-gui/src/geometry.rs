// SPDX-License-Identifier: GPL-3.0-or-later
//! The cells of a case before its run, plane by plane.

use crate::picture::Picture;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::button::Button;
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::component::{ActiveTheme as _, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Context, Entity, IntoElement, ObjectFit, Render, Rgba, Role, SharedString,
    Subscription, Window, div, img, prelude::*, px,
};
use olb_view::protocol::{Geometry, Part};

/// The view.
pub struct Cells {
    geometry: Option<Geometry>,
    axis: usize,
    place: Entity<SliderState>,
    picture: Picture,
    _subscription: Subscription,
}

impl Cells {
    /// Nothing to see yet.
    pub fn new(cx: &mut Context<Self>) -> Self {
        let place = SliderState::new().min(0.0).max(1.0).step(0.005);
        let place = cx.new(|_| place.default_value(0.5));
        let moved = cx.subscribe(&place, |this: &mut Self, _, e: &SliderEvent, cx| {
            if matches!(e, SliderEvent::Change(_)) {
                this.paint(cx);
            }
        });
        Self {
            geometry: None,
            axis: 2,
            place,
            picture: Picture::default(),
            _subscription: moved,
        }
    }

    /// Show another geometry, or none.
    pub fn show(&mut self, geometry: Option<Geometry>, cx: &mut Context<Self>) {
        self.geometry = geometry;
        self.paint(cx);
    }

    fn paint(&mut self, cx: &mut Context<Self>) {
        let place = self.place.read(cx).value().start();
        let image = self.geometry.as_ref().and_then(|g| {
            let axis = if g.points.is_flat() { 2 } else { self.axis };
            let last = g.points.size[axis].saturating_sub(1);
            let image = g.plane(axis, (place * last as f32).round() as usize)?;
            let longest = image.width.max(image.height).max(1);
            Some(image.enlarged(800usize.div_ceil(longest)))
        });
        match image {
            Some(i) => self.picture.replace(i, cx),
            None => self.picture.clear(cx),
        }
        cx.notify();
    }
}

impl Render for Cells {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(g) = &self.geometry else {
            return div().into_any_element();
        };
        let legend = Part::ALL
            .into_iter()
            .filter(|p| g.parts.contains(p))
            .map(|p| {
                let [r, g, b] = p.color().map(|c| f32::from(c) / 255.0);
                h_flex()
                    .gap_1()
                    .text_xs()
                    .child(div().size(px(10.0)).bg(Rgba { r, g, b, a: 1.0 }))
                    .child(p.name())
            });
        let legend: Vec<_> = legend.collect();
        let said = format!(
            "Cells: {}",
            g.points.size.map(|n| n.to_string()).join(" × ")
        );
        let axes = (!g.points.is_flat()).then(|| {
            let axes = ["x", "y", "z"].into_iter().enumerate().map(|(k, name)| {
                Button::new(SharedString::from(format!("cells-{name}")))
                    .small()
                    .label(name)
                    .selected(self.axis == k)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.axis = k;
                        this.paint(cx);
                    }))
            });
            let slider = Slider::new(&self.place).accessibility_label("Place of the plane");
            h_flex()
                .gap_2()
                .children(axes.collect::<Vec<_>>())
                .child(slider.flex_1())
        });
        v_flex()
            .gap_2()
            .child(
                div()
                    .id("cells")
                    .role(Role::Image)
                    .aria_label(said)
                    .test_support()
                    .h(px(200.0))
                    .w_full()
                    .bg(cx.theme().muted)
                    .children(
                        self.picture
                            .image()
                            .map(|i| img(i).size_full().object_fit(ObjectFit::Contain)),
                    ),
            )
            .children(axes)
            .child(h_flex().gap_3().flex_wrap().children(legend))
            .into_any_element()
    }
}
