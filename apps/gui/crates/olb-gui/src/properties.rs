// SPDX-License-Identifier: GPL-3.0-or-later
//! Controls for the properties of a processor, built from their forms.

use crate::analysis::Analysis;
use crate::picture::number;
use crate::transfer::Opacity;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{ActiveTheme as _, IndexPath, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AnyElement, AppContext as _, Context, Entity, IntoElement, Render, SharedString, Subscription,
    Window, div, prelude::*, px,
};
use olb_view::net::{Form, Id, Property};

enum Control {
    Switch,
    Slider(Entity<SliderState>),
    Input(Entity<InputState>),
    Choice(Entity<SelectState<Vec<SharedString>>>),
    Opacity(Entity<Opacity>),
}

/// The controls of one processor.
pub struct Properties {
    analysis: Entity<Analysis>,
    id: Id,
    controls: Vec<(&'static str, Form, Control)>,
    /// What each control shows; the network may change elsewhere.
    known: Vec<Option<Property>>,
    _subscriptions: Vec<Subscription>,
}

fn text(p: Option<Property>) -> String {
    match p {
        Some(Property::Number(v)) => format!("{v}"),
        Some(Property::Whole(v)) => format!("{v}"),
        Some(Property::Text(v)) => v,
        _ => String::new(),
    }
}

/// A name as people write it.
pub fn label(name: &str) -> String {
    let words = name.replace('_', " ");
    let mut letters = words.chars();
    let first = letters.next().map(|c| c.to_uppercase().to_string());
    first.unwrap_or_default() + letters.as_str()
}

impl Properties {
    /// For a processor of the network.
    pub fn new(
        analysis: Entity<Analysis>,
        id: Id,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut subscriptions =
            vec![
                cx.observe_in(&analysis, window, |this: &mut Self, _, window, cx| {
                    this.follow(window, cx);
                    cx.notify();
                }),
            ];
        let kind = analysis.read(cx).net().node(id).map(|n| n.kind);
        let mut controls = Vec::new();
        let mut known = Vec::new();
        for &(name, form) in kind.map_or(&[][..], |k| k.properties()) {
            let value = analysis.read(cx).net().get(id, name);
            let before = value.clone();
            let control = match form {
                Form::Switch(_) => Control::Switch,
                Form::Number(_, [low, high]) if high - low <= 10.0 => {
                    let Some(Property::Number(v)) = value else {
                        continue;
                    };
                    let state = SliderState::new().min(low as f32).max(high as f32);
                    let state = state.step((high - low) as f32 / 200.0);
                    let state = cx.new(|_| state.default_value(v as f32));
                    subscriptions.push(cx.subscribe(&state, move |this, _, e, cx| {
                        if let SliderEvent::Change(v) = e {
                            this.set(name, Property::Number(f64::from(v.start())), cx);
                        }
                    }));
                    Control::Slider(state)
                }
                Form::Number(..) | Form::Whole(..) | Form::Text => {
                    let state = cx.new(|cx| InputState::new(window, cx).default_value(text(value)));
                    subscriptions.push(cx.subscribe(&state, move |this, state, e, cx| {
                        if matches!(e, InputEvent::Change) {
                            let typed = state.read(cx).value();
                            let value = match form {
                                Form::Whole(..) => typed.parse().ok().map(Property::Whole),
                                Form::Text => Some(Property::Text(typed.to_string())),
                                _ => typed.parse().ok().map(Property::Number),
                            };
                            // half a number is not an error yet
                            if let Some(value) = value {
                                this.set(name, value, cx);
                            }
                        }
                    }));
                    Control::Input(state)
                }
                Form::Choice(all) => {
                    let now = text(value);
                    let at = all.iter().position(|a| *a == now).unwrap_or(0);
                    let names: Vec<SharedString> = all.iter().map(|n| label(n).into()).collect();
                    let at = Some(IndexPath::new(at));
                    let state = cx.new(|cx| SelectState::new(names, at, window, cx));
                    subscriptions.push(cx.subscribe(&state, move |this, _, e, cx| {
                        let SelectEvent::Confirm(Some(chosen)) = e else {
                            return;
                        };
                        if let Some(v) = all.iter().find(|n| label(n) == chosen.as_ref()) {
                            this.set(name, Property::Text(v.to_string()), cx);
                        }
                    }));
                    Control::Choice(state)
                }
                Form::Opacity => {
                    let analysis = analysis.clone();
                    Control::Opacity(cx.new(|_| Opacity::new(analysis, id, name)))
                }
            };
            controls.push((name, form, control));
            known.push(before);
        }
        Self {
            analysis,
            id,
            controls,
            known,
            _subscriptions: subscriptions,
        }
    }

    /// The processor.
    pub fn id(&self) -> Id {
        self.id
    }

    /// Show the values of the network where they are not those of the controls.
    fn follow(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        for k in 0..self.controls.len() {
            let (name, form, control) = &self.controls[k];
            let now = self.analysis.read(cx).net().get(self.id, name);
            if now.is_none() || now == self.known[k] {
                continue;
            }
            self.known[k] = now.clone();
            match (control, form) {
                (Control::Slider(state), _) => {
                    if let Some(Property::Number(v)) = now {
                        state.update(cx, |s, cx| s.set_value(v as f32, window, cx));
                    }
                }
                (Control::Input(state), _) => {
                    state.update(cx, |s, cx| s.set_value(text(now), window, cx));
                }
                (Control::Choice(state), Form::Choice(all)) => {
                    let now = text(now);
                    let at = all.iter().position(|a| *a == now).map(IndexPath::new);
                    state.update(cx, |s, cx| s.set_selected_index(at, window, cx));
                }
                _ => {}
            }
        }
    }

    fn set(&mut self, name: &'static str, value: Property, cx: &mut Context<Self>) {
        if let Some(k) = self.controls.iter().position(|c| c.0 == name) {
            self.known[k] = Some(value.clone());
        }
        self.analysis
            .update(cx, |a, cx| a.set(self.id, name, value, cx));
    }

    fn control(&self, name: &'static str, control: &Control, cx: &Context<Self>) -> AnyElement {
        let value = self.analysis.read(cx).net().get(self.id, name);
        let id = SharedString::from(format!("{name}-{}", self.id));
        let title = label(name);
        match control {
            Control::Switch => Switch::new(id)
                .small()
                .accessibility_label(title)
                .checked(value == Some(Property::Switch(true)))
                .on_change(cx.listener(move |this, on: &bool, _, cx| {
                    this.set(name, Property::Switch(*on), cx);
                }))
                .into_any_element(),
            Control::Slider(state) => {
                let shown = match value {
                    Some(Property::Number(v)) => number(v),
                    _ => String::new(),
                };
                h_flex()
                    .gap_2()
                    .flex_1()
                    .child(Slider::new(state).accessibility_label(title).flex_1())
                    .child(div().w(px(46.0)).text_xs().child(shown))
                    .into_any_element()
            }
            Control::Input(state) => Input::new(state)
                .id(id)
                .aria_label(title)
                .small()
                .into_any_element(),
            Control::Choice(state) => Select::new(state)
                .id(id)
                .accessibility_label(title)
                .small()
                .into_any_element(),
            Control::Opacity(editor) => editor.clone().into_any_element(),
        }
    }

    /// Fields that have no effect now are left out.
    fn matters(&self, name: &str, cx: &Context<Self>) -> bool {
        let net = self.analysis.read(cx).net();
        match name {
            "from" | "to" => net.get(self.id, "fixed") == Some(Property::Switch(true)),
            _ => true,
        }
    }
}

impl Render for Properties {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let shown = self.controls.iter().filter(|c| self.matters(c.0, cx));
        let rows: Vec<_> = shown
            .map(|(name, form, control)| {
                let name_of = div().w(px(76.0)).text_sm().text_color(muted);
                let control = self.control(name, control, cx);
                if *form == Form::Opacity {
                    return v_flex()
                        .gap_1()
                        .child(name_of.child(label(name)))
                        .child(control);
                }
                h_flex()
                    .gap_2()
                    .child(name_of.child(label(name)))
                    .child(div().flex_1().min_w_0().child(control))
            })
            .collect();
        let problem = self.analysis.read(cx).problem(self.id).map(String::from);
        v_flex()
            .gap_2()
            .children(rows)
            .children(problem.map(|p| div().text_sm().text_color(cx.theme().danger).child(p)))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn labels() {
        assert_eq!(super::label("cool_warm"), "Cool warm");
        assert_eq!(super::label(""), "");
    }
}
