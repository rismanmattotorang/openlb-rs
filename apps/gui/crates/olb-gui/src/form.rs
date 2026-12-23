// SPDX-License-Identifier: GPL-3.0-or-later
//! The usual values of a case as fields beside its text.

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Context, Entity, EventEmitter, IntoElement, Render, SharedString,
    Subscription, Window, div, prelude::*, px,
};
use olb_view::form::{Entry, FIELDS, read, set};

enum Control {
    Text(Entity<InputState>),
    Word(Entity<SelectState<Vec<SharedString>>>),
}

/// The text of the case after a change in the form.
pub struct Changed(pub String);

/// The fields. The text is the truth: the form reads it and gives back a changed one.
pub struct Form {
    text: String,
    controls: Vec<Control>,
    problem: Option<String>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<Changed> for Form {}

impl Form {
    /// Fields for no text yet.
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut subscriptions = Vec::new();
        let mut controls = Vec::new();
        for (k, f) in FIELDS.iter().enumerate() {
            controls.push(if let Entry::Word(words) = f.entry {
                let words = words.iter().map(|w| SharedString::from(*w)).collect();
                let state = cx.new(|cx| SelectState::new(words, None, window, cx));
                subscriptions.push(cx.subscribe_in(
                    &state,
                    window,
                    move |this: &mut Self, _, e: &SelectEvent<Vec<SharedString>>, window, cx| {
                        if let SelectEvent::Confirm(Some(word)) = e {
                            this.enter(k, word, window, cx);
                        }
                    },
                ));
                Control::Word(state)
            } else {
                let state = cx.new(|cx| InputState::new(window, cx));
                subscriptions.push(cx.subscribe_in(
                    &state,
                    window,
                    move |this: &mut Self, input, e: &InputEvent, window, cx| {
                        // while someone types, the value is not ready
                        if matches!(e, InputEvent::Blur | InputEvent::PressEnter { .. }) {
                            let new = input.read(cx).value().to_string();
                            this.enter(k, &new, window, cx);
                        }
                    },
                ));
                Control::Text(state)
            });
        }
        Self {
            text: String::new(),
            controls,
            problem: None,
            _subscriptions: subscriptions,
        }
    }

    /// Show the values of another text.
    pub fn show(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.text = text.to_string();
        let values = match read(text) {
            Ok(v) => v,
            Err(e) => {
                self.problem = Some(e);
                cx.notify();
                return;
            }
        };
        self.problem = None;
        for (control, v) in self.controls.iter().zip(values) {
            let v = SharedString::from(v.unwrap_or_default());
            match control {
                Control::Text(input) if input.read(cx).value() != v => {
                    input.update(cx, |i, cx| i.set_value(v, window, cx));
                }
                Control::Text(_) => {}
                Control::Word(s) => s.update(cx, |s, cx| s.set_selected_value(&v, window, cx)),
            }
        }
        cx.notify();
    }

    fn enter(&mut self, k: usize, new: &str, window: &mut Window, cx: &mut Context<Self>) {
        let old = read(&self.text)
            .ok()
            .and_then(|v| v.into_iter().nth(k))
            .flatten();
        if old.unwrap_or_default() == new.trim() {
            return;
        }
        match set(&self.text, &FIELDS[k], new) {
            Ok(text) => {
                self.show(&text, window, cx);
                cx.emit(Changed(text));
            }
            Err(e) => {
                self.problem = Some(e);
                cx.notify();
            }
        }
    }
}

impl Render for Form {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let rows = FIELDS.iter().zip(&self.controls).map(|(f, control)| {
            let id = SharedString::from(format!("field-{}", f.key));
            let control = match control {
                Control::Text(s) => Input::new(s)
                    .id(id)
                    .aria_label(f.name)
                    .small()
                    .into_any_element(),
                Control::Word(s) => {
                    let s = Select::new(s).id(id).accessibility_label(f.name);
                    s.small().into_any_element()
                }
            };
            h_flex()
                .gap_2()
                .text_sm()
                .child(div().w(px(112.0)).child(f.name))
                .child(div().flex_1().min_w_0().child(control))
                .child(div().w(px(38.0)).text_color(muted).child(f.unit))
        });
        let rows: Vec<_> = rows.collect();
        v_flex()
            .gap_1()
            .children(
                self.problem
                    .clone()
                    .map(|p| div().text_sm().text_color(cx.theme().danger).child(p)),
            )
            .children(rows)
    }
}
