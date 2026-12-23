// SPDX-License-Identifier: GPL-3.0-or-later
//! The text of a case, its cost, and the start of a run.

use crate::form::{Changed, Form};
use crate::geometry::Cells;
use crate::picture::{bytes, number};
use crate::store::Store;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Editor, EditorState, Input, InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::select::{Select, SelectState};
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Selectable as _, Sizable as _, h_flex, v_flex,
};
use gpui_kit::{
    AppContext as _, Context, Div, Entity, EventEmitter, IntoElement, Render, Role, SharedString,
    Subscription, Task, Window, div, prelude::*, px,
};
use olb_view::form::{FIELDS, Role as Body, add_surface, set};
use olb_view::protocol::{Check, Submission};
use std::time::Duration;

/// How long someone who types may pause before the form reads the text.
const TYPING: Duration = Duration::from_millis(300);
/// Units of surfaces, in m.
const UNITS: [(&str, f64); 4] = [("mm", 1e-3), ("cm", 1e-2), ("m", 1.0), ("inch", 0.0254)];

/// A run was started.
pub struct Started(pub u64);

/// The view.
pub struct Case {
    store: Entity<Store>,
    editor: Entity<EditorState>,
    resolution: Entity<InputState>,
    form: Entity<Form>,
    /// The field and the values of a series of runs.
    field: Entity<SelectState<Vec<SharedString>>>,
    values: Entity<InputState>,
    cells: Entity<Cells>,
    /// How surfaces come into the case.
    body: Body,
    unit: usize,
    /// The checkpoint to start from: another run.
    parent: Option<u64>,
    outcome: Option<Result<Check, String>>,
    busy: bool,
    _work: Task<()>,
    /// The form follows the text a moment later.
    _follow: Task<()>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<Started> for Case {}

impl Case {
    /// An empty case.
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let editor = cx.new(|cx| EditorState::new(window, cx).line_number(true));
        let resolution = cx.new(|cx| InputState::new(window, cx).placeholder("as in the text"));
        let form = cx.new(|cx| Form::new(window, cx));
        let names = FIELDS.iter().map(|f| f.name.into()).collect();
        let field = cx.new(|cx| SelectState::new(names, None, window, cx));
        let values = cx.new(|cx| InputState::new(window, cx).placeholder("0.1; 0.2; 0.4"));
        let cells = cx.new(Cells::new);
        // a check belongs to the text that was checked
        let subscriptions = vec![
            cx.subscribe_in(
                &editor,
                window,
                |this: &mut Self, _, e: &InputEvent, window, cx| {
                    this.typed(e, cx);
                    if matches!(e, InputEvent::Change) {
                        this.follow(window, cx);
                    }
                },
            ),
            cx.subscribe_in(&form, window, |this, _, Changed(text), window, cx| {
                this.take(text.clone(), window, cx);
            }),
            cx.subscribe(&resolution, |this, _, e: &InputEvent, cx| this.typed(e, cx)),
        ];
        Self {
            store,
            editor,
            resolution,
            form,
            field,
            values,
            cells,
            body: Body::Obstacle,
            unit: 0,
            parent: None,
            outcome: None,
            busy: false,
            _work: Task::ready(()),
            _follow: Task::ready(()),
            _subscriptions: subscriptions,
        }
    }

    fn typed(&mut self, e: &InputEvent, cx: &mut Context<Self>) {
        if matches!(e, InputEvent::Change) {
            self.forget(cx);
        }
    }

    /// The last check is about another case.
    fn forget(&mut self, cx: &mut Context<Self>) {
        if self.outcome.take().is_some() {
            self.cells.update(cx, |c, cx| c.show(None, cx));
            cx.notify();
        }
    }

    fn follow(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self._follow = cx.spawn_in(window, async move |this, cx| {
            cx.background_executor().timer(TYPING).await;
            let _ = this.update_in(cx, |this, window, cx| {
                let text = this.editor.read(cx).value();
                this.form.update(cx, |f, cx| f.show(&text, window, cx));
            });
        });
    }

    /// Another text from the form or a surface.
    fn take(&mut self, text: String, window: &mut Window, cx: &mut Context<Self>) {
        self.editor
            .update(cx, |e, cx| e.set_value(text, window, cx));
        self.forget(cx);
    }

    /// Show another text. A parent is the run whose checkpoint starts the new one.
    pub fn open(
        &mut self,
        text: String,
        parent: Option<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.form.update(cx, |f, cx| f.show(&text, window, cx));
        self.take(text, window, cx);
        self.parent = parent;
        cx.notify();
    }

    /// What would be sent.
    pub fn submission(&self, cx: &Context<Self>) -> Result<Submission, String> {
        let typed = self.resolution.read(cx).value();
        let typed = typed.trim();
        let number = typed
            .parse()
            .map_err(|_| "The resolution is a whole number.");
        Ok(Submission {
            case: self.editor.read(cx).value().to_string(),
            resolution: if typed.is_empty() {
                None
            } else {
                Some(number?)
            },
            parent: self.parent,
        })
    }

    /// Check the case and show its cells.
    pub fn check(&mut self, cx: &mut Context<Self>) {
        let sent = self.submission(cx);
        let failed = |e: String| (Task::ready(Err(e.clone())), Task::ready(Err(e)));
        let (check, cells) = match &sent {
            Ok(s) => self
                .store
                .update(cx, |store, cx| (store.check(s, cx), store.preview(s, cx))),
            Err(e) => failed(e.clone()),
        };
        self.busy = true;
        cx.notify();
        self._work = cx.spawn(async move |this, cx| {
            let outcome = check.await;
            let _ = this.update(cx, |this, cx| {
                this.busy = false;
                // the answer is about this text only
                if this.submission(cx) == sent {
                    this.outcome = Some(outcome);
                }
                cx.notify();
            });
            // the check has said already what is wrong
            let cells = cells.await.ok();
            let _ = this.update(cx, |this, cx| {
                if this.outcome.is_some() && this.submission(cx) == sent {
                    this.cells.update(cx, |c, cx| c.show(cells, cx));
                }
            });
        });
    }

    /// Choose a surface, send it to the server and put it into the text.
    fn add_surface(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let store = self.store.clone();
        let chosen = store.read(cx).api().open("stl", cx);
        let (body, unit) = (self.body, UNITS[self.unit].1);
        // files have tasks of their own: a new one must not end a check or a start
        let work = cx.spawn_in(window, async move |this, cx| {
            let sent = match chosen.await {
                Ok(None) => return,
                Ok(Some((_, bytes))) => {
                    let sent = store.update(cx, |s, cx| s.send_surface(bytes, cx));
                    sent.await
                }
                Err(e) => Err(e),
            };
            let _ = this.update_in(cx, |this, window, cx| {
                let text = this.editor.read(cx).value();
                let new = sent.and_then(|s| add_surface(&text, body, &s.name, unit, [0.0; 3]));
                match new {
                    Ok(text) => {
                        this.form.update(cx, |f, cx| f.show(&text, window, cx));
                        this.take(text, window, cx);
                    }
                    Err(e) => this.outcome = Some(Err(e)),
                }
                cx.notify();
            });
        });
        work.detach();
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        let text = self.editor.read(cx).value().to_string();
        let saved = self
            .store
            .read(cx)
            .api()
            .save("case.toml".into(), text.into_bytes(), cx);
        let work = cx.spawn(async move |this, cx| {
            if let Err(e) = saved.await {
                let _ = this.update(cx, |this, cx| {
                    this.outcome = Some(Err(e));
                    cx.notify();
                });
            }
        });
        work.detach();
    }

    fn load(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = self.store.read(cx).api().open("toml", cx);
        let work = cx.spawn_in(window, async move |this, cx| {
            let text = match chosen.await {
                Ok(None) => return,
                Ok(Some((name, bytes))) => {
                    String::from_utf8(bytes).map_err(|_| format!("{name} is not text"))
                }
                Err(e) => Err(e),
            };
            let _ = this.update_in(cx, |this, window, cx| match text {
                Ok(text) => this.open(text, None, window, cx),
                Err(e) => {
                    this.outcome = Some(Err(e));
                    cx.notify();
                }
            });
        });
        work.detach();
    }

    /// Start one run for each value of a field.
    pub fn sweep(&mut self, cx: &mut Context<Self>) {
        let values = self.values.read(cx).value().to_string();
        let name = self.field.read(cx).selected_value().cloned();
        let field = FIELDS.iter().find(|f| Some(f.name) == name.as_deref());
        let made = self.submission(cx).and_then(|s| {
            let field = field.ok_or("Choose the value that changes.")?;
            let parts = values.split(';').map(str::trim).filter(|v| !v.is_empty());
            let texts = parts.map(|v| set(&s.case, field, v));
            let texts = texts.collect::<Result<Vec<_>, _>>()?;
            if texts.is_empty() || texts.len() > 32 {
                return Err("Give 1 to 32 values, separated by semicolons.".into());
            }
            Ok(texts
                .into_iter()
                .map(|case| Submission { case, ..s.clone() })
                .collect())
        });
        let all: Vec<Submission> = match made {
            Ok(all) => all,
            Err(e) => {
                self.outcome = Some(Err(e));
                cx.notify();
                return;
            }
        };
        self.busy = true;
        cx.notify();
        let store = self.store.clone();
        self._work = cx.spawn(async move |this, cx| {
            // all are checked before the first one starts
            let mut outcome = Ok(0);
            for s in &all {
                if let Err(e) = store.update(cx, |store, cx| store.check(s, cx)).await {
                    outcome = Err(e);
                    break;
                }
            }
            if outcome.is_ok() {
                for s in &all {
                    outcome = store.update(cx, |store, cx| store.submit(s, cx)).await;
                    if outcome.is_err() {
                        break;
                    }
                }
            }
            let _ = this.update(cx, |this, cx| {
                this.busy = false;
                match outcome {
                    Ok(id) => cx.emit(Started(id)),
                    Err(e) => this.outcome = Some(Err(e)),
                }
                cx.notify();
            });
        });
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        let start = match self.submission(cx) {
            Ok(s) => self.store.update(cx, |store, cx| store.submit(&s, cx)),
            Err(e) => Task::ready(Err(e)),
        };
        self.busy = true;
        cx.notify();
        self._work = cx.spawn(async move |this, cx| {
            let started = start.await;
            let _ = this.update(cx, |this, cx| {
                this.busy = false;
                match started {
                    Ok(id) => cx.emit(Started(id)),
                    Err(e) => this.outcome = Some(Err(e)),
                }
                cx.notify();
            });
        });
    }
}

/// Name and value in one line.
pub fn row(name: &str, value: String, cx: &gpui_kit::App) -> Div {
    let muted = cx.theme().muted_foreground;
    h_flex()
        .justify_between()
        .gap_3()
        .text_sm()
        .child(div().text_color(muted).child(name.to_string()))
        .child(value)
}

/// Cost and key figures of a case.
pub fn figures(c: &Check, cx: &gpui_kit::App) -> Div {
    let size = c.domain_m.map(number).join(" × ");
    let rows = [
        ("Lattice", c.lattice.clone()),
        ("Domain, m", size),
        ("Cells", number(c.cells as f64)),
        ("Fluid cells", number(c.fluid_cells as f64)),
        ("Steps", number(c.steps as f64)),
        ("Cell updates", number(c.cell_updates)),
        ("Memory", bytes(c.population_bytes)),
        ("Files", bytes(c.output_bytes)),
        ("Reynolds number", number(c.reynolds)),
        ("Mach number", number(c.mach)),
        ("Lattice velocity", number(c.lattice_velocity)),
        ("Relaxation time", number(c.relaxation_time)),
    ];
    let warnings = c.warnings.iter().map(|w| {
        let color = cx.theme().warning;
        div().text_sm().text_color(color).child(w.clone())
    });
    v_flex()
        .gap_1()
        .children(rows.map(|(name, value)| row(name, value, cx)))
        .children(warnings)
}

impl Render for Case {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let empty = self.editor.read(cx).value().trim().is_empty();
        let off = empty || self.busy;
        let tools = h_flex()
            .gap_2()
            .p_2()
            .child(
                Button::new("start")
                    .primary()
                    .small()
                    .label("Start run")
                    .disabled(off)
                    .on_click(cx.listener(|this, _, _, cx| this.start(cx))),
            )
            .child(
                Button::new("check")
                    .small()
                    .label("Check")
                    .disabled(off)
                    .on_click(cx.listener(|this, _, _, cx| this.check(cx))),
            )
            .child(
                Button::new("open-file")
                    .small()
                    .label("Open…")
                    .on_click(cx.listener(|this, _, window, cx| this.load(window, cx))),
            )
            .child(
                Button::new("save-file")
                    .small()
                    .label("Save…")
                    .disabled(off)
                    .on_click(cx.listener(|this, _, _, cx| this.save(cx))),
            )
            .child(div().text_sm().child("Resolution"))
            .child(
                Input::new(&self.resolution)
                    .id("resolution")
                    .aria_label("Resolution")
                    .small()
                    .w(px(140.0)),
            )
            .children(self.parent.map(|id| {
                div()
                    .text_sm()
                    .text_color(cx.theme().muted_foreground)
                    .child(format!("continues run {id}"))
            }));
        let outcome = self.outcome.as_ref().map(|o| {
            let (said, body) = match o {
                Ok(c) => ("The case is valid.".to_string(), Some(figures(c, cx))),
                Err(e) => (e.clone(), None),
            };
            let color = if o.is_ok() {
                cx.theme().success
            } else {
                cx.theme().danger
            };
            v_flex()
                .gap_3()
                .child(
                    div()
                        .id("check-outcome")
                        .role(Role::Status)
                        .aria_label(said.clone())
                        .test_support()
                        .text_sm()
                        .text_color(color)
                        .child(said),
                )
                .when(o.is_ok(), |v| v.child(self.cells.clone()))
                .children(body)
        });
        let choice = |id: &'static str, label: &'static str, on: bool| {
            Button::new(id).small().label(label).selected(on)
        };
        let units = UNITS.iter().enumerate().map(|(k, (name, _))| {
            choice(name, name, self.unit == k).on_click(cx.listener(move |this, _, _, cx| {
                this.unit = k;
                cx.notify();
            }))
        });
        let bodies = [("Obstacle", Body::Obstacle), ("Vessel", Body::Vessel)];
        let bodies = bodies.map(|(name, body)| {
            choice(name, name, self.body == body).on_click(cx.listener(move |this, _, _, cx| {
                this.body = body;
                cx.notify();
            }))
        });
        let surface = v_flex()
            .gap_2()
            .text_sm()
            .child("Surface from an STL file")
            .child(h_flex().gap_1().children(bodies))
            .child(
                h_flex()
                    .gap_1()
                    .child("unit")
                    .children(units.collect::<Vec<_>>()),
            )
            .child(
                Button::new("add-surface")
                    .small()
                    .label("Add surface…")
                    .disabled(off)
                    .on_click(cx.listener(|this, _, window, cx| this.add_surface(window, cx))),
            );
        let series = v_flex()
            .gap_2()
            .text_sm()
            .child("Series of runs")
            .child(
                Select::new(&self.field)
                    .id("series-field")
                    .accessibility_label("Value that changes")
                    .placeholder("Value that changes")
                    .small(),
            )
            .child(
                Input::new(&self.values)
                    .id("series-values")
                    .aria_label("Values, separated by semicolons")
                    .small(),
            )
            .child(
                Button::new("start-series")
                    .small()
                    .label("Start series")
                    .disabled(off)
                    .on_click(cx.listener(|this, _, _, cx| this.sweep(cx))),
            );
        let side = v_flex()
            .w(px(330.0))
            .h_full()
            .p_3()
            .gap_4()
            .border_l_1()
            .border_color(cx.theme().border)
            .children(outcome)
            .when(!empty, |v| {
                v.child(self.form.clone()).child(surface).child(series)
            })
            .overflow_y_scrollbar();
        v_flex().size_full().child(tools).child(
            h_flex()
                .flex_1()
                .min_h_0()
                .items_stretch()
                .child(
                    div().flex_1().min_w_0().h_full().child(
                        Editor::new(&self.editor)
                            .aria_label("Text of the case")
                            .accessibility_id("case-text")
                            .bordered(false)
                            .size_full(),
                    ),
                )
                .child(side),
        )
    }
}
