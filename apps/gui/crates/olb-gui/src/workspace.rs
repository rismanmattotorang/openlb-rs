// SPDX-License-Identifier: GPL-3.0-or-later
//! The window: cases and runs on the left, the views in the middle, the run at the right.

use crate::analysis::Analysis;
use crate::case::{Case, Started, figures, row};
use crate::history::History;
use crate::network::Network;
use crate::picture::number;
use crate::plane::Plane;
use crate::report;
use crate::space::Space;
use crate::store::Store;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::component::{
    ActiveTheme as _, Selectable as _, Sizable as _, WindowExt as _, h_flex, v_flex,
};
use gpui_kit::{
    AppContext as _, Context, ElementId, Entity, FontWeight, Image, ImageFormat, IntoElement,
    Render, Role, SharedString, Subscription, Task, Window, div, img, prelude::*, px,
};
use olb_view::protocol::Run;
use olb_view::vti;
use std::sync::Arc;

/// The views in the middle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// The text of a case.
    Case,
    /// A plane of the flow.
    Plane,
    /// The flow in space.
    Space,
    /// Curves over the steps.
    History,
    /// The processors behind the view in space.
    Network,
}

const VIEWS: [(View, &str); 5] = [
    (View::Case, "Case"),
    (View::Plane, "Plane"),
    (View::Space, "Space"),
    (View::History, "History"),
    (View::Network, "Network"),
];

impl View {
    /// The view with this name, in any case.
    pub fn from_name(name: &str) -> Option<Self> {
        let found = VIEWS.iter().find(|v| v.1.eq_ignore_ascii_case(name));
        found.map(|v| v.0)
    }
}

/// A line of the list on the left. The label of a button is always in its middle, so the text
/// is a child that takes the whole width.
fn entry(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Button {
    let text = text.into();
    Button::new(id)
        .ghost()
        .small()
        .w_full()
        .accessibility_label(text.clone())
        .child(div().flex_1().min_w_0().truncate().child(text))
}

/// Everything in the window.
pub struct Workspace {
    logo: Arc<Image>,
    store: Entity<Store>,
    view: View,
    case: Entity<Case>,
    plane: Entity<Plane>,
    analysis: Entity<Analysis>,
    space: Entity<Space>,
    history: Entity<History>,
    network: Entity<Network>,
    _work: Task<()>,
    _subscriptions: Vec<Subscription>,
}

impl Workspace {
    /// The window for a server.
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let case = cx.new(|cx| Case::new(store.clone(), window, cx));
        let plane = cx.new(|cx| Plane::new(store.clone(), window, cx));
        let analysis = cx.new(|cx| Analysis::new(store.clone(), cx));
        let space = cx.new(|cx| Space::new(analysis.clone(), window, cx));
        let history = cx.new(|cx| History::new(store.clone(), cx));
        let network = cx.new(|cx| Network::new(analysis.clone(), window, cx));
        let subscriptions = vec![
            cx.observe(&store, |_, _, cx| cx.notify()),
            cx.subscribe(&case, |this, _, _: &Started, cx| this.show(View::Plane, cx)),
        ];
        let logo = Image::from_bytes(ImageFormat::Png, crate::icons::LOGO.to_vec());
        Self {
            logo: Arc::new(logo),
            store,
            view: View::Case,
            case,
            plane,
            analysis,
            space,
            history,
            network,
            _work: Task::ready(()),
            _subscriptions: subscriptions,
        }
    }

    /// The server.
    pub fn store(&self) -> &Entity<Store> {
        &self.store
    }
    /// The network and its pictures.
    pub fn analysis(&self) -> &Entity<Analysis> {
        &self.analysis
    }

    /// Show another view.
    pub fn show(&mut self, view: View, cx: &mut Context<Self>) {
        self.view = view;
        let looks = matches!(view, View::Space | View::Network);
        self.analysis.update(cx, |a, cx| a.set_visible(looks, cx));
        cx.notify();
    }

    fn open_text(
        &mut self,
        text: Task<Result<String, String>>,
        parent: Option<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self._work = cx.spawn_in(window, async move |this, cx| {
            let text = text.await;
            let _ = this.update_in(cx, |this, window, cx| match text {
                Ok(text) => {
                    this.case
                        .update(cx, |c, cx| c.open(text, parent, window, cx));
                    this.show(View::Case, cx);
                }
                Err(e) => window.push_notification(e, cx),
            });
        });
    }

    fn open_case(&mut self, name: &str, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.store.update(cx, |s, cx| s.case(name, cx));
        self.open_text(text, None, window, cx);
    }
    /// The text of a run, to change it. With `go_on` the new run starts from its end.
    fn open_run(&mut self, id: u64, go_on: bool, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.store.update(cx, |s, cx| s.text_of(id, cx));
        self.open_text(text, go_on.then_some(id), window, cx);
    }

    /// Look at a result without a server.
    fn open_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = self.store.read(cx).api().open("vti", cx);
        self._work = cx.spawn_in(window, async move |this, cx| {
            let read = match chosen.await {
                Ok(None) => return,
                Ok(Some((name, bytes))) => {
                    let grid = cx.background_spawn(async move { vti::read(&bytes) }).await;
                    grid.map(|g| (name, g)).map_err(|e| e.to_string())
                }
                Err(e) => Err(e),
            };
            let _ = this.update_in(cx, |this, window, cx| match read {
                Ok((name, grid)) => {
                    this.store.update(cx, |s, cx| s.add_file(name, grid, cx));
                    this.show(View::Plane, cx);
                }
                Err(e) => window.push_notification(e, cx),
            });
        });
    }

    fn act(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Store, &mut Context<Store>) -> Task<Result<u64, String>>,
    ) {
        let done = self.store.update(cx, f);
        self._work = cx.spawn_in(window, async move |this, cx| {
            if let Err(e) = done.await {
                let _ = this.update_in(cx, |_, window, cx| window.push_notification(e, cx));
            }
        });
    }

    fn left(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let store = self.store.read(cx);
        let title = |t: &str| div().px_2().pt_3().pb_1().text_sm().child(t.to_string());
        let muted = cx.theme().muted_foreground;
        let cases = store.cases().iter().map(|name| {
            let open = name.clone();
            entry(SharedString::from(format!("case-{name}")), name.clone()).on_click(cx.listener(
                move |this, _, window, cx| {
                    this.open_case(&open, window, cx);
                },
            ))
        });
        let selected = store.selected().map(|r| r.id);
        let runs = store.runs().iter().map(|r| {
            let id = r.id;
            v_flex()
                .child(
                    entry(
                        SharedString::from(format!("run-{id}")),
                        format!("{id}  {}  ·  {}", r.name, r.status.name()),
                    )
                    .selected(selected == Some(id) && store.file().is_none())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |s, cx| s.select(id, cx));
                        if this.view == View::Case {
                            this.show(View::Plane, cx);
                        }
                    })),
                )
                .when(r.status.is_open(), |v| {
                    let bar = Progress::new(SharedString::from(format!("bar-{id}")));
                    v.child(div().px_2().child(bar.xsmall().value(100.0 * r.share())))
                })
        });
        let files = store.files().keys().map(|name| {
            let (show, close) = (name.clone(), name.clone());
            let file = entry(SharedString::from(format!("file-{name}")), name.clone())
                .selected(store.file() == Some(name))
                .on_click(cx.listener(move |this, _, _, cx| {
                    let name = Some(show.clone());
                    this.store.update(cx, |s, cx| s.show_file(name, cx));
                    if !matches!(this.view, View::Plane | View::Space | View::Network) {
                        this.show(View::Plane, cx);
                    }
                }));
            let close = Button::new(SharedString::from(format!("close-{name}")))
                .ghost()
                .small()
                .label("×")
                .accessibility_label(format!("Close {name}"))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| s.close_file(&close, cx));
                }));
            h_flex()
                .child(div().flex_1().min_w_0().child(file))
                .child(close)
        });
        let no_runs = store.runs().is_empty();
        v_flex()
            .w(px(230.0))
            .h_full()
            .px_1()
            .border_r_1()
            .border_color(cx.theme().border)
            .child(
                h_flex()
                    .gap_2()
                    .px_2()
                    .pt_2()
                    .child(
                        div()
                            .id("logo")
                            .role(Role::Image)
                            .aria_label("Logo of openlb-rs")
                            .test_support()
                            .child(img(self.logo.clone()).size(px(32.0))),
                    )
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("openlb-rs")),
            )
            .child(title("Runs"))
            .children(runs.collect::<Vec<_>>())
            .when(no_runs, |v| {
                let text = "None yet. Open a case and start it.";
                v.child(div().px_2().text_sm().text_color(muted).child(text))
            })
            .child(title("Files"))
            .children(files.collect::<Vec<_>>())
            .child(
                entry("open-vti", "Open .vti…")
                    .on_click(cx.listener(|this, _, window, cx| this.open_file(window, cx))),
            )
            .child(title("Cases"))
            .children(cases.collect::<Vec<_>>())
            .overflow_y_scrollbar()
    }

    fn run(&self, r: &Run, cx: &Context<Self>) -> impl IntoElement + use<> {
        let id = r.id;
        let button =
            |name: &'static str, label: &'static str| Button::new(name).small().label(label);
        let open = r.status.is_open();
        let mut facts = vec![("State", r.status.name().to_string())];
        if let Some(p) = &r.progress {
            facts.push(("Step", format!("{} of {}", p.step, p.steps)));
            facts.extend(p.residual.map(|v| ("Residual", number(v))));
        }
        if let Some(p) = &r.report {
            facts.push(("Converged", if p.converged { "yes" } else { "no" }.into()));
            facts.push(("Time, s", number(p.seconds)));
            facts.push(("Speed, MLUP/s", number(p.mlups)));
            facts.extend(
                p.error
                    .as_ref()
                    .map(|e| ("Relative error, L2", number(e.l2))),
            );
            if let Some(f) = &p.force {
                facts.push(("Drag coefficient", number(f.drag)));
                facts.push(("Lift coefficient", number(f.lift)));
                facts.extend(f.strouhal.map(|v| ("Strouhal number", number(v))));
            }
            facts.extend(
                p.reattachment
                    .map(|v| ("Reattachment, step heights", number(v))),
            );
        }
        facts.extend(r.parent.map(|p| ("Continues run", p.to_string())));
        v_flex()
            .w(px(250.0))
            .h_full()
            .p_3()
            .gap_3()
            .border_l_1()
            .border_color(cx.theme().border)
            .child(format!("Run {id}: {}", r.name))
            .child(
                h_flex()
                    .gap_2()
                    .flex_wrap()
                    .when(open, |h| {
                        h.child(button("stop", "Stop").on_click(cx.listener(
                            move |this, _, window, cx| {
                                this.act(window, cx, |s, cx| s.stop(id, cx));
                            },
                        )))
                    })
                    .when(!open, |h| {
                        h.child(button("continue", "Continue").on_click(cx.listener(
                            move |this, _, window, cx| this.open_run(id, true, window, cx),
                        )))
                        .child(button("repeat", "Repeat").on_click(cx.listener(
                            move |this, _, window, cx| {
                                this.act(window, cx, |s, cx| s.repeat(id, cx));
                            },
                        )))
                    })
                    .when(!open, |h| {
                        h.child(button("report", "Report…").on_click(cx.listener(
                            move |this, _, window, cx| {
                                this.act(window, cx, |s, cx| report::save(s, id, cx));
                            },
                        )))
                        .child(
                            button("fields", "Save fields…").on_click(cx.listener(
                                move |this, _, window, cx| {
                                    this.act(window, cx, |s, cx| s.save_fields(id, cx));
                                },
                            )),
                        )
                    })
                    .child(button("edit", "Edit case").on_click(cx.listener(
                        move |this, _, window, cx| this.open_run(id, false, window, cx),
                    ))),
            )
            .children(
                r.error
                    .clone()
                    .map(|e| div().text_sm().text_color(cx.theme().danger).child(e)),
            )
            .child(
                v_flex()
                    .gap_1()
                    .children(facts.into_iter().map(|(name, v)| row(name, v, cx))),
            )
            .child(figures(&r.check, cx))
            .overflow_y_scrollbar()
    }
}

impl Render for Workspace {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let at = VIEWS.iter().position(|v| v.0 == self.view).unwrap_or(0);
        let tabs = TabBar::new("views")
            .selected_index(at)
            .on_click(cx.listener(|this, k: &usize, _, cx| {
                if let Some(v) = VIEWS.get(*k) {
                    this.show(v.0, cx);
                }
            }))
            .children(VIEWS.map(|v| Tab::new().label(v.1)));
        let view = match self.view {
            View::Case => self.case.clone().into_any_element(),
            View::Plane => self.plane.clone().into_any_element(),
            View::Space => self.space.clone().into_any_element(),
            View::History => self.history.clone().into_any_element(),
            View::Network => self.network.clone().into_any_element(),
        };
        let store = self.store.read(cx);
        let run = store.selected().filter(|_| {
            // the side of the other views is for their own settings
            matches!(self.view, View::Plane | View::History)
        });
        let run = run.map(|r| self.run(r, cx));
        let state = match store.offline() {
            Some(e) => format!("No server: {e}"),
            None => format!("Connected with {}", store.api().place()),
        };
        let color = if store.offline().is_some() {
            cx.theme().danger
        } else {
            cx.theme().muted_foreground
        };
        let dark = cx.theme().is_dark();
        let bottom = h_flex()
            .justify_between()
            .px_2()
            .border_t_1()
            .border_color(cx.theme().border)
            .child(
                div()
                    .id("server-state")
                    .role(Role::Status)
                    .aria_label(state.clone())
                    .test_support()
                    .text_sm()
                    .text_color(color)
                    .child(state),
            )
            .child(
                Button::new("theme")
                    .ghost()
                    .small()
                    .label(if dark {
                        "Light colours"
                    } else {
                        "Dark colours"
                    })
                    .on_click(move |_, window, cx| {
                        let mode = if dark {
                            ThemeMode::Light
                        } else {
                            ThemeMode::Dark
                        };
                        Theme::change(mode, Some(window), cx);
                    }),
            );
        v_flex()
            .size_full()
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .items_stretch()
                    .child(self.left(cx))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .child(tabs)
                            .child(div().flex_1().min_h_0().child(view)),
                    )
                    .children(run),
            )
            .child(bottom)
    }
}
