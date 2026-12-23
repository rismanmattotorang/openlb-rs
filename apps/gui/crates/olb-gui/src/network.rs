// SPDX-License-Identifier: GPL-3.0-or-later
//! The editor of the network: move processors by their titles, connect an output with an
//! input by two clicks, change the properties at the right.

use crate::analysis::Analysis;
use crate::picture::{control, number};
use crate::plot::{Curve, plot};
use crate::properties::Properties;
use gpui_kit::base::TestSupportExt as _;
use gpui_kit::component::button::Button;
use gpui_kit::component::input::{Editor, EditorState};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::select::{Select, SelectEvent, SelectState};
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Context, Entity, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, PathBuilder, Pixels, Point, Render, Role, SharedString, Subscription, Task,
    Window, canvas, div, point, prelude::*, px,
};
use olb_view::net::{Id, Kind, Net, Node};

const WIDTH: f32 = 160.0;
const TITLE: f32 = 26.0;
const PORT: f32 = 22.0;

/// The editor.
pub struct Network {
    analysis: Entity<Analysis>,
    kinds: Entity<SelectState<Vec<SharedString>>>,
    selected: Option<Id>,
    panel: Option<Entity<Properties>>,
    /// An output that waits for its input.
    from: Option<Id>,
    /// A processor that is moved, and where it was taken.
    held: Option<(Id, Point<Pixels>)>,
    /// The network as text, while it is saved or loaded.
    text: Option<Entity<EditorState>>,
    said: Option<String>,
    _work: Task<()>,
    _subscriptions: Vec<Subscription>,
}

fn height(kind: Kind) -> f32 {
    TITLE + PORT * kind.inputs().len().max(1) as f32
}

/// Place of an output.
fn output(n: &Node) -> [f32; 2] {
    [n.at[0] + WIDTH, n.at[1] + TITLE + 0.5 * PORT]
}
/// Place of an input.
fn input(n: &Node, name: &str) -> [f32; 2] {
    let k = n.kind.inputs().iter().position(|i| i.name == name);
    let k = k.unwrap_or(0) as f32;
    [n.at[0], n.at[1] + TITLE + PORT * (k + 0.5)]
}

impl Network {
    /// An editor for a network.
    pub fn new(analysis: Entity<Analysis>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let names: Vec<SharedString> = Kind::ALL.map(|k| k.name().into()).to_vec();
        let kinds = cx.new(|cx| SelectState::new(names, None, window, cx));
        let subscriptions = vec![
            cx.observe(&analysis, |_, _, cx| cx.notify()),
            cx.subscribe_in(&kinds, window, |this, kinds, e, window, cx| {
                let SelectEvent::Confirm(Some(name)) = e else {
                    return;
                };
                if let Some(k) = Kind::ALL.into_iter().find(|k| k.name() == name.as_ref()) {
                    this.add(k, window, cx);
                }
                kinds.update(cx, |k, cx| k.set_selected_index(None, window, cx));
            }),
        ];
        Self {
            analysis,
            kinds,
            selected: None,
            panel: None,
            from: None,
            held: None,
            text: None,
            said: None,
            _work: Task::ready(()),
            _subscriptions: subscriptions,
        }
    }

    /// Add a processor below all others and select it.
    pub fn add(&mut self, kind: Kind, window: &mut Window, cx: &mut Context<Self>) {
        let low = |n: &Node| n.at[1] + height(n.kind);
        let net = self.analysis.read(cx).net();
        let y = net.nodes().map(low).fold(0.0, f32::max) + 20.0;
        let id = self.edit(cx, |n| Ok(n.add(kind, [40.0, y])));
        self.select(id, window, cx);
    }

    /// Show the properties of a processor.
    pub fn select(&mut self, id: Option<Id>, window: &mut Window, cx: &mut Context<Self>) {
        self.selected = id;
        self.panel = id.map(|id| {
            let analysis = self.analysis.clone();
            cx.new(|cx| Properties::new(analysis, id, window, cx))
        });
        cx.notify();
    }

    fn shift(&mut self, id: Id, by: [f32; 2], cx: &mut Context<Self>) {
        self.edit(cx, |n| {
            if let Some(at) = n.node(id).map(|n| n.at) {
                n.place(id, [at[0] + by[0], at[1] + by[1]].map(|v| v.max(0.0)));
            }
            Ok(())
        });
    }

    fn edit<R>(
        &mut self,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Net) -> Result<R, olb_view::net::NetError>,
    ) -> Option<R> {
        let result = self.analysis.update(cx, |a, cx| a.edit(cx, f));
        cx.notify();
        match result {
            Ok(r) => {
                self.said = None;
                Some(r)
            }
            Err(e) => {
                self.said = Some(e.to_string());
                None
            }
        }
    }

    fn click_input(&mut self, to: Id, name: &'static str, cx: &mut Context<Self>) {
        match self.from.take() {
            Some(from) => {
                self.edit(cx, |n| n.connect(from, to, name));
            }
            // without a waiting output the click takes the last connection away
            None => {
                self.edit(cx, |n| {
                    let mut all = n.connections().iter().rev();
                    let last = all.find(|c| c.to == to && c.input == name).cloned();
                    if let Some(c) = last {
                        n.disconnect(&c);
                    }
                    Ok(())
                });
            }
        }
    }

    fn open_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.analysis.read(cx).net().to_toml();
        self.text = Some(cx.new(|cx| EditorState::new(window, cx).default_value(text)));
        cx.notify();
    }
    fn take_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(editor) = &self.text else { return };
        let text = editor.read(cx).value();
        let taken = self.edit(cx, |n| {
            *n = Net::from_toml(&text)?;
            Ok(())
        });
        if taken.is_some() {
            self.text = None;
            self.from = None;
            self.select(None, window, cx);
        }
    }

    /// Replace the network by a prepared one.
    pub fn prepare(&mut self, net: Net, window: &mut Window, cx: &mut Context<Self>) {
        self.edit(cx, |n| {
            *n = net;
            Ok(())
        });
        (self.text, self.from) = (None, None);
        self.select(None, window, cx);
    }

    /// Save all tables that reach a plot.
    fn save_tables(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let analysis = self.analysis.read(cx);
        let plots = analysis.net().nodes().filter(|n| n.kind == Kind::Plot);
        let tables = plots.flat_map(|n| analysis.plot(n.id));
        let csv: Vec<String> = tables.map(|t| t.csv()).collect();
        self.save("tables.csv", csv.join("\n").into_bytes(), window, cx);
    }
    fn save_net(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let text = self.analysis.read(cx).net().to_toml();
        self.save("network.toml", text.into_bytes(), window, cx);
    }
    fn save(&mut self, name: &str, bytes: Vec<u8>, window: &mut Window, cx: &mut Context<Self>) {
        let api = self.analysis.read(cx).store().read(cx).api().clone();
        let saved = api.save(name.into(), bytes, cx);
        self._work = cx.spawn_in(window, async move |this, cx| {
            if let Err(e) = saved.await {
                let _ = this.update(cx, |this, cx| {
                    this.said = Some(e);
                    cx.notify();
                });
            }
        });
    }
    fn load(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let api = self.analysis.read(cx).store().read(cx).api().clone();
        let chosen = api.open("toml", cx);
        self._work = cx.spawn_in(window, async move |this, cx| {
            let net = match chosen.await {
                Ok(None) => return,
                Ok(Some((_, bytes))) => {
                    Net::from_toml(&String::from_utf8_lossy(&bytes)).map_err(|e| e.to_string())
                }
                Err(e) => Err(e),
            };
            let _ = this.update_in(cx, |this, window, cx| match net {
                Ok(net) => this.prepare(net, window, cx),
                Err(e) => {
                    this.said = Some(e);
                    cx.notify();
                }
            });
        });
    }

    fn node(&self, n: &Node, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let id = n.id;
        let theme = cx.theme();
        let problem = self.analysis.read(cx).problem(id).is_some();
        let border = if self.selected == Some(id) {
            theme.primary
        } else if problem {
            theme.danger
        } else {
            theme.border
        };
        let (dot, waiting) = (theme.muted_foreground, theme.primary);
        let focus = theme.accent;
        let port = |color| div().size(px(10.0)).rounded_full().bg(color);
        let inputs = n.kind.inputs().iter().enumerate().map(|(k, i)| {
            let name = i.name;
            h_flex()
                .id(SharedString::from(format!("in-{id}-{k}")))
                .role(Role::Button)
                .aria_label(format!("Input {name} of {} {id}", n.kind.name()))
                .test_support()
                .tab_index(0)
                .focus_visible(|s| s.bg(focus))
                .h(px(PORT))
                .gap_1()
                .ml(px(-5.0))
                .cursor_pointer()
                .child(port(dot))
                .child(div().text_xs().child(name))
                .on_click(cx.listener(move |this, _, _, cx| this.click_input(id, name, cx)))
        });
        let has_output = n.kind.output() != olb_view::net::Type::Result;
        let out = has_output.then(|| {
            let color = if self.from == Some(id) { waiting } else { dot };
            div()
                .id(SharedString::from(format!("out-{id}")))
                .role(Role::Button)
                .aria_label(format!("Output of {} {id}", n.kind.name()))
                .test_support()
                .tab_index(0)
                .focus_visible(|s| s.bg(focus))
                .absolute()
                .right(px(-6.0))
                .top(px(TITLE + 0.5 * PORT - 6.0))
                .cursor_pointer()
                .child(port(color))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.from = if this.from == Some(id) {
                        None
                    } else {
                        Some(id)
                    };
                    cx.notify();
                }))
        });
        div()
            .absolute()
            .left(px(n.at[0]))
            .top(px(n.at[1]))
            .w(px(WIDTH))
            .h(px(height(n.kind)))
            .bg(theme.secondary)
            .border_1()
            .border_color(border)
            .rounded_md()
            .child(
                div()
                    .id(SharedString::from(format!("node-{id}")))
                    .role(Role::Button)
                    .aria_label(format!("{} {id}", n.kind.name()))
                    .test_support()
                    .tab_index(0)
                    .focus_visible(|s| s.bg(focus))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        if this.selected != Some(id) {
                            this.select(Some(id), window, cx);
                        }
                    }))
                    .on_key_down(cx.listener(move |this, e: &KeyDownEvent, window, cx| {
                        let [x, y] = match e.keystroke.key.as_str() {
                            "left" => [-10.0, 0.0],
                            "right" => [10.0, 0.0],
                            "up" => [0.0, -10.0],
                            "down" => [0.0, 10.0],
                            "delete" | "backspace" => {
                                this.edit(cx, |n| {
                                    n.remove(id);
                                    Ok(())
                                });
                                this.select(None, window, cx);
                                return;
                            }
                            _ => return,
                        };
                        cx.stop_propagation();
                        this.shift(id, [x, y], cx);
                    }))
                    .h(px(TITLE - 1.0))
                    .px_2()
                    .text_sm()
                    .cursor_move()
                    .child(format!("{} {id}", n.kind.name()))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                            this.held = Some((id, e.position));
                            this.select(Some(id), window, cx);
                        }),
                    ),
            )
            .children(inputs.collect::<Vec<_>>())
            .children(out)
    }

    fn board(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let net = self.analysis.read(cx).net().clone();
        let ends = |c: &olb_view::net::Connection| {
            Some((output(net.node(c.from)?), input(net.node(c.to)?, &c.input)))
        };
        let lines: Vec<_> = net.connections().iter().filter_map(ends).collect();
        let color = cx.theme().muted_foreground;
        let wires = canvas(
            |_, _, _| {},
            move |b, (), window, _| {
                for (from, to) in lines {
                    let place = |[x, y]: [f32; 2]| b.origin + point(px(x), px(y));
                    let bend = (0.5 * (to[0] - from[0]).abs()).max(30.0);
                    let mut line = PathBuilder::stroke(px(1.5));
                    line.move_to(place(from));
                    line.cubic_bezier_to(
                        place(to),
                        place([from[0] + bend, from[1]]),
                        place([to[0] - bend, to[1]]),
                    );
                    if let Ok(line) = line.build() {
                        window.paint_path(line, color);
                    }
                }
            },
        );
        let far = |d: usize, more: f32| net.nodes().map(|n| n.at[d]).fold(0.0, f32::max) + more;
        let nodes: Vec<_> = net.nodes().map(|n| self.node(n, cx)).collect();
        let board = div()
            .relative()
            .w(px(far(0, WIDTH + 60.0)))
            .h(px(far(1, 160.0)))
            .child(wires.absolute().size_full())
            .children(nodes)
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                let Some((id, before)) = this.held else {
                    return;
                };
                if e.pressed_button != Some(MouseButton::Left) {
                    this.held = None;
                    return;
                }
                let d = e.position - before;
                this.held = Some((id, e.position));
                this.shift(id, [d.x.into(), d.y.into()], cx);
            }));
        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .child(board)
            .overflow_scrollbar()
    }

    /// Tables that reach the plots of the network.
    fn plots(&self, cx: &Context<Self>) -> Vec<gpui_kit::AnyElement> {
        let analysis = self.analysis.read(cx);
        let mut out = Vec::new();
        for n in analysis.net().nodes().filter(|n| n.kind == Kind::Plot) {
            for (k, t) in analysis.plot(n.id).iter().enumerate() {
                if let [row] = &t.rows[..] {
                    let all = t.columns.iter().zip(row);
                    let text = all.map(|(c, v)| crate::case::row(c, number(*v), cx));
                    out.push(v_flex().children(text).into_any_element());
                    continue;
                }
                let position = t.columns.first().cloned().unwrap_or_default();
                let curves = (1..t.columns.len()).map(|c| Curve {
                    name: t.columns[c].clone(),
                    points: t.rows.iter().map(|r| [r[0], r[c]]).collect(),
                });
                let id = SharedString::from(format!("plot-{}-{k}", n.id));
                let title = t.columns[1..].join(", ");
                let plot = plot(id, &title, &position, curves.collect(), false, cx);
                out.push(plot.into_any_element());
            }
        }
        out
    }
}

impl Render for Network {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let said = match (&self.said, self.from) {
            (Some(e), _) => e.clone(),
            (None, Some(_)) => "Now click an input.".into(),
            (None, None) => "Click an output, then an input, to connect them.".into(),
        };
        let editing = self.text.is_some();
        // the newest two whose grids can fit
        let runs: Vec<i64> = {
            let store = self.analysis.read(cx).store().read(cx);
            let first = store.selected();
            let like = |r: &&olb_view::protocol::Run| {
                first.is_some_and(|f| f.id != r.id && f.check.cells == r.check.cells)
            };
            let other = store.runs().iter().find(like);
            first
                .into_iter()
                .chain(other)
                .map(|r| r.id as i64)
                .collect()
        };
        let tools =
            h_flex()
                .gap_2()
                .p_2()
                .flex_wrap()
                .child(control(
                    170.0,
                    Select::new(&self.kinds)
                        .id("add-processor")
                        .accessibility_label("Add a processor")
                        .placeholder("Add a processor")
                        .small(),
                ))
                .child(
                    Button::new("remove-processor")
                        .small()
                        .label("Remove")
                        .disabled(self.selected.is_none())
                        .on_click(cx.listener(|this, _, window, cx| {
                            if let Some(id) = this.selected {
                                this.from = None;
                                this.edit(cx, |n| {
                                    n.remove(id);
                                    Ok(())
                                });
                                this.select(None, window, cx);
                            }
                        })),
                )
                .child(
                    Button::new("network-space")
                        .small()
                        .label("Default network")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.prepare(Net::space(), window, cx);
                        })),
                )
                .child(
                    Button::new("network-compare")
                        .small()
                        .label("Compare two runs")
                        .disabled(runs.len() < 2)
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.prepare(Net::compare(&runs), window, cx);
                        })),
                )
                .child(
                    Button::new("network-open")
                        .small()
                        .label("Open…")
                        .on_click(cx.listener(|this, _, window, cx| this.load(window, cx))),
                )
                .child(
                    Button::new("network-save")
                        .small()
                        .label("Save…")
                        .on_click(cx.listener(|this, _, window, cx| this.save_net(window, cx))),
                )
                .child(
                    Button::new("save-tables")
                        .small()
                        .label("Save tables…")
                        .on_click(cx.listener(|this, _, window, cx| this.save_tables(window, cx))),
                )
                .child(
                    Button::new("network-text")
                        .small()
                        .label(if editing { "Use this text" } else { "As text" })
                        .on_click(cx.listener(|this, _, window, cx| {
                            if this.text.is_some() {
                                this.take_text(window, cx);
                            } else {
                                this.open_text(window, cx);
                            }
                        })),
                )
                .when(editing, |h| {
                    h.child(Button::new("leave-text").small().label("Cancel").on_click(
                        cx.listener(|this, _, _, cx| {
                            this.text = None;
                            cx.notify();
                        }),
                    ))
                })
                .child(
                    div()
                        .id("network-state")
                        .role(Role::Status)
                        .aria_label(said.clone())
                        .test_support()
                        .text_sm()
                        .text_color(cx.theme().muted_foreground)
                        .child(said),
                );
        let name = self.selected.and_then(|id| {
            let node = self.analysis.read(cx).net().node(id)?;
            Some(format!("{} {id}", node.kind.name()))
        });
        let plots = self.plots(cx);
        let used = name.is_some() || !plots.is_empty();
        let side = v_flex()
            .w(px(290.0))
            .h_full()
            .p_3()
            .gap_3()
            .border_l_1()
            .border_color(cx.theme().border)
            .children(name)
            .children(self.panel.clone())
            .children(plots)
            .overflow_y_scrollbar();
        let middle = match &self.text {
            Some(text) => div()
                .flex_1()
                .min_w_0()
                .h_full()
                .child(
                    Editor::new(text)
                        .aria_label("Network as text")
                        .bordered(false)
                        .size_full(),
                )
                .into_any_element(),
            None => self.board(cx).into_any_element(),
        };
        v_flex().size_full().child(tools).child(
            h_flex()
                .flex_1()
                .min_h_0()
                .items_stretch()
                .child(middle)
                .children(used.then_some(side)),
        )
    }
}
