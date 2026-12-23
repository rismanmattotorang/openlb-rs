// SPDX-License-Identifier: GPL-3.0-or-later
//! Residual, velocity and forces of the selected run, and of runs that are compared with it.

use crate::picture::number;
use crate::plot::{Curve, plot};
use crate::store::Store;
use gpui_kit::component::button::Button;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Selectable as _, Sizable as _, WindowExt as _, h_flex,
    v_flex,
};
use gpui_kit::{
    Context, Entity, IntoElement, Render, SharedString, Subscription, Task, Window, div, prelude::*,
};
use olb_view::analyse::Table;
use olb_view::protocol::Sample;
use std::collections::BTreeSet;

struct Quantity {
    id: &'static str,
    name: &'static str,
    log: bool,
    value: fn(&Sample) -> Option<f64>,
}

const QUANTITIES: [Quantity; 4] = [
    Quantity {
        id: "residual",
        name: "Residual",
        log: true,
        value: |s| s.residual,
    },
    Quantity {
        id: "max-u",
        name: "Largest velocity, lattice units",
        log: false,
        value: |s| Some(s.max_u),
    },
    Quantity {
        id: "drag",
        name: "Drag coefficient",
        log: false,
        value: |s| s.drag,
    },
    Quantity {
        id: "lift",
        name: "Lift coefficient",
        log: false,
        value: |s| s.lift,
    },
];

/// More points than this are thinned.
const POINTS: usize = 800;
/// Runs that can be chosen for a comparison.
const CHOICE: usize = 12;

/// The view.
pub struct History {
    store: Entity<Store>,
    /// Runs beside the selected one.
    others: BTreeSet<u64>,
    _work: Task<()>,
    _subscription: Subscription,
}

/// A history as numbers, for a file.
pub fn table(history: &[Sample]) -> Table {
    let gap = |v: Option<f64>| v.unwrap_or(f64::NAN);
    let row = |s: &Sample| {
        let step = s.step as f64;
        let (r, d, l) = (gap(s.residual), gap(s.drag), gap(s.lift));
        vec![step, s.average_rho, s.max_u, r, d, l]
    };
    let columns = ["step", "average_rho", "max_u", "residual", "drag", "lift"];
    Table {
        columns: columns.map(String::from).to_vec(),
        rows: history.iter().map(row).collect(),
    }
}

/// At most `n` of the values, evenly chosen, with the last one.
fn thin<T: Clone>(all: &[T], n: usize) -> Vec<T> {
    let every = all.len().div_ceil(n).max(1);
    let chosen = all.iter().rev().step_by(every).cloned();
    let mut chosen: Vec<T> = chosen.collect();
    chosen.reverse();
    chosen
}

impl History {
    /// A view of the selected run.
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let observe = cx.observe(&store, |_, _, cx| cx.notify());
        Self {
            store,
            others: BTreeSet::new(),
            _work: Task::ready(()),
            _subscription: observe,
        }
    }

    /// Show a run beside the selected one, or no longer.
    pub fn compare(&mut self, id: u64, cx: &mut Context<Self>) {
        if !self.others.remove(&id) {
            self.others.insert(id);
        }
        let all = self.others.clone();
        self.store.update(cx, |s, cx| s.compare(all, cx));
        cx.notify();
    }

    fn save(&mut self, id: u64, window: &mut Window, cx: &mut Context<Self>) {
        let store = self.store.read(cx);
        let Some(history) = store.history(id) else {
            return;
        };
        let csv = table(history).csv().into_bytes();
        let saved = store.api().save(format!("run-{id}.csv"), csv, cx);
        self._work = cx.spawn_in(window, async move |this, cx| {
            if let Err(e) = saved.await {
                let _ = this.update_in(cx, |_, window, cx| window.push_notification(e, cx));
            }
        });
    }
}

impl Render for History {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let store = self.store.read(cx);
        let selected = store.selected().map(|r| r.id);
        let mut shown: Vec<u64> = selected.into_iter().collect();
        shown.extend(self.others.iter().filter(|id| Some(**id) != selected));
        let shown: Vec<_> = (shown.iter())
            .filter_map(|&id| Some((id, store.run(id)?, store.history(id)?)))
            .collect();
        let plots: Vec<_> = (QUANTITIES.iter())
            .filter_map(|q| {
                let curve = |(id, run, h): &(u64, &olb_view::protocol::Run, &_)| {
                    let h: &std::sync::Arc<Vec<Sample>> = h;
                    let points = h
                        .iter()
                        .filter_map(|s| Some([s.step as f64, (q.value)(s)?]));
                    Curve {
                        name: format!("{id} {}", run.name),
                        points: thin(&points.collect::<Vec<_>>(), POINTS),
                    }
                };
                let curves: Vec<_> = shown.iter().map(curve).collect();
                let any = curves.iter().any(|c| c.points.len() > 1);
                any.then(|| plot(q.id.into(), q.name, "step", curves, q.log, cx))
            })
            .collect();
        let results: Vec<_> = (shown.iter())
            .filter(|_| shown.len() > 1)
            .map(|(id, run, _)| {
                let r = run.report.as_ref();
                let error = r.and_then(|r| r.error.map(|e| number(e.l2)));
                let drag = r.and_then(|r| r.force.as_ref().map(|f| number(f.drag)));
                let text = |name: &str, v: Option<String>| v.map(|v| format!("{name} {v}"));
                let parts = [
                    Some(format!("{id} {}: {} cells", run.name, run.check.cells)),
                    text("error", error),
                    text("drag", drag),
                ];
                let line: Vec<String> = parts.into_iter().flatten().collect();
                div().text_sm().child(line.join(", "))
            })
            .collect();
        let choice: Vec<_> = (store.runs().iter())
            .filter(|r| Some(r.id) != selected)
            .take(CHOICE)
            .map(|r| (r.id, self.others.contains(&r.id)))
            .collect();
        let empty = plots.is_empty();
        let many = !choice.is_empty();
        let choice = choice.into_iter().map(|(id, on)| {
            Button::new(SharedString::from(format!("compare-{id}")))
                .small()
                .label(id.to_string())
                .selected(on)
                .on_click(cx.listener(move |this, _, _, cx| this.compare(id, cx)))
        });
        let choice: Vec<_> = choice.collect();
        let tools = h_flex()
            .gap_2()
            .flex_wrap()
            .child(
                Button::new("save-csv")
                    .small()
                    .label("Save as CSV…")
                    .disabled(empty)
                    .on_click(cx.listener(move |this, _, window, cx| {
                        if let Some(id) = selected {
                            this.save(id, window, cx);
                        }
                    })),
            )
            .when(many, |h| h.child(div().text_sm().child("Compare with run")))
            .children(choice);
        let muted = cx.theme().muted_foreground;
        v_flex()
            .size_full()
            .p_3()
            .gap_4()
            .child(tools)
            .children(results)
            .children(plots)
            .when(empty, |v| {
                let text = "The curves appear as soon as a run has two samples.";
                v.child(div().text_color(muted).child(text))
            })
            .overflow_y_scrollbar()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinning_keeps_the_last() {
        let all: Vec<i32> = (0..1001).collect();
        let few = thin(&all, 100);
        assert!(few.len() <= 100 && few.last() == Some(&1000));
        assert_eq!(thin(&all[..3], 100), [0, 1, 2]);
        assert!(thin::<i32>(&[], 5).is_empty());
    }
}
