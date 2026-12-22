// SPDX-License-Identifier: GPL-3.0-or-later
//! `olb-tui`: watch and stop the runs of a control server from a terminal, for example over
//! SSH. It keeps no state; closing it leaves the runs alone.
#![forbid(unsafe_code)]

use clap::Parser;
use olb_serve::{Client, ClientError};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{
    Axis, Block, Chart, Dataset, GraphType, List, ListItem, ListState, Paragraph, Wrap,
};
use ratatui::{Frame, symbols};
use serde_json::{Value, json};
use std::process::ExitCode;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "olb-tui", version, about = "Watch the runs of `olb serve`")]
struct Cli {
    /// Port of the control server on this machine
    #[arg(long, default_value_t = 8800)]
    port: u16,
}

/// What the screen shows.
#[derive(Default)]
struct View {
    /// Newest first.
    runs: Vec<Value>,
    selected: usize,
    history: Vec<Value>,
    message: String,
}

impl View {
    fn id(&self) -> Option<u64> {
        self.runs.get(self.selected)?["id"].as_u64()
    }

    /// Ask the server for everything on the screen.
    fn refresh(&mut self, client: &Client) {
        let result = (|| -> Result<(), ClientError> {
            let runs = client.get("/api/runs")?;
            let selected = self.id();
            self.runs = runs.as_array().cloned().unwrap_or_default();
            self.runs.reverse();
            // a new run must not move the selection to another one
            let same = self.runs.iter().position(|r| r["id"].as_u64() == selected);
            self.selected = same.unwrap_or(0);
            self.history = match self.id() {
                Some(id) => {
                    let h = client.get(&format!("/api/runs/{id}/history"))?;
                    h.as_array().cloned().unwrap_or_default()
                }
                None => Vec::new(),
            };
            Ok(())
        })();
        self.message = result
            .err()
            .map_or(String::new(), |e| format!("control server: {e}"));
    }

    fn step(&mut self, down: bool) {
        self.selected = if down {
            (self.selected + 1).min(self.runs.len().saturating_sub(1))
        } else {
            self.selected.saturating_sub(1)
        };
    }

    fn draw(&self, f: &mut Frame<'_>) {
        let [main, foot] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(f.area());
        let [left, right] =
            Layout::horizontal([Constraint::Length(34), Constraint::Min(0)]).areas(main);
        let [facts, chart] =
            Layout::vertical([Constraint::Length(12), Constraint::Min(0)]).areas(right);
        let items = self.runs.iter().map(|r| {
            let status = r["status"].as_str().unwrap_or("?");
            let color = match status {
                "running" => Color::Green,
                "failed" => Color::Red,
                "queued" => Color::Yellow,
                _ => Color::Reset,
            };
            let name = r["name"].as_str().unwrap_or("?");
            let text = format!("{:>4} {name:<16.16} {status}", r["id"]);
            ListItem::new(text).style(Style::new().fg(color))
        });
        let list = List::new(items)
            .block(Block::bordered().title(" Runs "))
            .highlight_style(Style::new().add_modifier(Modifier::REVERSED));
        let mut state = ListState::default().with_selected(Some(self.selected));
        f.render_stateful_widget(list, left, &mut state);
        let lines = self
            .runs
            .get(self.selected)
            .map(facts_of)
            .unwrap_or_default();
        let text = Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .block(Block::bordered().title(" Selected run "));
        f.render_widget(text, facts);
        self.draw_residual(f, chart);
        let help = if self.message.is_empty() {
            Line::from(" up/down: select   s: stop the run   q: quit")
        } else {
            Line::styled(format!(" {}", self.message), Style::new().fg(Color::Red))
        };
        f.render_widget(help, foot);
    }

    fn draw_residual(&self, f: &mut Frame<'_>, area: ratatui::layout::Rect) {
        let sample = |p: &Value| {
            let r = p["residual"].as_f64().filter(|r| *r > 0.0)?;
            Some((p["step"].as_f64()?, r.log10()))
        };
        let points: Vec<(f64, f64)> = self.history.iter().filter_map(sample).collect();
        let block = Block::bordered().title(" Residual, power of ten, over steps ");
        let (Some(first), Some(last)) = (points.first(), points.last()) else {
            f.render_widget(Paragraph::new("no samples yet").block(block), area);
            return;
        };
        let low = points.iter().map(|p| p.1).fold(f64::MAX, f64::min).floor();
        let high = points.iter().map(|p| p.1).fold(f64::MIN, f64::max).ceil();
        let data = Dataset::default()
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::new().fg(Color::Cyan))
            .data(&points);
        let x = Axis::default()
            .bounds([first.0, last.0.max(first.0 + 1.0)])
            .labels([format!("{}", first.0), format!("{}", last.0)]);
        let y = Axis::default()
            .bounds([low, high.max(low + 1.0)])
            .labels([format!("{low}"), format!("{high}")]);
        f.render_widget(
            Chart::new(vec![data]).block(block).x_axis(x).y_axis(y),
            area,
        );
    }
}

fn facts_of(r: &Value) -> Vec<Line<'static>> {
    let number = |v: &Value| match v.as_f64() {
        Some(x) if x != 0.0 && !(1e-3..1e6).contains(&x.abs()) => format!("{x:.3e}"),
        Some(x) => format!("{x:.5}"),
        None => "-".into(),
    };
    let (p, c, report) = (&r["progress"], &r["check"], &r["report"]);
    let (step, steps) = (
        p["step"].as_u64().unwrap_or(0),
        c["steps"].as_u64().unwrap_or(0),
    );
    let mut lines = vec![
        format!(
            "{}  {}  {} cells  Re {}",
            r["name"].as_str().unwrap_or("?"),
            c["lattice"].as_str().unwrap_or("?"),
            c["cells"],
            number(&c["reynolds"]),
        ),
        format!(
            "step {step} of at most {steps} ({}%)",
            step * 100 / steps.max(1)
        ),
        format!(
            "residual {}   largest lattice velocity {}",
            number(&p["residual"]),
            number(&p["max_u"])
        ),
    ];
    if !p["drag"].is_null() {
        lines.push(format!(
            "drag {}   lift {}",
            number(&p["drag"]),
            number(&p["lift"])
        ));
    }
    if !report.is_null() {
        let end = if report["converged"] == true {
            "converged"
        } else {
            "ended"
        };
        lines.push(format!(
            "{end} after {} steps in {} s, {} MLUPS",
            report["steps"],
            number(&report["seconds"]),
            number(&report["mlups"]),
        ));
        if !report["error"].is_null() {
            lines.push(format!(
                "relative error L2 {}",
                number(&report["error"]["l2"])
            ));
        }
    }
    let warnings = c["warnings"].as_array().into_iter().flatten();
    lines.extend(warnings.filter_map(|w| Some(format!("warning: {}", w.as_str()?))));
    lines.extend(r["error"].as_str().map(|e| format!("error: {e}")));
    lines.into_iter().map(Line::from).collect()
}

fn main() -> ExitCode {
    let client = Client::new(Cli::parse().port);
    if let Err(e) = client.get("/api/runs") {
        eprintln!("error: {e}\nStart the server with `olb serve`.");
        return ExitCode::FAILURE;
    }
    let result = ratatui::run(|terminal| -> std::io::Result<()> {
        let mut view = View::default();
        loop {
            view.refresh(&client);
            terminal.draw(|f| view.draw(f))?;
            if !event::poll(Duration::from_millis(500))? {
                continue;
            }
            let Event::Key(key) = event::read()? else {
                continue;
            };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Down | KeyCode::Char('j') => view.step(true),
                KeyCode::Up | KeyCode::Char('k') => view.step(false),
                KeyCode::Char('s') => {
                    if let Some(id) = view.id() {
                        // a refusal (the run is over) shows in the list anyway
                        let _ = client.post(&format!("/api/runs/{id}/stop"), &json!({}));
                    }
                }
                _ => {}
            }
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};

    fn screen(view: &View) -> String {
        let mut t = Terminal::new(TestBackend::new(100, 30)).unwrap();
        t.draw(|f| view.draw(f)).unwrap();
        let buffer = t.backend().buffer().clone();
        let rows = buffer.content.chunks(100);
        rows.map(|r| r.iter().map(|c| c.symbol()).collect::<String>() + "\n")
            .collect()
    }

    #[test]
    fn the_selected_run_is_shown() {
        let sample = |step: u64, r: f64| json!({ "step": step, "residual": r, "max_u": 0.1 });
        let mut view = View {
            runs: vec![
                json!({ "id": 2, "name": "cavity2d", "status": "running",
                    "check": { "lattice": "D2Q9", "cells": 100, "steps": 1000, "reynolds": 100.0, "warnings": ["thin"] },
                    "progress": sample(500, 1e-4), "report": null, "error": null }),
                json!({ "id": 1, "name": "bstep2d", "status": "failed", "check": {}, "progress": null,
                    "report": null, "error": "diverged" }),
            ],
            history: vec![
                sample(1, 1e-2),
                json!({ "step": 2, "residual": null }),
                sample(500, 1e-4),
            ],
            ..View::default()
        };
        let s = screen(&view);
        for text in [
            "cavity2d",
            "running",
            "step 500 of at most 1000 (50%)",
            "warning: thin",
            "-4",
            "q: quit",
        ] {
            assert!(s.contains(text), "{text}\n{s}");
        }
        view.step(true);
        view.step(true);
        view.history.clear();
        view.message = "gone".into();
        let s = screen(&view);
        assert!(
            s.contains("error: diverged") && s.contains("gone") && s.contains("no samples"),
            "{s}"
        );
        assert!(screen(&View::default()).contains("Runs"));
    }

    #[test]
    fn a_missing_server_is_a_message() {
        let mut view = View::default();
        // port 1 needs privileges; nobody listens there
        view.refresh(&Client::new(1));
        assert!(view.message.contains("control server"));
    }
}
