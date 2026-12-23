// SPDX-License-Identifier: GPL-3.0-or-later
//! The window against a server that only pretends: what is sent, and what is shown.
#![forbid(unsafe_code)]

mod common;

use common::{Screen, open};
use gpui_kit::test::TestWindowExt as _;
use gpui_kit::{App, AppContext as _, Task, TestAppContext};
use olb_gui::api::Opened;
use olb_gui::workspace::View;
use olb_gui::{Api, Method, Reply};
use olb_view::net::{Kind, Net};
use olb_view::protocol::write_frame;
use olb_view::{Grid, Points};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

const CASE: &str = include_str!("../../../../../cases/cavity2d.toml");
const CHECK: &str = r#"{"lattice":"D3Q19","domain_m":[1.0,1.0,1.0],"cells":1000,
    "stored_cells":1000,"fluid_cells":800,"steps":50,"cell_updates":5000.0,
    "population_bytes":7200.0,"output_bytes":10.0,"reynolds":100.0,"mach":0.1,
    "lattice_velocity":0.05,"relaxation_time":0.6,"warnings":["think about this"]}"#;

/// Answers from memory and remembers the questions.
#[derive(Default)]
struct Fake {
    asked: RefCell<Vec<(Method, String, Vec<u8>)>>,
    runs: RefCell<Vec<u64>>,
    offline: RefCell<bool>,
    file: RefCell<Option<(String, Vec<u8>)>>,
    saved: RefCell<Vec<(String, Vec<u8>)>>,
    /// The runs are not over but have done these steps.
    open: Cell<Option<u64>>,
    /// Step of the pictures, if it is not that of the report.
    frame: Cell<Option<u64>>,
    /// The next answer to this path needs five seconds.
    late: Cell<Option<&'static str>>,
}

fn run(id: u64) -> String {
    format!(
        r#"{{"id":{id},"name":"cavity","parent":null,"resolution":null,"status":"finished",
        "error":null,"check":{CHECK},"progress":{{"step":50,"steps":50,"average_rho":1.0,
        "max_u":0.05,"residual":1e-6,"drag":null,"lift":null}},"report":{{"steps":50,
        "converged":true,"error":null,"force":null,"reattachment":null,"seconds":1.0,
        "mlups":2.0,"files":["cavity.vti"]}},"provenance":{{"version":"0.1.0",
        "files":{{"cavity.vti":"0123abcd"}}}}}}"#
    )
}

fn flow() -> Grid {
    let points = Points {
        size: [6, 5, 4],
        spacing: 0.1,
        origin: [0.0; 3],
    };
    let n = points.len();
    Grid {
        points,
        step: 50,
        time: 2.5,
        pressure: (0..n).map(|k| k as f32).collect(),
        velocity: (0..n).map(|k| [k as f32, 0.0, 1.0]).collect(),
    }
}

impl Fake {
    fn answer(&self, method: Method, path: &str) -> Reply {
        if *self.offline.borrow() {
            return Err("no answer from the server".into());
        }
        let text = |t: &str| Ok(t.as_bytes().to_vec());
        match (method, path) {
            (Method::Get, "/api/cases") => text(r#"["cavity2d"]"#),
            (Method::Get, "/api/cases/cavity2d") => text(CASE),
            (Method::Get, "/api/runs") => {
                let state = |text: String| match self.open.get() {
                    Some(step) => {
                        let mut r: serde_json::Value = serde_json::from_str(&text).unwrap();
                        r["status"] = "running".into();
                        r["progress"]["step"] = step.into();
                        r["report"] = serde_json::Value::Null;
                        r.to_string()
                    }
                    None => text,
                };
                let runs = self.runs.borrow();
                let all: Vec<_> = runs.iter().map(|id| state(run(*id))).collect();
                text(&format!("[{}]", all.join(",")))
            }
            (Method::Post, "/api/check") => text(CHECK),
            (Method::Post, "/api/runs") => {
                let mut runs = self.runs.borrow_mut();
                let id = runs.len() as u64 + 1;
                runs.push(id);
                text(&run(id))
            }
            (Method::Post, "/api/preview") => {
                let mut b = b"OLBG".to_vec();
                [1u32, 2, 2, 2]
                    .iter()
                    .for_each(|v| b.extend(v.to_le_bytes()));
                [1.0f64, 0.0, 0.0, 0.0]
                    .iter()
                    .for_each(|v| b.extend(v.to_le_bytes()));
                b.extend([1, 1, 2, 2, 1, 1, 3, 4]);
                Ok(b)
            }
            (Method::Post, "/api/surfaces") => {
                text(r#"{"name":"abc.stl","triangles":4,"low":[0,0,0],"high":[1,1,1]}"#)
            }
            (Method::Get, p) if p.ends_with("/frame") => {
                let step = self.frame.get().unwrap_or(50);
                Ok(write_frame(&Grid { step, ..flow() }))
            }
            (Method::Get, p) if p.ends_with("/case.toml") => text(CASE),
            (Method::Get, p) if p.ends_with("/history") => {
                let sample = |k: u32| {
                    format!(
                        r#"{{"step":{},"steps":50,"average_rho":1.0,"max_u":0.05,
                        "residual":1e-{k},"drag":null,"lift":null}}"#,
                        10 * k
                    )
                };
                text(&format!("[{},{},{}]", sample(1), sample(2), sample(5)))
            }
            _ => Err(format!("{path} does not exist")),
        }
    }
    fn count(&self, path: &str) -> usize {
        self.asked.borrow().iter().filter(|a| a.1 == path).count()
    }
    fn last(&self, path: &str) -> String {
        let asked = self.asked.borrow();
        let found = asked
            .iter()
            .rev()
            .find(|a| a.0 == Method::Post && a.1 == path);
        String::from_utf8_lossy(&found.expect("it was asked").2).into_owned()
    }
}

struct Way(Rc<Fake>);

impl Api for Way {
    fn send(&self, method: Method, path: String, body: Vec<u8>, cx: &App) -> Task<Reply> {
        let reply = self.0.answer(method, &path);
        if self.0.late.get() == Some(path.as_str()) {
            self.0.late.set(None);
            self.0.asked.borrow_mut().push((method, path, body));
            let wait = cx.background_executor().timer(Duration::from_secs(5));
            return cx.background_spawn(async move {
                wait.await;
                reply
            });
        }
        self.0.asked.borrow_mut().push((method, path, body));
        Task::ready(reply)
    }
    fn place(&self) -> String {
        "a test".into()
    }
    fn open(&self, _: &'static str, _: &App) -> Task<Opened> {
        Task::ready(Ok(self.0.file.borrow_mut().take()))
    }
    fn save(&self, name: String, bytes: Vec<u8>, _: &App) -> Task<Result<bool, String>> {
        self.0.saved.borrow_mut().push((name, bytes));
        Task::ready(Ok(true))
    }
}

fn start(cx: &mut TestAppContext) -> (Rc<Fake>, Screen<'_>) {
    let fake = Rc::new(Fake::default());
    let screen = open(cx, Rc::new(Way(fake.clone())));
    (fake, screen)
}

/// R-S1, R-S3: choose, check with cost, warnings and cells, start.
#[gpui_kit::test]
fn a_case_is_checked_and_started(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    assert!(s.label("server-state").contains("a test") && s.has("logo"));
    s.click("case-cavity2d");
    s.click("check");
    assert_eq!(s.label("check-outcome"), "The case is valid.");
    assert!(s.label("cells").contains("2 × 2 × 2"));
    let sent: serde_json::Value = serde_json::from_str(&fake.last("/api/check")).unwrap();
    assert_eq!(sent["case"], CASE);
    assert!(sent["resolution"].is_null());

    s.enter("resolution", "24");
    s.click("start");
    let sent: serde_json::Value = serde_json::from_str(&fake.last("/api/runs")).unwrap();
    assert_eq!(sent["resolution"], 24);
    // the run is shown at once
    assert!(
        s.label("plane-state").contains("step 50"),
        "{}",
        s.label("plane-state")
    );
    assert!(s.has("run-1"));
}

fn later(s: &mut Screen) {
    s.cx.executor().advance_clock(Duration::from_secs(5));
    s.settle();
}

/// An answer about another text is not shown, and a file dialog does not end a check.
#[gpui_kit::test]
fn a_late_check_does_not_mislead(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    s.click("case-cavity2d");
    fake.late.set(Some("/api/check"));
    s.click("check");
    s.enter("field-resolution", "77");
    later(&mut s);
    assert!(!s.has("check-outcome") && !s.has("cells"));

    fake.late.set(Some("/api/check"));
    s.click("check");
    s.click("open-file");
    later(&mut s);
    assert_eq!(s.label("check-outcome"), "The case is valid.");
    s.click("start");
    assert_eq!(*fake.runs.borrow(), [1]);
}

/// A picture is asked for once per state of its run, also if it is older than the run.
#[gpui_kit::test]
fn pictures_come_once(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    let look = |s: &mut Screen| (0..6).for_each(|_| later(s));
    let frame = "/api/runs/1/frame";
    fake.open.set(Some(20));
    fake.frame.set(Some(10));
    fake.runs.borrow_mut().push(1);
    look(&mut s);
    assert_eq!(fake.count(frame), 1);
    fake.open.set(Some(30));
    look(&mut s);
    assert_eq!(fake.count(frame), 2);
    // stopped after the last report of its progress
    fake.open.set(None);
    fake.frame.set(Some(57));
    look(&mut s);
    assert_eq!(fake.count(frame), 3);
    s.workspace.update(s.cx, |w, cx| w.show(View::Plane, cx));
    s.settle();
    assert!(s.label("plane-state").contains("step 57"));
    // only its curves are needed
    fake.runs.borrow_mut().push(2);
    look(&mut s);
    s.workspace.update(s.cx, |w, cx| w.show(View::History, cx));
    s.settle();
    s.click("compare-2");
    look(&mut s);
    assert!(fake.count("/api/runs/2/history") > 0);
    assert_eq!(fake.count("/api/runs/2/frame"), 0);
}

/// A new run is not hidden behind a file.
#[gpui_kit::test]
fn files_come_and_go(cx: &mut TestAppContext) {
    let (_, mut s) = start(cx);
    let store = s.workspace.read_with(s.cx, |w, _| w.store().clone());
    let shown = |s: &mut Screen| store.read_with(s.cx, |s, _| s.file().map(String::from));
    let add = |s: &mut Screen| {
        store.update(s.cx, |s, cx| s.add_file("a.vti".into(), flow(), cx));
        s.settle();
    };
    add(&mut s);
    assert_eq!(shown(&mut s).as_deref(), Some("a.vti"));
    s.click("case-cavity2d");
    s.click("start");
    assert_eq!(shown(&mut s), None);
    s.click("file-a.vti");
    assert_eq!(shown(&mut s).as_deref(), Some("a.vti"));
    s.click("close-a.vti");
    assert_eq!(shown(&mut s), None);
    assert!(!s.has("file-a.vti"));
    store.read_with(s.cx, |s, _| assert!(s.files().is_empty()));
}

/// R-S2: the form changes one value of the text and nothing else.
#[gpui_kit::test]
fn the_form_changes_the_text(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    s.click("case-cavity2d");
    s.enter("field-resolution", "77");
    s.click("check");
    let sent: serde_json::Value = serde_json::from_str(&fake.last("/api/check")).unwrap();
    let text = sent["case"].as_str().unwrap();
    let changed = text.lines().zip(CASE.lines()).filter(|(a, b)| a != b);
    let changed: Vec<_> = changed.map(|c| c.0).collect();
    assert_eq!(changed.len(), 1, "{changed:?}");
    assert!(changed[0].starts_with("resolution = 77"), "{changed:?}");
    // nonsense stays in the form
    s.enter("field-resolution", "x");
    s.click("check");
    let again: serde_json::Value = serde_json::from_str(&fake.last("/api/check")).unwrap();
    assert_eq!(again["case"], text);
}

/// R-S4: a surface goes to the server and its name into the text.
#[gpui_kit::test]
fn a_surface_is_added(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    s.click("case-cavity2d");
    *fake.file.borrow_mut() = Some(("ball.stl".into(), b"bytes of a ball".to_vec()));
    s.click("add-surface");
    assert_eq!(fake.last("/api/surfaces"), "bytes of a ball");
    s.click("check");
    let sent = fake.last("/api/check");
    assert!(
        sent.contains("[[obstacle]]") && sent.contains("abc.stl"),
        "{sent}"
    );
}

/// A series of runs: all are checked, then all start.
#[gpui_kit::test]
fn a_series_starts_one_run_per_value(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    s.click("case-cavity2d");
    s.enter("series-values", "0.5; 0.7; 0.9");
    s.click("start-series");
    assert_eq!(s.label("check-outcome"), "Choose the value that changes.");
    assert_eq!(fake.count("/api/check"), 0);

    // the first field is the length
    s.click("series-field");
    s.window(|w, cx| {
        w.press("down", cx);
        w.press("enter", cx);
    });
    s.settle();
    s.click("start-series");
    assert_eq!((fake.count("/api/check"), fake.runs.borrow().len()), (3, 3));
    let asked = fake.asked.borrow();
    let sent = asked
        .iter()
        .filter(|a| a.0 == Method::Post && a.1 == "/api/runs");
    let sent: Vec<_> = sent
        .map(|a| String::from_utf8_lossy(&a.2).into_owned())
        .collect();
    for (text, value) in sent.iter().zip(["0.5", "0.7", "0.9"]) {
        assert!(text.contains(&format!("length = {value}")), "{text}");
    }
}

/// R-Q4: a lost server is told in words, and the window recovers.
#[gpui_kit::test]
fn a_lost_server_is_told(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    *fake.offline.borrow_mut() = true;
    s.cx.executor().advance_clock(olb_gui::store::SLOW);
    s.settle();
    assert!(s.label("server-state").contains("no answer"));
    s.click("case-cavity2d");
    *fake.offline.borrow_mut() = false;
    s.cx.executor().advance_clock(olb_gui::store::SLOW);
    s.settle();
    assert!(s.label("server-state").contains("a test"));
}

/// R-P1, R-P3: curves, CSV and the report.
#[gpui_kit::test]
fn results_are_saved(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    fake.runs.borrow_mut().extend([1, 2]);
    s.cx.executor().advance_clock(olb_gui::store::SLOW);
    s.settle();
    s.click("run-1");
    s.workspace.update(s.cx, |w, cx| w.show(View::History, cx));
    s.settle();
    assert!(s.label("residual").contains("Residual"));
    s.click("save-csv");
    s.click("compare-2");
    s.click("report");
    let saved = fake.saved.borrow();
    let text = |k: usize| String::from_utf8_lossy(&saved[k].1).into_owned();
    assert_eq!(saved[0].0, "run-1.csv");
    assert_eq!(text(0).lines().count(), 4);
    assert_eq!(saved[1].0, "run-1.html");
    assert!(text(1).contains("0123abcd") && text(1).matches("<img").count() == 2);
    assert!(text(1).contains("Lid-driven"));
}

/// R-N1, R-N2: connect by two clicks, remove, compare, and the text of a network.
#[gpui_kit::test]
fn the_network_is_edited(cx: &mut TestAppContext) {
    let (fake, mut s) = start(cx);
    fake.runs.borrow_mut().extend([1, 2]);
    s.workspace.update(s.cx, |w, cx| w.show(View::Network, cx));
    s.cx.executor().advance_clock(olb_gui::store::SLOW);
    s.settle();
    let analysis = s.workspace.read_with(s.cx, |w, _| w.analysis().clone());
    let net = |s: &mut Screen| analysis.read_with(s.cx, |a, _| a.net().clone());
    assert_eq!(net(&mut s), Net::space());

    // the isosurface is prepared but not connected with the view
    let start = Net::space();
    let id = |k: Kind| start.first(k).unwrap();
    let out: &'static str = format!("out-{}", id(Kind::Isosurface)).leak();
    let into: &'static str = format!("in-{}-0", id(Kind::View)).leak();
    s.click(out);
    assert_eq!(s.label("network-state"), "Now click an input.");
    s.click(into);
    assert_eq!(
        net(&mut s).connections().len(),
        start.connections().len() + 1
    );
    // an output of the wrong type is refused in words
    s.click(format!("out-{}", id(Kind::Source)).leak());
    s.click(into);
    assert!(s.label("network-state").contains("gives something else"));
    // without a waiting output the click takes the connection away
    s.click(into);
    assert_eq!(net(&mut s).connections().len(), start.connections().len());

    s.click("network-compare");
    let runs = net(&mut s);
    assert_eq!(runs.nodes().filter(|n| n.kind == Kind::Source).count(), 2);
    s.click("network-save");
    let saved = fake.saved.borrow_mut().pop().unwrap();
    *fake.file.borrow_mut() = Some(saved);
    s.click("network-space");
    assert_eq!(net(&mut s), Net::space());
    s.click("network-open");
    assert_eq!(net(&mut s), runs);
}

/// R-Q3: processors move, connect and go by keyboard; and the controls show the network.
#[gpui_kit::test]
fn the_network_needs_no_mouse(cx: &mut TestAppContext) {
    let (_, mut s) = start(cx);
    s.workspace.update(s.cx, |w, cx| w.show(View::Network, cx));
    s.settle();
    let analysis = s.workspace.read_with(s.cx, |w, _| w.analysis().clone());
    let net = |s: &mut Screen| analysis.read_with(s.cx, |a, _| a.net().clone());
    let id = Net::space().first(Kind::Volume).unwrap();
    let before = net(&mut s).node(id).unwrap().at;
    s.click(format!("node-{id}").leak());
    s.window(|w, cx| {
        w.press("right", cx);
        w.press("down", cx);
    });
    let after = net(&mut s).node(id).unwrap().at;
    assert_eq!(after, [before[0] + 10.0, before[1] + 10.0]);

    // a value that changes elsewhere
    let field: &'static str = format!("density-{id}").leak();
    let value = |s: &mut Screen| s.window(|w, _| w.find(field).value().map(String::from));
    assert_eq!(value(&mut s).as_deref(), Some("4"));
    let new = olb_view::net::Property::Number(7.5);
    analysis.update(s.cx, |a, cx| a.set(id, "density", new, cx));
    s.settle();
    assert_eq!(value(&mut s).as_deref(), Some("7.5"));

    s.click(format!("node-{id}").leak());
    s.window(|w, cx| w.press("delete", cx));
    s.settle();
    assert!(net(&mut s).node(id).is_none());
}
