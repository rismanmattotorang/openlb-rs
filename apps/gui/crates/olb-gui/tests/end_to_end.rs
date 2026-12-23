// SPDX-License-Identifier: GPL-3.0-or-later
//! The window with the real server inside: from the case to the picture.
#![forbid(unsafe_code)]

mod common;

use common::open;
use gpui_kit::TestAppContext;
use olb_gui::desktop::{Embedded, Local, stop_at_end};
use olb_gui::workspace::View;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

#[gpui_kit::test]
fn a_cavity_runs_from_the_window(cx: &mut TestAppContext) {
    // real threads answer
    cx.executor().allow_parking();
    let data = std::env::temp_dir().join(format!("olb-gui-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../cases");
    let server = Embedded::start(&data, Some(&cases)).unwrap();
    let api = Rc::new(Local::new(server.port(), "the test".into()));
    let mut s = open(cx, api);
    s.until("the cases", |s| s.has("case-cavity2d"));
    s.click("case-cavity2d");
    s.until("the text", |s| s.has("field-resolution"));
    s.enter("resolution", "24");
    s.click("check");
    s.until("the check", |s| s.has("check-outcome"));
    assert_eq!(s.label("check-outcome"), "The case is valid.");
    s.click("start");
    s.until("the run", |s| s.has("run-1"));
    let store = s.workspace.read_with(s.cx, |w, _| w.store().clone());
    s.until("the end of the run", |s| {
        store.read_with(s.cx, |s, _| s.run(1).is_some_and(|r| !r.status.is_open()))
    });
    let last = store.read_with(s.cx, |s, _| s.run(1).unwrap().report.clone().unwrap().steps);
    s.until("the last picture", |s| {
        store.read_with(s.cx, |s, _| s.picture().is_some_and(|g| g.step == last))
    });
    s.settle();

    // the lid moves the fluid to the right above the vortex and to the left below it
    let g = store.read_with(s.cx, |s, _| s.picture().unwrap().clone());
    let [nx, ny, _] = g.points.size;
    let u = |y: usize| g.velocity[g.points.index([nx / 2, y, 0])][0];
    assert!(
        u(ny - 2) > 0.1 && u(ny / 4) < -0.01,
        "{} {}",
        u(ny - 2),
        u(ny / 4)
    );
    assert!(s.label("plane-state").contains(&format!("step {last}")));
    s.workspace.update(s.cx, |w, cx| w.show(View::History, cx));
    s.settle();
    assert!(s.has("residual") && s.has("max-u"));
    drop(server);
    std::fs::remove_dir_all(&data).unwrap();
}

/// Nothing after the main loop runs on macOS, so the end of the program itself has to stop the
/// runs with a checkpoint.
#[gpui_kit::test]
fn the_end_of_the_program_keeps_the_runs(cx: &mut TestAppContext) {
    cx.executor().allow_parking();
    let data = std::env::temp_dir().join(format!("olb-gui-end-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let server = Embedded::start(&data, None).unwrap();
    let client = olb_serve::Client::new(server.port());
    let own = Rc::new(RefCell::new(Some(server)));
    cx.update(|cx| stop_at_end(own.clone(), cx));
    let case = include_str!("../../../../../cases/cavity2d.toml")
        .replace("max_time = 60.0", "max_time = 60000.0")
        .replace("residual = 1e-6", "");
    let body = serde_json::json!({ "case": case, "resolution": 16 });
    client.post("/api/runs", &body).unwrap();
    let running = || {
        let run: serde_json::Value =
            serde_json::from_slice(&client.bytes("/api/runs/1").unwrap()).unwrap();
        run["progress"]["step"].as_u64() > Some(0)
    };
    while !running() {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    cx.quit();
    assert!(own.borrow().is_none());
    let left: Vec<_> = (std::fs::read_dir(&data).unwrap())
        .filter_map(|d| std::fs::read_dir(d.unwrap().path()).ok())
        .flatten()
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect();
    assert!(left.iter().any(|f| f.ends_with(".ckpt")), "{left:?}");
    std::fs::remove_dir_all(&data).unwrap();
}
