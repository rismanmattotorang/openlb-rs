// SPDX-License-Identifier: GPL-3.0-or-later
//! A window without a screen, and helpers to use it.
#![allow(dead_code)]

use gpui_kit::base::Root;
use gpui_kit::test::TestWindowExt as _;
use gpui_kit::{App, AppContext as _, Entity, TestAppContext, Window, WindowHandle, px, size};
use olb_gui::{Api, Store, Workspace};
use std::rc::Rc;
use std::time::{Duration, Instant};

pub struct Screen<'a> {
    pub cx: &'a mut TestAppContext,
    pub window: WindowHandle<Root>,
    pub workspace: Entity<Workspace>,
}

pub fn open(cx: &mut TestAppContext, api: Rc<dyn Api>) -> Screen<'_> {
    cx.update(gpui_kit::init);
    let mut made = None;
    let window = cx.open_window(size(px(1400.0), px(1800.0)), |window, cx| {
        let store = cx.new(|cx| Store::new(api, cx));
        let view = cx.new(|cx| Workspace::new(store, window, cx));
        made = Some(view.clone());
        Root::new(view, window, cx)
    });
    let mut screen = Screen {
        cx,
        window,
        workspace: made.expect("the window was built"),
    };
    screen.settle();
    screen
}

impl Screen<'_> {
    /// Let everything happen that waits for less than a second.
    pub fn settle(&mut self) {
        self.cx.run_until_parked();
        self.cx.executor().advance_clock(Duration::from_millis(600));
        self.cx.run_until_parked();
        self.window(|w, cx| w.render_frame(cx));
        self.cx.run_until_parked();
    }
    pub fn window<R>(&mut self, f: impl FnOnce(&mut Window, &mut App) -> R) -> R {
        let window = self.window.into();
        self.cx
            .update_window(window, |_, w, cx| f(w, cx))
            .expect("the window is open")
    }
    pub fn click(&mut self, id: &'static str) {
        self.window(|w, cx| w.click(id, cx));
        self.settle();
    }
    pub fn label(&mut self, id: &'static str) -> String {
        self.window(|w, _| w.find(id).label().unwrap_or_default().to_string())
    }
    pub fn has(&mut self, id: &'static str) -> bool {
        self.window(|w, _| w.try_find(id).is_some())
    }
    /// Replace the text of a field and leave it.
    pub fn enter(&mut self, id: &'static str, text: &str) {
        self.window(|w, cx| {
            w.click(id, cx);
            w.press(
                if cfg!(target_os = "macos") {
                    "cmd-a"
                } else {
                    "ctrl-a"
                },
                cx,
            );
            w.input(text, cx);
            w.press("enter", cx);
        });
        self.settle();
    }
    /// Wait for something that real threads do.
    pub fn until(&mut self, what: &str, mut done: impl FnMut(&mut Self) -> bool) {
        let start = Instant::now();
        while !done(self) {
            assert!(
                start.elapsed() < Duration::from_secs(240),
                "waited for {what}"
            );
            std::thread::sleep(Duration::from_millis(20));
            self.settle();
        }
    }
}
