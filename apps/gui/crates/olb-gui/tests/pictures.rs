// SPDX-License-Identifier: GPL-3.0-or-later
//! Every view, drawn by the real renderer of the window but without a screen. With
//! `OLB_PICTURES=dir` the pictures are written there. Without a GPU the test says so and passes.
#![forbid(unsafe_code)]

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn main() {
    offscreen::main();
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn main() {
    println!("skipped: this system draws to screens only");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod offscreen {
    use gpui_kit::component::theme::{Theme, ThemeMode};
    use gpui_kit::test::TestWindowExt as _;
    use gpui_kit::{
        AnyWindowHandle, App, AppContext as _, Entity, HeadlessAppContext, Window, base::Root,
    };
    use gpui_kit::{platform, px, size};
    use image::RgbaImage;
    use olb_gui::desktop::{Embedded, Local};
    use olb_gui::workspace::View;
    use olb_gui::{Store, Workspace};
    use olb_view::net::Kind;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    struct Stage {
        cx: HeadlessAppContext,
        window: AnyWindowHandle,
        workspace: Entity<Workspace>,
        out: Option<PathBuf>,
    }

    impl Stage {
        fn settle(&mut self) {
            self.cx.run_until_parked();
            self.cx.advance_clock(Duration::from_millis(600));
            self.cx.run_until_parked();
            let draw = |_, window: &mut Window, cx: &mut App| {
                window.refresh();
                window.draw(cx).clear(cx);
            };
            self.cx.update_window(self.window, draw).unwrap();
        }
        fn until(&mut self, what: &str, mut done: impl FnMut(&mut Self) -> bool) {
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
        fn has(&mut self, id: &'static str) -> bool {
            let find = |_, w: &mut Window, _: &mut App| w.try_find(id).is_some();
            self.cx.update_window(self.window, find).unwrap()
        }
        fn click(&mut self, id: &'static str) {
            let click = |_, w: &mut Window, cx: &mut App| w.click(id, cx);
            self.cx.update_window(self.window, click).unwrap();
            self.settle();
        }
        fn show(&mut self, view: View) {
            self.cx
                .update_entity(&self.workspace.clone(), |w, cx| w.show(view, cx));
            for _ in 0..4 {
                self.settle();
            }
        }
        fn shot(&mut self, name: &str) -> RgbaImage {
            let image = self.cx.capture_screenshot(self.window).unwrap();
            if let Some(out) = &self.out {
                image.save(out.join(format!("{name}.png"))).unwrap();
            }
            image
        }
    }

    /// Share of the pixels with a strong colour; the controls are grey.
    fn vivid(image: &RgbaImage) -> f64 {
        let strong = |p: &&image::Rgba<u8>| {
            let [r, g, b, _] = p.0;
            r.max(g).max(b) - r.min(g).min(b) > 60
        };
        image.pixels().filter(strong).count() as f64 / f64::from(image.width() * image.height())
    }

    pub fn main() {
        match platform::current_headless_renderer() {
            Ok(Some(_)) => {}
            Ok(None) => return println!("skipped: no renderer"),
            Err(e) => return println!("skipped: {e}"),
        }
        let out = std::env::var_os("OLB_PICTURES").map(PathBuf::from);
        let data = std::env::temp_dir().join(format!("olb-gui-pictures-{}", std::process::id()));
        let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../cases");
        let server = Embedded::start(&data, Some(&cases)).unwrap();
        let api = Rc::new(Local::new(
            server.port(),
            "the server in this window".into(),
        ));

        let mut cx = HeadlessAppContext::with_platform(
            platform::current_platform(true).text_system(),
            Arc::new(olb_gui::icons::Icons),
            platform::current_headless_renderer,
        );
        cx.allow_parking();
        cx.update(gpui_kit::init);
        cx.update(|cx| Theme::change(ThemeMode::Light, None, cx));
        let mut made = None;
        let window = cx
            .open_window(size(px(1280.0), px(800.0)), |window, cx| {
                let store = cx.new(|cx| Store::new(api, cx));
                let view = cx.new(|cx| Workspace::new(store, window, cx));
                made = Some(view.clone());
                cx.new(|cx| Root::new(view, window, cx))
            })
            .unwrap();
        let mut s = Stage {
            cx,
            window: window.into(),
            workspace: made.unwrap(),
            out,
        };
        let store = s.workspace.read_with(&s.cx, |w, _| w.store().clone());
        s.until("the cases", |s| {
            store.read_with(&s.cx, |s, _| !s.cases().is_empty())
        });
        s.shot("start");
        let empty = {
            s.show(View::Plane);
            vivid(&s.shot("empty"))
        };

        let text = std::fs::read_to_string(cases.join("cavity3d.toml")).unwrap();
        let case = olb_view::protocol::Submission {
            case: text,
            resolution: Some(20),
            ..Default::default()
        };
        let begun = s.cx.update_entity(&store, |s, cx| s.submit(&case, cx));
        begun.detach();
        s.until("a picture of the flow", |s| {
            store.read_with(&s.cx, |s, _| s.picture().is_some_and(|g| g.step > 100))
        });
        for (view, name) in [
            (View::Plane, "plane"),
            (View::Space, "space"),
            (View::History, "history"),
            (View::Network, "network"),
            (View::Case, "case"),
        ] {
            s.show(view);
            let share = vivid(&s.shot(name));
            println!("{name}: {:.1} % of the pixels are coloured", 100.0 * share);
            if matches!(view, View::Plane | View::Space) {
                assert!(share > empty + 0.05, "the flow is missing in {name}");
            }
        }
        s.show(View::Space);
        // everything that the view in space can show at once
        let analysis = s.workspace.read_with(&s.cx, |w, _| w.analysis().clone());
        s.cx.update_entity(&analysis, |a, cx| {
            let find = |k| a.net().first(k);
            let layers = [Kind::Isosurface, Kind::Streamlines, Kind::Slice].map(find);
            layers
                .into_iter()
                .flatten()
                .for_each(|id| a.show(id, true, cx));
        });
        let before = s.shot("space-before");
        s.show(View::Space);
        let layers = s.shot("space-layers");
        let other = before.pixels().zip(layers.pixels()).filter(|(a, b)| a != b);
        let share = other.count() as f64 / f64::from(before.width() * before.height());
        println!("layers: {:.1} % of the pixels changed", 100.0 * share);
        assert!(share > 0.02, "the layers are missing");
        s.click("case-cylinder2d");
        s.until("the text", |s| s.has("field-resolution"));
        s.click("check");
        s.until("the check", |s| s.has("cells"));
        s.shot("checked");
        s.cx.update(|cx| Theme::change(ThemeMode::Dark, None, cx));
        s.show(View::Space);
        s.shot("space-dark");
        drop(s);
        drop(server);
        std::fs::remove_dir_all(&data).unwrap();
        println!("ok");
    }
}
