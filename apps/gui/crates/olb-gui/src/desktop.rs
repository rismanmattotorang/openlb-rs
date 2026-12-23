// SPDX-License-Identifier: GPL-3.0-or-later
//! The desktop program. It starts a server of its own, or uses one that runs already.

use crate::api::{Api, Method, Opened, Reply};
use crate::workspace::View;
use crate::{Store, Workspace};
use gpui_kit::{
    App, AppContext as _, Bounds, PathPromptOptions, QuitMode, Task, TitlebarOptions, WindowBounds,
    WindowOptions, px, size,
};
use olb_serve::{Client, Limits, Service, Studio, http};
use std::cell::RefCell;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::Arc;

/// A server on this machine.
pub struct Local {
    client: Client,
    place: String,
}

impl Local {
    /// The server at a port.
    pub fn new(port: u16, place: String) -> Self {
        Self {
            client: Client::new(port),
            place,
        }
    }
}

impl Api for Local {
    fn send(&self, method: Method, path: String, body: Vec<u8>, cx: &App) -> Task<Reply> {
        let client = self.client;
        cx.background_spawn(async move {
            match method {
                Method::Get => client.bytes(&path).map_err(|e| e.to_string()),
                Method::Post => client.post_bytes(&path, &body).map_err(|e| e.to_string()),
            }
        })
    }
    fn place(&self) -> String {
        self.place.clone()
    }
    fn open(&self, ending: &'static str, cx: &App) -> Task<Opened> {
        let chosen = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: None,
        });
        cx.background_spawn(async move {
            let Ok(chosen) = chosen.await else {
                return Ok(None);
            };
            let Some(path) = chosen
                .map_err(|e| e.to_string())?
                .and_then(|p| p.into_iter().next())
            else {
                return Ok(None);
            };
            if !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(ending))
            {
                return Err(format!("{} is no .{ending} file", path.display()));
            }
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            Ok(Some((name.into_owned(), bytes)))
        })
    }
    fn save(&self, name: String, bytes: Vec<u8>, cx: &App) -> Task<Result<bool, String>> {
        let home = std::env::home_dir().unwrap_or_default();
        let chosen = cx.prompt_for_new_path(&home, Some(&name));
        cx.background_spawn(async move {
            let Ok(chosen) = chosen.await else {
                return Ok(false);
            };
            let Some(path) = chosen.map_err(|e| e.to_string())? else {
                return Ok(false);
            };
            let done = std::fs::write(&path, bytes);
            done.map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(true)
        })
    }
}

/// A server inside this program. When it goes, its runs stop with a checkpoint.
pub struct Embedded {
    port: u16,
    end: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Embedded {
    /// Start it; the runs are kept in `data`.
    pub fn start(data: &Path, cases: Option<&Path>) -> Result<Self, String> {
        let service = Service::new(data, cases, Limits::default()).map_err(|e| e.to_string())?;
        let runtime = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
        let (send, receive) = std::sync::mpsc::channel();
        let (end, asked) = tokio::sync::oneshot::channel();
        let failed = send.clone();
        let thread = std::thread::spawn(move || {
            let ready = move |a: std::net::SocketAddr| {
                let _ = send.send(Ok(a.port()));
            };
            let end = async {
                let _ = asked.await;
            };
            let served = http::serve(service, Studio::default(), 0, ready, end);
            if let Err(e) = runtime.block_on(served) {
                let _ = failed.send(Err(e.to_string()));
            }
        });
        let port = receive.recv().map_err(|e| e.to_string())??;
        Ok(Self {
            port,
            end: Some(end),
            thread: Some(thread),
        })
    }
    /// Where it listens.
    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for Embedded {
    fn drop(&mut self) {
        if let Some(end) = self.end.take() {
            let _ = end.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[derive(Debug, Default, PartialEq)]
struct Arguments {
    connect: Option<u16>,
    data: Option<PathBuf>,
    cases: Option<PathBuf>,
    view: Option<View>,
}

const USAGE: &str = "olb-gui [--connect PORT] [--data DIR] [--cases DIR] [--view NAME]

  --connect PORT  use the server at this port instead of an own one
  --data DIR      where the own server keeps runs (default: ~/openlb-rs/runs)
  --cases DIR     case files to offer (default: those of the app, else ./cases)
  --view NAME     what to show first: case, plane, space, history or network";

fn arguments(mut all: impl Iterator<Item = OsString>) -> Result<Arguments, String> {
    let mut a = Arguments::default();
    while let Some(name) = all.next() {
        let name = name.to_string_lossy().into_owned();
        let mut value = || all.next().ok_or(format!("{name} needs a value"));
        match name.as_str() {
            "--connect" => {
                let port = value()?.to_string_lossy().parse();
                a.connect = Some(port.map_err(|_| "--connect needs a port".to_string())?);
            }
            "--data" => a.data = Some(value()?.into()),
            "--view" => {
                let name = value()?.to_string_lossy().into_owned();
                a.view = Some(View::from_name(&name).ok_or(format!("no view {name}"))?);
            }
            "--cases" => a.cases = Some(value()?.into()),
            _ => return Err(format!("unknown argument {name}\n\n{USAGE}")),
        }
    }
    Ok(a)
}

/// The cases inside a macOS app: `openlb-rs.app/Contents/Resources/cases`.
fn bundled() -> Option<PathBuf> {
    let program = std::env::current_exe().ok()?;
    let cases = program.parent()?.parent()?.join("Resources/cases");
    cases.is_dir().then_some(cases)
}

/// Run the program.
pub fn main(all: impl Iterator<Item = OsString>) -> ExitCode {
    match arguments(all).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// macOS gives almost no time to a program whose window is hidden. That would stop the runs
/// of a server inside this program, so it says that it works on something the user wants.
#[cfg(target_os = "macos")]
fn keep_working() -> impl Sized {
    use objc2_foundation::{NSActivityOptions, NSProcessInfo, ns_string};
    let options = NSActivityOptions::UserInitiatedAllowingIdleSystemSleep;
    NSProcessInfo::processInfo().beginActivityWithOptions_reason(options, ns_string!("simulations"))
}
#[cfg(not(target_os = "macos"))]
fn keep_working() -> impl Sized {}

/// Stop the own runs with a checkpoint when the program ends. On macOS nothing after the main
/// loop runs, and tasks get only a fraction of a second, so this waits inside the handler.
pub fn stop_at_end(server: Rc<RefCell<Option<Embedded>>>, cx: &App) {
    cx.on_app_quit(move |_| {
        drop(server.borrow_mut().take());
        std::future::ready(())
    })
    .detach();
}

fn run(a: Arguments) -> Result<(), String> {
    let (api, server) = match a.connect {
        Some(port) => (Local::new(port, format!("localhost:{port}")), None),
        None => {
            let home = std::env::home_dir().unwrap_or_default();
            let data = a.data.unwrap_or_else(|| home.join("openlb-rs/runs"));
            let cases = a.cases.or_else(bundled).unwrap_or_else(|| "cases".into());
            let cases = cases.is_dir().then_some(cases);
            let server = Embedded::start(&data, cases.as_deref())?;
            let place = format!("the server in this window, runs in {}", data.display());
            (Local::new(server.port(), place), Some(server))
        }
    };
    let working = server.as_ref().map(|_| keep_working());
    let view = a.view;
    let server = Rc::new(RefCell::new(server));
    let own = server.clone();
    gpui_kit::application()
        .with_assets(crate::icons::Icons)
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(move |cx| {
            gpui_kit::init(cx);
            stop_at_end(own, cx);
            open(Rc::new(api), view, cx);
            cx.activate(true);
        });
    drop(server);
    drop(working);
    Ok(())
}

/// Open the window.
pub fn open(api: Rc<dyn Api>, view: Option<View>, cx: &mut App) {
    let bounds = Bounds::centered(None, size(px(1280.0), px(800.0)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(TitlebarOptions {
            title: Some("openlb-rs".into()),
            ..Default::default()
        }),
        // where the system takes it from the window
        icon: image::load_from_memory(crate::icons::LOGO)
            .ok()
            .map(|i| Arc::new(i.into_rgba8())),
        ..Default::default()
    };
    gpui_kit::open_window(options, cx, move |window, cx| {
        let store = cx.new(|cx| Store::new(api, cx));
        cx.new(|cx| {
            let mut all = Workspace::new(store, window, cx);
            if let Some(view) = view {
                all.show(view, cx);
            }
            all
        })
    })
    .detach();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_checked() {
        let parse = |all: &[&str]| arguments(all.iter().map(OsString::from));
        assert_eq!(parse(&[]).unwrap(), Arguments::default());
        let a = parse(&["--connect", "8800", "--cases", "x"]).unwrap();
        assert_eq!((a.connect, a.cases), (Some(8800), Some("x".into())));
        for bad in [
            &["--connect"][..],
            &["--connect", "x"],
            &["--what"],
            &["--view", "x"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
