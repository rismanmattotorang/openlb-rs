// SPDX-License-Identifier: GPL-3.0-or-later
//! The page. `olb serve` delivers it, so the server is where the page comes from.

use crate::api::{Api, Method, Opened, Reply};
use crate::{Store, Workspace};
use gpui_kit::component::theme::Theme;
use gpui_kit::{App, AppContext as _, Application, ApplicationHandle, Task, WindowOptions};
use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

thread_local! {
    /// The program ends when its handle is dropped.
    static PROGRAM: RefCell<Option<ApplicationHandle>> = const { RefCell::new(None) };
}

struct Page;

fn words(e: JsValue) -> String {
    let text = e.dyn_ref::<js_sys::Error>().map(|e| e.message().into());
    text.unwrap_or_else(|| "the browser refused".to_string())
}

fn window() -> Result<web_sys::Window, String> {
    web_sys::window().ok_or_else(|| "there is no page".to_string())
}

async fn fetch(method: Method, path: String, body: Vec<u8>) -> Reply {
    let init = web_sys::RequestInit::new();
    if method == Method::Post {
        init.set_method("POST");
        init.set_body(&js_sys::Uint8Array::from(&body[..]).into());
    }
    let request = web_sys::Request::new_with_str_and_init(&path, &init).map_err(words)?;
    if method == Method::Post {
        let kind = request.headers().set("Content-Type", "application/json");
        kind.map_err(words)?;
    }
    let answer = JsFuture::from(window()?.fetch_with_request(&request)).await;
    let answer = answer.map_err(|e| format!("no answer from the server: {}", words(e)))?;
    let answer: web_sys::Response = answer.dyn_into().map_err(words)?;
    let bytes = JsFuture::from(answer.array_buffer().map_err(words)?).await;
    let bytes = js_sys::Uint8Array::new(&bytes.map_err(words)?).to_vec();
    if answer.ok() {
        return Ok(bytes);
    }
    let error = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
    let text = error.as_ref().and_then(|e| e["error"].as_str());
    Err(text.map_or(format!("status {}", answer.status()), String::from))
}

fn element<T: JsCast>(tag: &str) -> Result<T, String> {
    let document = window()?.document().ok_or("there is no page")?;
    let element = document.create_element(tag).map_err(words)?;
    element.dyn_into().map_err(|_| "unknown element".into())
}

/// Let the user choose a file. The answer never comes if the browser does not tell that the
/// user chose nothing.
async fn choose(ending: &'static str) -> Opened {
    let input: web_sys::HtmlInputElement = element("input")?;
    input.set_type("file");
    input.set_accept(&format!(".{ending}"));
    let done = js_sys::Promise::new(&mut |resolve, _| {
        let _ = input.add_event_listener_with_callback("change", &resolve);
        let _ = input.add_event_listener_with_callback("cancel", &resolve);
    });
    input.click();
    JsFuture::from(done).await.map_err(words)?;
    let Some(file) = input.files().and_then(|f| f.get(0)) else {
        return Ok(None);
    };
    let bytes = JsFuture::from(file.array_buffer()).await.map_err(words)?;
    Ok(Some((
        file.name(),
        js_sys::Uint8Array::new(&bytes).to_vec(),
    )))
}

fn download(name: &str, bytes: &[u8]) -> Result<(), String> {
    let parts = js_sys::Array::of1(&js_sys::Uint8Array::from(bytes));
    let blob = web_sys::Blob::new_with_u8_array_sequence(&parts).map_err(words)?;
    let address = web_sys::Url::create_object_url_with_blob(&blob).map_err(words)?;
    let link: web_sys::HtmlAnchorElement = element("a")?;
    link.set_href(&address);
    link.set_download(name);
    link.click();
    web_sys::Url::revoke_object_url(&address).map_err(words)
}

impl Api for Page {
    fn send(&self, method: Method, path: String, body: Vec<u8>, cx: &App) -> Task<Reply> {
        cx.spawn(async move |_| fetch(method, path, body).await)
    }
    fn place(&self) -> String {
        let host = window().and_then(|w| w.location().host().map_err(words));
        host.unwrap_or_default()
    }
    fn open(&self, ending: &'static str, cx: &App) -> Task<Opened> {
        cx.spawn(async move |_| choose(ending).await)
    }
    fn save(&self, name: String, bytes: Vec<u8>, _: &App) -> Task<Result<bool, String>> {
        Task::ready(download(&name, &bytes).map(|()| true))
    }
}

/// Start the program in the page.
#[wasm_bindgen(start)]
pub fn start() {
    use gpui_kit::web::{CanvasFontFallback, WebBackendPreference, WebPlatform};

    console_error_panic_hook::set_once();
    gpui_kit::platform::web_init();
    let platform = Rc::new(WebPlatform::new_with_backend_and_font_fallback(
        false,
        WebBackendPreference::Auto,
        CanvasFontFallback::EmojiAndCjk,
    ));
    let program = Application::with_platform(platform).with_assets(crate::icons::Icons);
    let handle = program.run_embedded(|cx: &mut App| {
        gpui_kit::init(cx);
        let fonts: [&'static [u8]; 3] = [
            include_bytes!("../../../web/fonts/Inter-Regular.ttf"),
            include_bytes!("../../../web/fonts/JetBrainsMono-Regular.ttf"),
            include_bytes!("../../../web/fonts/IBMPlexSans-Regular.ttf"),
        ];
        let fonts = fonts.into_iter().map(Cow::Borrowed).collect();
        if let Err(e) = cx.text_system().add_fonts(fonts) {
            web_sys::console::error_1(&format!("fonts: {e}").into());
        }
        Theme::update(cx, |theme| {
            theme.font_family = "Inter Variable".into();
            theme.mono_font_family = "JetBrains Mono".into();
        });
        gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
            let store = cx.new(|cx| Store::new(Rc::new(Page), cx));
            cx.new(|cx| Workspace::new(store, window, cx))
        })
        .detach();
        cx.activate(true);
    });
    PROGRAM.with(|p| *p.borrow_mut() = Some(handle));
}
