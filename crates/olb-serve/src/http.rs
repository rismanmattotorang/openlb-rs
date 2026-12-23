// SPDX-License-Identifier: GPL-3.0-or-later
//! REST and WebSocket.
//!
//! | Request | Answer |
//! |---|---|
//! | `GET /api/cases`, `/api/cases/{name}` | offered case files |
//! | `POST /api/check` `{case, resolution?}` | cost and warnings |
//! | `POST /api/preview` `{case, resolution?}` | the geometry, see [`olb_case::Preview::to_bytes`] |
//! | `POST /api/surfaces`, body: an STL file | its name for cases and its bounds |
//! | `POST /api/runs` `{case, resolution?, parent?}` | the new run |
//! | `GET /api/runs`, `/api/runs/{id}` | summaries |
//! | `GET /api/runs/{id}/history` | progress samples |
//! | `POST /api/runs/{id}/stop` | ends the run with a checkpoint |
//! | `GET /api/runs/{id}/slice?quantity=speed&axis=2&index=0` | a plane of the flow, below |
//! | `GET /api/runs/{id}/frame` | the whole picture, see [`olb_case::Frame::to_bytes`] |
//! | `GET /api/runs/{id}/files/{name}` | `case.toml`, `<name>.vti`, `<name>.ckpt` |
//! | `GET /api/events` | WebSocket with the progress of all runs |
//!
//! A slice is binary, little-endian: width, height, planes along the axis, step (`u32`), the
//! range of the quantity in the whole picture (2 `f32`), then width × height values (`f32`),
//! NaN in solids.
//!
//! The server has no user accounts. It therefore listens on this machine only and answers
//! only requests that were addressed to this machine by name, so that a web page from
//! elsewhere cannot use it. Use an SSH tunnel for remote work.

use crate::{Service, ServiceError, Studio};
use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, FromRequest as _, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use olb_case::Quantity;
use serde::Deserialize;
use serde_json::{Value, json};
use std::net::SocketAddr;
use tokio::sync::Semaphore;
use tokio::sync::broadcast::error::RecvError;
use tokio_util::io::ReaderStream;

impl IntoResponse for ServiceError {
    fn into_response(self) -> Response {
        let status = match &self {
            Self::Case(_) | Self::Limit(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Self::Missing(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, Json(json!({ "error": self.to_string() }))).into_response()
    }
}

type Answer<T> = Result<T, ServiceError>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Submission {
    case: String,
    resolution: Option<usize>,
    parent: Option<u64>,
}

#[derive(Deserialize)]
struct Plane {
    quantity: String,
    axis: usize,
    index: usize,
}

/// Largest surface that is accepted: five million triangles.
const LARGEST_SURFACE: usize = 1 << 28;

/// Checks at the same time. A check builds the geometry, which can keep a core busy for a
/// while, and it goes on after its client has left.
static CHECKS: Semaphore = Semaphore::const_new(2);

/// Run a check beside the threads of the server.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Answer<T> + Send + 'static) -> Answer<T> {
    let permit = CHECKS.acquire().await;
    let permit = permit.map_err(|_| ServiceError::Conflict("internal error".into()))?;
    let f = move || {
        let _permit = permit;
        f()
    };
    let result = tokio::task::spawn_blocking(f).await;
    result.unwrap_or_else(|_| Err(ServiceError::Conflict("internal error".into())))
}

async fn cases(State(s): State<Service>) -> Answer<Json<Vec<String>>> {
    s.cases().map(Json)
}
async fn case(State(s): State<Service>, Path(name): Path<String>) -> Answer<String> {
    s.case(&name)
}
async fn check(State(s): State<Service>, Json(b): Json<Submission>) -> Answer<Json<Value>> {
    blocking(move || s.check(&b.case, b.resolution))
        .await
        .map(Json)
}
async fn preview(State(s): State<Service>, Json(b): Json<Submission>) -> Answer<Response> {
    let bytes = blocking(move || s.preview(&b.case, b.resolution)).await?;
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], bytes).into_response())
}
async fn surface(State(s): State<Service>, r: Request) -> Response {
    // one after the other, because each may be large
    static ONE: Semaphore = Semaphore::const_new(1);
    let _permit = ONE.acquire().await;
    match Bytes::from_request(r, &()).await {
        Ok(body) => keep(s, body).await.into_response(),
        Err(e) => e.into_response(),
    }
}
async fn keep(s: Service, body: Bytes) -> Answer<(StatusCode, Json<Value>)> {
    let kept = blocking(move || s.keep_surface(&body)).await?;
    Ok((StatusCode::CREATED, Json(kept)))
}
async fn submit(
    State(s): State<Service>,
    Json(b): Json<Submission>,
) -> Answer<(StatusCode, Json<Value>)> {
    let run = blocking(move || s.submit(&b.case, b.resolution, b.parent)).await?;
    Ok((StatusCode::CREATED, Json(run.summary())))
}
// A request that is answered before its body was read can end in a reset connection, and
// the client then loses the answer; so the body is read although nothing is in it.
async fn repeat(
    State(s): State<Service>,
    Path(id): Path<u64>,
    _body: axum::body::Bytes,
) -> Answer<(StatusCode, Json<Value>)> {
    let run = blocking(move || s.repeat(id)).await?;
    Ok((StatusCode::CREATED, Json(run.summary())))
}
async fn runs(State(s): State<Service>) -> Json<Value> {
    Json(s.runs().iter().map(|r| r.summary()).collect())
}
async fn run(State(s): State<Service>, Path(id): Path<u64>) -> Answer<Json<Value>> {
    Ok(Json(s.run(id)?.summary()))
}
async fn history(State(s): State<Service>, Path(id): Path<u64>) -> Answer<Json<Value>> {
    Ok(Json(s.run(id)?.history()))
}
async fn stop(
    State(s): State<Service>,
    Path(id): Path<u64>,
    _body: axum::body::Bytes,
) -> Answer<Json<Value>> {
    Ok(Json(s.stop(id)?.summary()))
}

async fn frame(State(s): State<Service>, Path(id): Path<u64>) -> Answer<Response> {
    let frame = s.run(id)?.frame();
    let frame = frame.ok_or_else(|| ServiceError::Missing("a picture of this run".into()))?;
    // up to a quarter of a gigabyte to copy
    let bytes = tokio::task::spawn_blocking(move || frame.to_bytes()).await;
    let bytes = bytes.map_err(|_| ServiceError::Conflict("internal error".into()))?;
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], bytes).into_response())
}

async fn slice(
    State(s): State<Service>,
    Path(id): Path<u64>,
    Query(p): Query<Plane>,
) -> Answer<Response> {
    let frame = s.run(id)?.frame();
    let frame = frame.ok_or_else(|| ServiceError::Missing("a picture of this run".into()))?;
    let quantity: Quantity = match p.quantity.parse() {
        Ok(q) => q,
        Err(e) => return Err(ServiceError::Conflict(e)),
    };
    let plane = frame.slice(quantity, p.axis, p.index);
    let plane = plane.ok_or_else(|| ServiceError::Missing("this plane".into()))?;
    let mut body = Vec::with_capacity(24 + 4 * plane.values.len());
    let [w, h] = plane.size;
    for v in [w, h, frame.size[p.axis], frame.step as usize] {
        body.extend((v as u32).to_le_bytes());
    }
    let range = frame.range(quantity);
    for v in range.iter().chain(&plane.values) {
        body.extend(v.to_le_bytes());
    }
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], body).into_response())
}

async fn file(State(s): State<Service>, Path((id, name)): Path<(u64, String)>) -> Answer<Response> {
    // in pieces: a checkpoint can be larger than the free memory
    let file = tokio::fs::File::open(s.run(id)?.file(&name)?).await?;
    let length = file.metadata().await?.len();
    let headers = [
        (header::CONTENT_TYPE, "application/octet-stream".to_string()),
        (
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{name}\""),
        ),
        (header::CONTENT_LENGTH, length.to_string()),
    ];
    Ok((headers, Body::from_stream(ReaderStream::new(file))).into_response())
}

async fn events(State(s): State<Service>, up: WebSocketUpgrade) -> Response {
    up.on_upgrade(move |socket| forward(s, socket))
}

async fn forward(s: Service, mut socket: WebSocket) {
    let mut events = s.events();
    loop {
        tokio::select! {
            event = events.recv() => match event {
                Ok(text) => if socket.send(Message::Text(text.into())).await.is_err() { return },
                // a slow client misses samples and goes on with the next one
                Err(RecvError::Lagged(_)) => {}
                Err(RecvError::Closed) => return,
            },
            message = socket.recv() => if !matches!(message, Some(Ok(_))) { return },
        }
    }
}

/// Is `host`, with or without a port, a name of this machine?
fn is_local(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    matches!(name, "localhost" | "127.0.0.1" | "[::1]")
}

/// Browsers name the page behind a request in `Origin`, but not for pictures and links; there
/// `Sec-Fetch-Site` tells. Programs send neither.
fn is_ours(h: &HeaderMap) -> bool {
    let text = |name: &str| h.get(name).map(|v| v.to_str().unwrap_or("?"));
    let host = text("host");
    let origin = text("origin").is_none_or(|o| o.strip_prefix("http://") == host);
    let site = text("sec-fetch-site").is_none_or(|s| matches!(s, "same-origin" | "none"));
    host.is_some_and(is_local) && origin && site
}

/// Refuse requests that a page of another web site or of another local server caused.
async fn local_only(request: Request, next: Next) -> Response {
    if is_ours(request.headers()) {
        next.run(request).await
    } else {
        let error = json!({ "error": "this server answers requests from its own machine only" });
        (StatusCode::FORBIDDEN, Json(error)).into_response()
    }
}

/// All routes.
pub fn router(service: Service, studio: Studio) -> Router {
    Router::new()
        .route("/api/cases", get(cases))
        .route("/api/cases/{name}", get(case))
        .route("/api/check", post(check))
        .route("/api/preview", post(preview))
        .route(
            "/api/surfaces",
            post(surface).layer(DefaultBodyLimit::max(LARGEST_SURFACE)),
        )
        .route("/api/runs", get(runs).post(submit))
        .route("/api/runs/{id}", get(run))
        .route("/api/runs/{id}/history", get(history))
        .route("/api/runs/{id}/stop", post(stop))
        .route("/api/runs/{id}/repeat", post(repeat))
        .route("/api/runs/{id}/slice", get(slice))
        .route("/api/runs/{id}/frame", get(frame))
        .route("/api/runs/{id}/files/{name}", get(file))
        .route("/api/events", get(events))
        .merge(crate::studio::router(studio))
        .layer(middleware::from_fn(local_only))
        .with_state(service)
}

/// Serve on a port of this machine until `end`, then stop all runs with a checkpoint. `ready`
/// receives the address; port 0 lets the system choose.
pub async fn serve(
    service: Service,
    studio: Studio,
    port: u16,
    ready: impl FnOnce(SocketAddr),
    end: impl Future<Output = ()>,
) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    ready(listener.local_addr()?);
    // open connections, such as the one for events, must not delay the end
    let result = tokio::select! {
        r = axum::serve(listener, router(service.clone(), studio)) => r,
        () = end => Ok(()),
    };
    let finished = tokio::task::spawn_blocking(move || service.finish()).await;
    result.and(finished.map_err(std::io::Error::other))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_machine_is_local() {
        for good in [
            "localhost",
            "localhost:80",
            "127.0.0.1:8080",
            "[::1]:1",
            "[::1]",
        ] {
            assert!(is_local(good), "{good}");
        }
        for bad in [
            "",
            "example.org",
            "localhost.example.org",
            "127.0.0.1.nip.io:80",
            "::1",
        ] {
            assert!(!is_local(bad), "{bad}");
        }
        let ours = |pairs: &[(header::HeaderName, &str)]| {
            is_ours(
                &pairs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.parse().unwrap()))
                    .collect(),
            )
        };
        let host = (header::HOST, "localhost:8800");
        assert!(!ours(&[]));
        assert!(ours(std::slice::from_ref(&host)));
        assert!(ours(&[
            host.clone(),
            (header::ORIGIN, "http://localhost:8800")
        ]));
        assert!(!ours(&[
            host.clone(),
            (header::ORIGIN, "https://example.org")
        ]));
        // another server on this machine is a stranger too
        assert!(!ours(&[
            host.clone(),
            (header::ORIGIN, "http://localhost:3000")
        ]));
        let site = header::HeaderName::from_static("sec-fetch-site");
        assert!(ours(&[host.clone(), (site.clone(), "same-origin")]));
        assert!(!ours(&[host.clone(), (site.clone(), "cross-site")]));
        assert!(!ours(&[host.clone(), (site, "same-site")]));
        assert!(!ours(&[host, (header::ORIGIN, "null")]));
        assert!(!ours(&[(header::HOST, "example.org")]));
    }
}
