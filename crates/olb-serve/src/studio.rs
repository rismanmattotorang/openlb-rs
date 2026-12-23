// SPDX-License-Identifier: GPL-3.0-or-later
//! The built web frontend, served next to the interface it uses.

use axum::body::Bytes;
use axum::extract::{Path as UrlPath, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Extension, Router};
use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::Service;

/// Files of the frontend, read once at the start: a request can only name what is here.
#[derive(Clone, Default)]
pub struct Studio(Arc<BTreeMap<String, (&'static str, Bytes)>>);

const MISSING: &str = "<!doctype html><title>openlb-rs</title><p>The control server is running. \
Build Studio (apps/studio) and pass its <code>dist</code> directory with <code>--studio</code> \
to see it here. The interface is under <code>/api</code>.";

impl Studio {
    /// Read a directory that `npm run build` made.
    pub fn from_dir(dir: &Path) -> io::Result<Self> {
        let mut files = BTreeMap::new();
        read(dir, "", &mut files)?;
        if !files.contains_key("index.html") {
            let text = format!(
                "{}: no index.html; run `npm run build` first",
                dir.display()
            );
            return Err(io::Error::new(io::ErrorKind::NotFound, text));
        }
        Ok(Self(Arc::new(files)))
    }

    fn answer(&self, name: &str) -> Response {
        match self.0.get(name) {
            Some((kind, bytes)) => ([(header::CONTENT_TYPE, *kind)], bytes.clone()).into_response(),
            None if name == "index.html" => axum::response::Html(MISSING).into_response(),
            None => StatusCode::NOT_FOUND.into_response(),
        }
    }
}

fn read(
    dir: &Path,
    prefix: &str,
    files: &mut BTreeMap<String, (&'static str, Bytes)>,
) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = format!("{prefix}{}", entry.file_name().to_string_lossy());
        if entry.file_type()?.is_dir() {
            read(&entry.path(), &format!("{name}/"), files)?;
            continue;
        }
        let kind = match name.rsplit('.').next() {
            Some("html") => "text/html; charset=utf-8",
            Some("js") => "text/javascript",
            Some("css") => "text/css",
            Some("svg") => "image/svg+xml",
            Some("woff2") => "font/woff2",
            Some("wasm") => "application/wasm",
            Some("json") => "application/json",
            _ => "application/octet-stream",
        };
        files.insert(name, (kind, std::fs::read(entry.path())?.into()));
    }
    Ok(())
}

async fn index(Extension(s): Extension<Studio>, State(_): State<Service>) -> Response {
    s.answer("index.html")
}
async fn asset(Extension(s): Extension<Studio>, UrlPath(name): UrlPath<String>) -> Response {
    s.answer(&name)
}

pub(crate) fn router(studio: Studio) -> Router<Service> {
    Router::new()
        .route("/", get(index))
        .route("/{*name}", get(asset))
        .layer(Extension(studio))
}
