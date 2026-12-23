// SPDX-License-Identifier: GPL-3.0-or-later
//! The way to the server. The desktop and the browser each have their own.

use gpui_kit::{App, Task};

/// Kind of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Read.
    Get,
    /// Change.
    Post,
}

/// The body of the answer, or in words why there is none.
pub type Reply = Result<Vec<u8>, String>;

/// Name and contents of a chosen file.
pub type Opened = Result<Option<(String, Vec<u8>)>, String>;

/// A server of `olb serve`, and the files of the user.
pub trait Api {
    /// Send a request without blocking the window. `body` is JSON for all paths except
    /// `/api/surfaces`.
    fn send(&self, method: Method, path: String, body: Vec<u8>, cx: &App) -> Task<Reply>;
    /// Where the server is, for people.
    fn place(&self) -> String;
    /// Let the user choose a file with this ending and read it; `None` if they choose none.
    fn open(&self, _ending: &'static str, _: &App) -> Task<Opened> {
        Task::ready(Err("files cannot be opened here".into()))
    }
    /// Let the user save a file; `false` if they do not want to.
    fn save(&self, _name: String, _bytes: Vec<u8>, _: &App) -> Task<Result<bool, String>> {
        Task::ready(Err("files cannot be saved here".into()))
    }
}
