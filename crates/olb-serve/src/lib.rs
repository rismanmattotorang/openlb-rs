// SPDX-License-Identifier: GPL-3.0-or-later
//! The control plane (SPECS.md, section 8.1): one process owns the runs, everything else
//! looks at them. Closing a frontend never stops a run.
//!
//! [`Service`] is the control plane itself, without a network: agents and tests use it
//! directly. [`http`] puts it behind REST and WebSocket on the local machine.
#![forbid(unsafe_code)]

mod client;
pub mod http;
mod json;
mod service;
mod studio;

pub use client::{Client, ClientError};
pub use json::{check as check_json, progress as progress_json};
pub use service::{Limits, Run, RunId, Service, ServiceError, Status};
pub use studio::Studio;
