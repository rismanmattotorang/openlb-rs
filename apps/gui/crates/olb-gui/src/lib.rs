// SPDX-License-Identifier: GPL-3.0-or-later
//! The graphical frontend of openlb-rs (`docs/gui/SPECS-GUI.md`). The same views run in a
//! window of the desktop and in a browser; [`desktop`] and [`web`] start them.
#![forbid(unsafe_code)]

pub mod analysis;
pub mod api;
pub mod case;
#[cfg(not(target_family = "wasm"))]
pub mod desktop;
pub mod form;
pub mod geometry;
pub mod history;
pub mod icons;
pub mod network;
pub mod picture;
pub mod plane;
pub mod plot;
pub mod properties;
pub mod report;
pub mod space;
pub mod store;
pub mod transfer;
#[cfg(target_family = "wasm")]
pub mod web;
pub mod workspace;

pub use api::{Api, Method, Reply};
pub use store::Store;
pub use workspace::Workspace;
