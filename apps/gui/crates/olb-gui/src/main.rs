// SPDX-License-Identifier: GPL-3.0-or-later
//! The desktop program: `olb-gui [--connect PORT] [--data DIR] [--cases DIR]`.
#![forbid(unsafe_code)]

#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    olb_gui::desktop::main(std::env::args_os().skip(1))
}

#[cfg(target_family = "wasm")]
fn main() {}
