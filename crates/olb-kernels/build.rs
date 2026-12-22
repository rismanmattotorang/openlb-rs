// SPDX-License-Identifier: GPL-3.0-or-later
//! Generates the collision kernels (SPECS.md, section 4.5).
use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    let out = std::env::var_os("OUT_DIR").map(PathBuf::from);
    let out = out.ok_or_else(|| std::io::Error::other("OUT_DIR is not set"))?;
    std::fs::write(out.join("kernels.rs"), olb_codegen::module())
}
