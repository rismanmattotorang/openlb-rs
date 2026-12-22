// SPDX-License-Identifier: GPL-3.0-or-later
//! Small process helpers.

use std::path::{Path, PathBuf};
use std::process::Command;

pub type Res<T = ()> = Result<T, String>;

/// Workspace root, independent of the caller's directory.
pub fn root() -> PathBuf {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    here.parent().unwrap_or(here).to_path_buf()
}

/// Run a command, inheriting stdio, and fail on a non-zero exit status.
pub fn run(cmd: &mut Command) -> Res {
    let shown = format!("{cmd:?}");
    let status = cmd
        .status()
        .map_err(|e| format!("cannot start {shown}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{status} from {shown}"))
    }
}

/// Run a command and return its standard output.
pub fn capture(cmd: &mut Command) -> Res<String> {
    let shown = format!("{cmd:?}");
    let out = cmd
        .output()
        .map_err(|e| format!("cannot start {shown}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(format!(
            "{} from {shown}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

/// Run the proposition checks. They read the lattice tables of the vendored source.
pub fn proofs() -> Res {
    run(Command::new("python3")
        .arg("-I")
        .arg(root().join("proofs/verify_propositions.py")))
}
