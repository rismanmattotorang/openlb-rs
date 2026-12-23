// SPDX-License-Identifier: GPL-3.0-or-later
//! Every check that must pass before a commit, in one command.

use crate::sh::{Res, proofs, root, run};
use crate::{layers, oracle};
use std::process::Command;
use std::time::Instant;

pub fn run_all(quick: bool) -> Res {
    let cargo = |args: &[&str]| run(Command::new("cargo").args(args).current_dir(root()));
    let mut failed = Vec::new();
    let mut step = |name: &str, f: &dyn Fn() -> Res| {
        println!("\n== {name}");
        let start = Instant::now();
        let result = f();
        let state = if result.is_ok() { "ok" } else { "FAILED" };
        println!(
            "== {name}: {state} ({:.1} s)",
            start.elapsed().as_secs_f64()
        );
        if let Err(e) = result {
            eprintln!("{e}");
            failed.push(name.to_string());
        }
    };
    step("format", &|| cargo(&["fmt", "--all", "--check"]));
    step("layers", &layers::check);
    step("clippy", &|| {
        cargo(&[
            "clippy",
            "--quiet",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ])
    });
    step("tests", &|| cargo(&["test", "--quiet", "--workspace"]));
    if !quick {
        step("physics", &|| {
            cargo(&[
                "test",
                "--quiet",
                "--release",
                "-p",
                "olb-case",
                "-p",
                "olb-couplings",
                "--",
                "--ignored",
            ])
        });
        step("proofs", &proofs);
        step("oracle", &oracle::verify);
    }
    if failed.is_empty() {
        println!(
            "\ngate passed{}",
            if quick {
                " (quick: without physics, proofs and oracle)"
            } else {
                ""
            }
        );
        Ok(())
    } else {
        Err(format!("gate failed: {}", failed.join(", ")))
    }
}
