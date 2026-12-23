// SPDX-License-Identifier: GPL-3.0-or-later
//! Every check that must pass before a commit, in one command.

use crate::sh::{Res, proofs, root, run};
use crate::{layers, oracle};
use std::process::Command;
use std::time::Instant;

/// Runs steps one after the other and remembers which failed.
#[derive(Default)]
pub struct Steps(Vec<String>);

impl Steps {
    pub fn run(&mut self, name: &str, f: &dyn Fn() -> Res) {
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
            self.0.push(name.to_string());
        }
    }
    pub fn end(self, note: &str) -> Res {
        if self.0.is_empty() {
            println!("\ngate passed{note}");
            Ok(())
        } else {
            Err(format!("gate failed: {}", self.0.join(", ")))
        }
    }
}

pub fn run_all(quick: bool) -> Res {
    let cargo = |args: &[&str]| run(Command::new("cargo").args(args).current_dir(root()));
    let mut steps = Steps::default();
    let mut step = |name: &str, f: &dyn Fn() -> Res| steps.run(name, f);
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
    steps.end(if quick {
        " (quick: without physics, proofs and oracle)"
    } else {
        ""
    })
}
