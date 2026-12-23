// SPDX-License-Identifier: GPL-3.0-or-later
//! Repository automation. Run `cargo xtask help`.
#![forbid(unsafe_code)]

mod bench;
mod gate;
mod gui;
mod layers;
mod oracle;
mod sh;

use std::process::ExitCode;

const HELP: &str = "\
cargo xtask <command>

  oracle [build]            build the OpenLB reference programs into target/oracle
  oracle record [filter]    record golden data into tests/golden
  oracle verify             record into target/golden and compare with tests/golden
  check-layers              enforce the crate layer rule and the unsafe policy
  proofs                    run proofs/verify_propositions.py
  bench P1 [[steps] N...]   cavity3d D3Q19 BGK, openlb-rs next to OpenLB SISD and SIMD
  bench P2 [[steps] N...]   the same box on 1, 2 and 4 MPI processes, next to OpenLB SIMD
  gate [--quick]            every check that must pass before a commit
  gate-gui                  the same for apps/gui, and the test of its page in a browser
  web                       build the page of apps/gui into apps/gui/dist
  app                       build the macOS app into apps/gui/target/openlb-rs.app
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match words.as_slice() {
        ["oracle"] | ["oracle", "build"] => oracle::build().map(|_| ()),
        ["oracle", "record"] => oracle::record(None),
        ["oracle", "record", filter] => oracle::record(Some(filter)),
        ["oracle", "verify"] => oracle::verify(),
        ["check-layers"] => layers::check(),
        ["proofs"] => sh::proofs(),
        ["bench", "P1", rest @ ..] => bench::p1(rest),
        ["bench", "P2", rest @ ..] => bench::p2(rest),
        ["gate-gui"] => gui::gate(),
        ["web"] => gui::web(),
        ["app"] => gui::app(),
        ["gate"] => gate::run_all(false),
        ["gate", "--quick"] => gate::run_all(true),
        [] | ["help" | "--help" | "-h"] => {
            print!("{HELP}");
            Ok(())
        }
        other => Err(format!("unknown command: {}\n\n{HELP}", other.join(" "))),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
