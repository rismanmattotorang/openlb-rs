// SPDX-License-Identifier: GPL-3.0-or-later
//! A/B benchmarks: openlb-rs and OpenLB on the same machine, in alternation.

use crate::oracle;
use crate::sh::{Res, capture, root, run};
use std::collections::BTreeMap;
use std::process::Command;

/// Both programs run this many times in alternation; the best rate of each counts. On a
/// machine that is not idle this is far more stable than one long run.
const ROUNDS: usize = 3;

pub fn p1(args: &[&str]) -> Res {
    let number = |k: usize, default: usize| {
        args.get(k)
            .map_or(Ok(default), |a| a.parse().map_err(|e| format!("{a}: {e}")))
    };
    let (n, steps): (usize, usize) = (number(0, 64)?, number(1, 20)?);
    let upstream = oracle::build()?.join("bench_p1");
    let target = root().join("target/native");
    println!("building openlb-rs with target-cpu=native");
    run(Command::new("cargo")
        .args([
            "build",
            "--quiet",
            "--profile",
            "bench",
            "-p",
            "olb-lattice",
            "--example",
            "bench_p1",
        ])
        .env("RUSTFLAGS", "-C target-cpu=native")
        .env("CARGO_TARGET_DIR", &target)
        .current_dir(root()))?;
    let ours = target.join("release/examples/bench_p1");
    let mut best: BTreeMap<(String, String), f64> = BTreeMap::new();
    for _ in 0..ROUNDS {
        for program in [&upstream, &ours] {
            let out = capture(
                Command::new(program)
                    .args([n.to_string(), steps.to_string()])
                    .env("RAYON_NUM_THREADS", "1")
                    .current_dir(root().join("target")),
            )?;
            for (key, rate) in out.lines().filter_map(parse) {
                let b = best.entry(key).or_insert(0.0);
                *b = b.max(rate);
            }
        }
    }
    println!(
        "\nP1: closed box {n}^3, D3Q19 BGK, bounce-back walls, 1 thread, best of {ROUNDS} x 3 x {steps} steps"
    );
    println!("CPU: {}   load: {}", cpu(), load());
    let get = |who: &str, scalar: &str| best.get(&(scalar.to_string(), who.to_string())).copied();
    for scalar in ["f64", "f32"] {
        let (Some(a), Some(b)) = (get("openlb-sisd", scalar), get("openlb-rs", scalar)) else {
            return Err(format!("no result for {scalar}"));
        };
        println!(
            "{scalar}   OpenLB SISD {a:7.2} MLUPS   openlb-rs {b:7.2} MLUPS   ratio {:.2}",
            b / a
        );
    }
    Ok(())
}

/// `RESULT <program> <scalar> <n> <steps> <mlups>`
fn parse(line: &str) -> Option<((String, String), f64)> {
    let w: Vec<&str> = line.split_whitespace().collect();
    let ["RESULT", who, scalar, _, _, rate] = w[..] else {
        return None;
    };
    Some(((scalar.to_string(), who.to_string()), rate.parse().ok()?))
}

fn cpu() -> String {
    let mac = capture(Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]));
    if let Ok(name) = mac {
        return name.trim().to_string();
    }
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let line = info.lines().find(|l| l.starts_with("model name"));
    line.and_then(|l| l.split(':').nth(1))
        .unwrap_or("unknown")
        .trim()
        .to_string()
}

fn load() -> String {
    let out = capture(&mut Command::new("uptime")).unwrap_or_default();
    out.split("load")
        .nth(1)
        .and_then(|l| l.split(':').nth(1))
        .unwrap_or("unknown")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_result_lines_count() {
        let r = super::parse("RESULT openlb-rs f64 64 20 12.5");
        assert_eq!(r, Some((("f64".into(), "openlb-rs".into()), 12.5)));
        assert_eq!(super::parse("[initialize] Version"), None);
    }
}
