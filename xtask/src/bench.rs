// SPDX-License-Identifier: GPL-3.0-or-later
//! A/B benchmarks: openlb-rs and OpenLB on the same machine, in alternation.

use crate::oracle;
use crate::sh::{Res, capture, root, run};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

/// Both programs run this many times in alternation; the best rate of each counts. On a
/// machine that is not idle this is far more stable than one long run.
const ROUNDS: usize = 5;

/// Contestants in the order of the report.
const PROGRAMS: [&str; 4] = [
    "openlb-sisd",
    "openlb-simd",
    "openlb-rs-exact",
    "openlb-rs-fast",
];

type Rates = BTreeMap<(String, String), f64>;

/// `[steps] N...`; 0 steps: about 10 million updates per run.
fn sizes(args: &[&str]) -> Res<(usize, Vec<usize>)> {
    let mut numbers = Vec::new();
    for a in args {
        numbers.push(a.parse::<usize>().map_err(|e| format!("{a}: {e}"))?);
    }
    Ok(match numbers[..] {
        [] => (0, vec![64]),
        [n] => (0, vec![n]),
        [steps, ref sizes @ ..] => (steps, sizes.to_vec()),
    })
}

fn steps_for(n: usize, steps: usize) -> usize {
    if steps > 0 {
        steps
    } else {
        (10_000_000 / n.pow(3)).clamp(3, 400)
    }
}

/// `bench P2 [steps] N...`: the same box on more and more processes.
pub fn p2(args: &[&str]) -> Res {
    const PROCESSES: [usize; 3] = [1, 2, 4];
    let (steps, sizes) = sizes(args)?;
    let upstream = oracle::build_parallel()?;
    println!("building openlb-rs with MPI");
    run(Command::new("cargo")
        .args(["build", "--quiet", "--profile", "bench"])
        .args(["-p", "olb-lattice", "--features", "mpi"])
        .args(["--example", "bench_p2"])
        .env("CARGO_TARGET_DIR", root().join("target/bench"))
        .current_dir(root()))?;
    let programs = [
        upstream,
        root().join("target/bench/release/examples/bench_p2"),
    ];
    println!("\nP2: the box of P1 on MPI processes, one block and one thread each.");
    println!("Million cell updates per second of wall time, best of {ROUNDS} x 5 runs.");
    println!("CPU: {}", cpu());
    println!("\n| Edge | Scalar | Processes | openlb-simd | openlb-rs | ratio | Load |");
    println!("|---|---|---|---|---|---|---|");
    for n in sizes {
        let steps = steps_for(n, steps);
        let mut best = Rates::new();
        let mut bits = BTreeMap::new();
        for _ in 0..ROUNDS {
            for processes in PROCESSES {
                for program in &programs {
                    let out = capture(
                        Command::new("mpirun")
                            .args(["-n", &processes.to_string()])
                            .arg(program)
                            .args([n.to_string(), steps.to_string()])
                            .env("RAYON_NUM_THREADS", "1")
                            .current_dir(root().join("target")),
                    )?;
                    for (key, rate) in out.lines().filter_map(parse) {
                        let b = best.entry(key).or_insert(0.0);
                        *b = b.max(rate);
                    }
                    for line in out.lines().filter(|l| l.starts_with("BITS ")) {
                        let w: Vec<&str> = line.split_whitespace().collect();
                        let known = bits.entry(w[1].to_string()).or_insert(w[3].to_string());
                        if known != w[3] {
                            return Err(format!("{processes} processes change the result: {line}"));
                        }
                    }
                }
            }
        }
        if bits.len() != 2 {
            return Err("openlb-rs printed no check of its bits".into());
        }
        for scalar in ["f64", "f32"] {
            for processes in PROCESSES {
                let rate = |who: &str| {
                    let key = (format!("{scalar}/{processes}"), who.to_string());
                    best.get(&key).copied().ok_or(format!("{who}: no result"))
                };
                let (theirs, ours) = (rate("openlb-simd")?, rate("openlb-rs")?);
                println!(
                    "| {n} | {scalar} | {processes} | {theirs:.1} | {ours:.1} | {:.2} | {} |",
                    ours / theirs,
                    load()
                );
            }
        }
        println!(
            "\nAll process counts gave the same bits after {} steps.\n",
            5 * steps + 5
        );
    }
    Ok(())
}

/// `bench P1 [steps] N...`: one table per edge length.
pub fn p1(args: &[&str]) -> Res {
    let (steps, sizes) = sizes(args)?;
    let upstream = oracle::build()?;
    println!("building openlb-rs");
    run(Command::new("cargo")
        .args([
            "build",
            "--quiet",
            "--profile",
            "bench",
            "-p",
            "olb-lattice",
        ])
        .args(["--example", "bench_p1"])
        .env("CARGO_TARGET_DIR", root().join("target/bench"))
        .current_dir(root()))?;
    let programs = [
        upstream.join("bench_p1"),
        upstream.join("bench_p1_simd"),
        root().join("target/bench/release/examples/bench_p1"),
    ];
    println!("\nP1: closed box, D3Q19 BGK, bounce-back walls, one block, 1 thread.");
    println!("Million cell updates per second of processor time, best of {ROUNDS} x 3 runs.");
    println!("CPU: {}", cpu());
    println!(
        "\n| Edge | Scalar | {} | fast / SIMD | Load |",
        PROGRAMS.join(" | ")
    );
    println!("|---|---|{}---|---|", "---|".repeat(PROGRAMS.len()));
    for n in sizes {
        let steps = steps_for(n, steps);
        let best = measure(&programs, n, steps)?;
        for scalar in ["f64", "f32"] {
            let rate = |who: &str| {
                let key = (scalar.to_string(), who.to_string());
                best.get(&key)
                    .copied()
                    .ok_or(format!("{who}: no result for {scalar}"))
            };
            let mut rates = String::new();
            for who in PROGRAMS {
                rates += &format!(" {:.1} |", rate(who)?);
            }
            let ratio = rate("openlb-rs-fast")? / rate("openlb-simd")?;
            println!("| {n} | {scalar} |{rates} {ratio:.2} | {} |", load());
        }
    }
    Ok(())
}

fn measure(programs: &[PathBuf], n: usize, steps: usize) -> Res<Rates> {
    let mut best = Rates::new();
    for _ in 0..ROUNDS {
        for program in programs {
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
    Ok(best)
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
