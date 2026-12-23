// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: a run that several processes share gives the report and the files of a single process.
//! Threads stand in for processes.
use olb_case::{Case, CaseError, Options, Report};
use olb_comm::{Communicator, Solo, Threads};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A cylinder between two openings: curved walls, a force in every step, a velocity that rises.
const CYLINDER: &str = include_str!("../../../cases/cylinder2d.toml");
/// Blood: a viscosity in every cell.
const BLOOD: &str = include_str!("../../../cases/blood_channel2d.toml");
/// Heated air: two lattices, a residual that needs the temperature.
const HEATED: &str = include_str!("../../../cases/natural_convection2d.toml");

/// The case on a coarse grid for a number of intervals, with a series of images.
fn case(text: &str, resolution: usize, intervals: f64) -> Case {
    let (head, run) = text.split_once("[run]\n").unwrap();
    let interval = run.lines().find(|l| l.starts_with("interval")).unwrap();
    let value = interval.split(['=', '#']).nth(1).unwrap();
    let interval = value.trim().parse::<f64>().unwrap() / 5.0;
    let ramp = if text == CYLINDER { interval } else { 0.0 };
    let end = interval * intervals;
    let run = format!(
        "max_time = {end}\ninterval = {interval}\nstart_up = {ramp}\nresidual = 1e-12\nseries = true\n"
    );
    let case = Case::from_toml(&format!("{head}[run]\n{run}")).unwrap();
    case.with_resolution(resolution)
}

fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let (mut all, mut open) = (Vec::new(), vec![dir.to_path_buf()]);
    while let Some(d) = open.pop() {
        for entry in std::fs::read_dir(d).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                open.push(path);
            } else {
                let name = path.strip_prefix(dir).unwrap().to_path_buf();
                all.push((name, std::fs::read(path).unwrap()));
            }
        }
    }
    all.sort();
    all
}

/// Everything but the times and the paths.
fn numbers(r: &Report) -> String {
    let all = (r.steps, r.converged, r.residual, r.viscosity_at_bound);
    format!("{all:?} {:?} {:?} {:?}", r.error, r.force, r.reattachment)
}

fn run(
    case: &Case,
    out: &Path,
    resume: Option<&Path>,
    processes: Arc<dyn Communicator>,
    blocks: usize,
) -> Report {
    let options = Options {
        blocks,
        processes,
        output: Some(out.to_path_buf()),
        resume: resume.map(Path::to_path_buf),
        ..Options::default()
    };
    case.run(&options, &mut |_| {}).unwrap()
}

#[test]
fn processes_change_neither_report_nor_files() {
    let dir = std::env::temp_dir().join(format!("olb-processes-{}", std::process::id()));
    for (text, resolution) in [(CYLINDER, 10), (BLOOD, 16), (HEATED, 20)] {
        let (half, whole) = (case(text, resolution, 2.0), case(text, resolution, 5.0));
        let to = |what: &str| dir.join(whole.name()).join(what);
        let solo = || Arc::new(Solo);
        run(&half, &to("half"), None, solo(), 1);
        let checkpoint = to("half").join(format!("{}.ckpt", half.name()));
        for (k, resume) in [None, Some(&*checkpoint)].into_iter().enumerate() {
            let expected = run(&whole, &to(&format!("one{k}")), resume, solo(), 1);
            let written = files(&to(&format!("one{k}")));
            assert!(written.len() > 5);
            for (n, blocks) in [(2, 1), (3, 2)] {
                let out = to(&format!("{n}-{k}"));
                let reports: Vec<Report> = std::thread::scope(|s| {
                    let threads: Vec<_> = (Threads::group(n).into_iter())
                        .map(|c| {
                            let (whole, out) = (&whole, &out);
                            s.spawn(move || run(whole, out, resume, Arc::new(c), blocks))
                        })
                        .collect();
                    threads.into_iter().map(|t| t.join().unwrap()).collect()
                });
                assert_eq!(numbers(&reports[0]), numbers(&expected), "{n} processes");
                for other in &reports[1..] {
                    assert!(other.files.is_empty() && other.error.is_none());
                    assert_eq!(other.steps, expected.steps);
                    assert_eq!(other.residual.to_bits(), expected.residual.to_bits());
                }
                assert!(files(&out) == written, "{}: {n} processes", whole.name());
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Machines differ: one process may want more blocks, or have another file.
#[test]
fn processes_agree_before_they_start() {
    let same = case(BLOOD, 16, 1.0);
    let together = |cases: [&Case; 2]| {
        std::thread::scope(|s| {
            let threads: Vec<_> = Threads::group(2)
                .into_iter()
                .zip(cases)
                .map(|(c, case)| {
                    let options = Options {
                        blocks: 1 + 3 * c.rank(),
                        processes: Arc::new(c),
                        ..Options::default()
                    };
                    s.spawn(move || case.run(&options, &mut |_| {}))
                })
                .collect();
            let ends = threads.into_iter().map(|t| t.join().ok());
            ends.collect::<Vec<_>>()
        })
    };
    let alone = same.run(&Options::default(), &mut |_| {}).unwrap();
    for report in together([&same, &same]) {
        let report = report.unwrap().unwrap();
        assert_eq!(report.residual.to_bits(), alone.residual.to_bits());
    }
    let ends = together([&same, &case(BLOOD, 18, 1.0)]);
    assert!(matches!(ends[1], Some(Err(CaseError::Processes(1)))));
    // the first process waits for a message and finds the other one gone
    assert!(ends[0].is_none());
}
