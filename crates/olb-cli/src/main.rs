// SPDX-License-Identifier: GPL-3.0-or-later
//! `olb`: check and run cases from the command line.
#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use olb_case::{Case, Options, Progress, Report};
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "olb",
    version,
    about = "Lattice Boltzmann simulations from case files"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check a case and show what it will cost
    Check {
        /// Case file (TOML)
        case: PathBuf,
        /// Cells per characteristic length, instead of the value in the file
        #[arg(long)]
        resolution: Option<usize>,
    },
    /// Run a case
    Run {
        /// Case file (TOML)
        case: PathBuf,
        /// Cells per characteristic length, instead of the value in the file
        #[arg(long)]
        resolution: Option<usize>,
        /// Write a VTK image and a checkpoint into this directory
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Continue from a checkpoint
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Number of threads [default: as many cores as the grid can keep busy]
        #[arg(long, short)]
        threads: Option<NonZeroUsize>,
        /// Print the summary only
        #[arg(long, short)]
        quiet: bool,
    },
}

fn read(path: &Path, resolution: Option<usize>) -> Result<Case, Box<dyn Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let case = Case::from_toml(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(match resolution {
        Some(n) => case.with_resolution(n),
        None => case,
    })
}

/// A step on a small grid takes less time than waking another thread.
fn useful_threads(cells: usize) -> usize {
    const CELLS_PER_THREAD: usize = 32_768;
    let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    (cells / CELLS_PER_THREAD).clamp(1, cores)
}

fn summary(r: &Report) {
    let state = if r.converged { "converged" } else { "finished" };
    println!(
        "{state} after {} steps in {:.2} s",
        r.steps,
        r.elapsed.as_secs_f64()
    );
    println!("residual           {:.3e}", r.residual);
    println!("speed              {:.2} MLUPS", r.mlups);
    if let Some(e) = r.error {
        println!(
            "relative error     L1 {:.3e}  L2 {:.3e}  Linf {:.3e}  ({} samples)",
            e.l1, e.l2, e.linf, e.samples
        );
    }
    if let Some(f) = &r.force {
        println!("drag, lift         {:.4}  {:.5}", f.drag, f.lift);
        if let (Some(o), Some(drag)) = (&f.oscillation, f.max_drag) {
            println!(
                "oscillation        drag max {drag:.4}  lift {:.4} to {:.4}  Strouhal {:.4}  (observed since step {})",
                o.min, o.max, o.frequency, f.since
            );
        }
    }
    if let Some(x) = r.reattachment {
        println!("reattachment       {x:.3} step heights behind the step");
    }
    for f in &r.files {
        println!("wrote              {}", f.display());
    }
}

fn main_or_error() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Check { case, resolution } => {
            let case = read(&case, resolution)?;
            println!("{}: {}", case.name(), case.description());
            println!("{}", case.check()?);
        }
        Command::Run {
            case,
            resolution,
            output,
            resume,
            threads,
            quiet,
        } => {
            let case = read(&case, resolution)?;
            let check = case.check()?;
            if !quiet {
                println!("{}: {}", case.name(), case.description());
                println!("{check}\n");
            }
            let threads = threads.map_or_else(|| useful_threads(check.cells), NonZeroUsize::get);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            let options = Options {
                blocks: threads,
                output,
                resume,
            };
            let mut progress = |p: &Progress| {
                if !quiet {
                    println!(
                        "step {:>8} / {}   density {:.6}   max velocity {:.5}   residual {:.3e}",
                        p.step, p.steps, p.average_rho, p.max_u, p.residual
                    );
                    if let Some([drag, lift]) = p.force {
                        println!("{:>14}drag {drag:.5}   lift {lift:.5}", "");
                    }
                }
            };
            // inside the pool, so that a single thread needs no hand-over between threads
            let report = pool.install(|| case.run(&options, &mut progress))?;
            summary(&report);
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match main_or_error() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
