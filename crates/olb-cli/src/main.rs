// SPDX-License-Identifier: GPL-3.0-or-later
//! `olb`: check and run cases from the command line.
#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use olb_agent::{Agent, Budget};
use olb_case::{Case, Options, Progress, Report};
use olb_serve::{Client, Limits, Service, Studio, http};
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
    /// Fit a Herschel-Bulkley fluid to a rheometer curve and print it for a case file
    Fit {
        /// Text file with a shear rate in 1/s and a stress in Pa per line
        curve: PathBuf,
    },
    /// Run cases for Studio, the terminal frontend and agents; reachable from this machine only
    Serve {
        /// Port
        #[arg(long, default_value_t = 8800)]
        port: u16,
        /// Built web frontend (apps/studio/dist)
        #[arg(long)]
        studio: Option<PathBuf>,
        #[command(flatten)]
        service: ServiceOptions,
    },
    /// Offer the control server to a language-model agent (MCP over standard input and output)
    Mcp {
        /// Use the server on this port instead of starting one
        #[arg(long)]
        port: Option<u16>,
        /// Cell updates that the agent may spend in this session
        #[arg(long, default_value_t = Budget::default().cell_updates)]
        budget: f64,
        /// Runs that the agent may start in this session
        #[arg(long, default_value_t = Budget::default().runs)]
        runs: usize,
        #[command(flatten)]
        service: ServiceOptions,
    },
}

#[derive(clap::Args)]
struct ServiceOptions {
    /// Directory for the runs
    #[arg(long, default_value = "runs")]
    data: PathBuf,
    /// Directory with ready-made cases
    #[arg(long, default_value = "cases")]
    cases: PathBuf,
    /// Memory limit of one run, GiB
    #[arg(long, default_value_t = Limits::default().memory_gib)]
    max_memory: f64,
    /// Time limit of one run, hours
    #[arg(long, default_value_t = 24.0)]
    max_hours: f64,
    /// Threads of a run [default: all cores]
    #[arg(long)]
    threads: Option<NonZeroUsize>,
}

impl ServiceOptions {
    fn start(&self) -> Result<Service, Box<dyn Error>> {
        let mut limits = Limits {
            memory_gib: self.max_memory,
            wall_time: std::time::Duration::try_from_secs_f64(self.max_hours * 3600.0)?,
            ..Limits::default()
        };
        if let Some(n) = self.threads {
            limits.threads = n.get();
        }
        let cases = self.cases.is_dir().then_some(self.cases.as_path());
        Ok(Service::new(&self.data, cases, limits)?)
    }
}

/// Answer an agent on standard input and output until it leaves.
fn mcp(port: Option<u16>, budget: Budget, o: &ServiceOptions) -> Result<(), Box<dyn Error>> {
    // the runtime must outlive the session
    let runtime = tokio::runtime::Runtime::new()?;
    let mut own = None;
    let port = match port {
        Some(port) => port,
        None => {
            let service = o.start()?;
            own = Some(service.clone());
            let (send, receive) = std::sync::mpsc::channel();
            let ready = move |a: std::net::SocketAddr| {
                let _ = send.send(a.port());
            };
            runtime.spawn(async move {
                let end = interrupted();
                let result = http::serve(service, Studio::default(), 0, ready, end).await;
                // the main thread waits for input that may never come
                std::process::exit(i32::from(result.is_err()))
            });
            receive
                .recv()
                .map_err(|_| "the control server did not start")?
        }
    };
    std::fs::create_dir_all(&o.data)?;
    let path = o.data.join("agent.jsonl");
    let log = std::fs::File::options()
        .create(true)
        .append(true)
        .open(&path)?;
    // standard output belongs to the protocol
    eprintln!(
        "olb mcp: control server on port {port}, log in {}",
        path.display()
    );
    let mut agent = Agent::new(Client::new(port), budget, log);
    let result = agent.serve(std::io::stdin().lock(), std::io::stdout().lock());
    // the runs of a server of its own end with the session; they can be continued later
    if let Some(service) = own {
        service.finish();
    }
    Ok(result?)
}

/// Ctrl+C, or the polite signal of a process manager.
async fn interrupted() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = terminate.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn read(path: &Path, resolution: Option<usize>) -> Result<Case, Box<dyn Error>> {
    let case = Case::from_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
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
    if let Some(share) = r.viscosity_at_bound {
        println!(
            "viscosity          at a bound in {:.1} % of the fluid",
            100.0 * share
        );
    }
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

fn fit(path: &Path) -> Result<(), Box<dyn Error>> {
    let named = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| named(&e))?;
    let samples = olb_cosmo::parse_curve(&text).map_err(|e| named(&e))?;
    let fit = olb_cosmo::fit_herschel_bulkley(&samples).map_err(|e| named(&e))?;
    let [low, high] = fit.range;
    println!(
        "# {} samples from {low} to {high} 1/s, relative error {:.2} %",
        samples.len(),
        100.0 * fit.error
    );
    if fit.error > 0.1 {
        println!("# warning: a Herschel-Bulkley fluid does not describe these samples well");
    }
    print!("{}", fit.rheology.to_toml());
    Ok(())
}

fn main_or_error() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Check { case, resolution } => {
            let case = read(&case, resolution)?;
            println!("{}: {}", case.name(), case.description());
            println!("{}", case.check()?);
        }
        Command::Fit { curve } => fit(&curve)?,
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
        Command::Serve {
            port,
            studio,
            service,
        } => {
            let studio = studio.map_or(Ok(Studio::default()), |dir| Studio::from_dir(&dir))?;
            let ready = |a| {
                println!(
                    "control server on http://{a} (Ctrl+C ends it and stops its runs with a checkpoint)"
                )
            };
            tokio::runtime::Runtime::new()?.block_on(http::serve(
                service.start()?,
                studio,
                port,
                ready,
                interrupted(),
            ))?;
        }
        Command::Mcp {
            port,
            budget,
            runs,
            service,
        } => mcp(
            port,
            Budget {
                cell_updates: budget,
                runs,
            },
            &service,
        )?,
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
