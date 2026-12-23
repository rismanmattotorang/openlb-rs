// SPDX-License-Identifier: GPL-3.0-or-later
//! `olb`: check and run cases from the command line.
#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use olb_agent::{Agent, Budget, Event, PlanError, Planner};
use olb_case::{Case, Options, Progress, Report};
use olb_comm::Communicator;
use olb_data::{Manifest, Recipe, Split};
use olb_ml::{FieldModel, Pod, Prediction, Tensors};
use olb_serve::{Client, Limits, Service, Studio, http};
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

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
        /// Start from the prediction of a model made with `olb train`
        #[arg(long, conflicts_with = "resume")]
        start: Option<PathBuf>,
        /// Number of threads [default: as many cores as the grid can keep busy]
        #[arg(long, short)]
        threads: Option<NonZeroUsize>,
        /// Print the summary only
        #[arg(long, short)]
        quiet: bool,
        /// Share the run between the processes that `mpirun` started; `--threads` then counts
        /// for each of them
        #[cfg(feature = "mpi")]
        #[arg(long)]
        mpi: bool,
    },
    /// Run a case for the uncertain inputs of its section [uncertainty] and show how much
    /// its results vary
    Uq {
        /// Case file (TOML) without geometry files
        case: PathBuf,
        /// Number of threads [default: as many cores as the grid can keep busy]
        #[arg(long, short)]
        threads: Option<NonZeroUsize>,
    },
    /// Fit a Herschel-Bulkley fluid to a rheometer curve and print it for a case file
    Fit {
        /// Text file with a shear rate in 1/s and a stress in Pa per line
        curve: PathBuf,
    },
    /// Run the simulations of a recipe and keep their flows for training
    Dataset {
        /// Recipe (TOML), or the directory of a data set with --verify or --reproduce
        recipe: PathBuf,
        /// New directory for the data set
        #[arg(long, short, required_unless_present_any = ["verify", "reproduce"])]
        output: Option<PathBuf>,
        /// Compare the files of a data set with their checksums
        #[arg(long)]
        verify: bool,
        /// Run a sample of a data set again and compare all bits
        #[arg(long, value_name = "SAMPLE", conflicts_with = "verify")]
        reproduce: Option<usize>,
    },
    /// Learn a flow model from a data set and test it on the samples that were set apart
    Train {
        /// Directory of the data set
        data: PathBuf,
        /// File for the model (safetensors)
        #[arg(long, short)]
        output: PathBuf,
        /// Share of the variance that the model may lose
        #[arg(long, default_value_t = 1e-8)]
        lost: f64,
    },
    /// Give a task to a language model on this machine, for example Smiley Core
    Ask {
        /// The task in words
        task: String,
        /// Port of the server of the language model
        #[arg(long, default_value_t = olb_agent::SMILEY_PORT)]
        model_port: u16,
        /// Name of the model [default: that of the server]
        #[arg(long)]
        model: Option<String>,
        /// Use the control server on this port instead of starting one
        #[arg(long)]
        port: Option<u16>,
        /// Cell updates that the model may spend
        #[arg(long, default_value_t = 1e11)]
        budget: f64,
        /// Runs that the model may start
        #[arg(long, default_value_t = 10)]
        runs: usize,
        #[command(flatten)]
        service: ServiceOptions,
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

/// Let an agent work with a control server, by default one of its own.
fn with_agent<T>(
    port: Option<u16>,
    budget: Budget,
    o: &ServiceOptions,
    work: impl FnOnce(&mut Agent<std::fs::File>) -> T,
) -> Result<T, Box<dyn Error>> {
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
        "olb: control server on port {port}, log in {}",
        path.display()
    );
    let mut agent = Agent::new(Client::new(port), budget, log);
    let result = work(&mut agent);
    // the runs of a server of its own end with the session; they can be continued later
    if let Some(service) = own {
        service.finish();
    }
    Ok(result)
}

fn ask(planner: &Planner, agent: &mut Agent<std::fs::File>, task: &str) -> Result<(), PlanError> {
    let answer = planner.work(agent, task, &mut |e| match e {
        Event::Call { tool, .. } => eprintln!("  {tool}"),
        Event::Refused(why) => eprintln!("  refused: {}", why.lines().next().unwrap_or_default()),
    })?;
    println!("{answer}");
    Ok(())
}

fn dataset(
    source: &Path,
    output: Option<&Path>,
    reproduce: Option<usize>,
) -> Result<(), Box<dyn Error>> {
    if let Some(k) = reproduce {
        let scratch = std::env::temp_dir().join(format!("olb-reproduce-{}", std::process::id()));
        let result = Manifest::open(source)?.reproduce(k, &scratch);
        let _ = std::fs::remove_dir_all(&scratch);
        result?;
        println!("sample {k}: the same bits");
        return Ok(());
    }
    let Some(output) = output else {
        Manifest::open(source)?.verify(source)?;
        println!("all files are unchanged");
        return Ok(());
    };
    let plan = Recipe::from_file(source)?;
    let n = plan.samples.len();
    let set = plan.generate(output, &mut |k, s| {
        let state = if s.converged { "converged" } else { "finished" };
        println!("sample {} of {n}: {state} after {} steps", k + 1, s.steps);
    })?;
    println!("{}: {n} samples in {}", set.recipe.name, output.display());
    Ok(())
}

fn train(data: &Path, output: &Path, lost: f64) -> Result<(), Box<dyn Error>> {
    let set = Manifest::open(data)?;
    set.verify(data)?;
    let mut model = Pod::train(&set, data, lost)?;
    model.to_tensors().save(output)?;
    println!("{} shapes, written to {}", model.shapes(), output.display());
    for (k, sample) in set.samples.iter().enumerate() {
        if sample.split != Split::Test {
            continue;
        }
        let text = set.case_text(k)?;
        let guess = model.predict_case(&text)?;
        // the solver judges, not the file of the data set
        let v = olb_ml::verify(&Case::from_toml(&text)?, &guess, Options::default())?;
        println!(
            "sample {k}: velocity off by {:.2} %, {} instead of {} steps{}{}",
            100.0 * v.error,
            v.report.steps,
            sample.steps,
            if v.report.converged {
                ""
            } else {
                " (not steady at the end: the error says little)"
            },
            outside(&guess)
        );
    }
    Ok(())
}

fn outside(p: &Prediction) -> String {
    if p.outside.is_empty() {
        return String::new();
    }
    format!(" (outside the training: {})", p.outside.join(", "))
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
    if let Some(p) = &r.particles {
        println!(
            "particles          {} started, {} on walls, {} still moving, left through the openings: {:?}",
            p.count, p.deposited, p.moving, p.escaped
        );
    }
    if let Some([mean, top]) = r.wall_shear {
        println!("wall shear stress  mean {mean:.4} Pa, largest {top:.4} Pa");
    }
    if let Some(f) = &r.fluids {
        println!(
            "second fluid       {:.4} % of the fluid cells, {:.4} % at the start",
            100.0 * f.share,
            100.0 * f.share_at_start
        );
    }
    for (k, b) in r.bodies.iter().enumerate() {
        println!(
            "body {k:<13} at {:?} m, velocity {:?} m/s, spin {:?} rad/s, force {:?}, torque {:?}",
            b.position, b.velocity, b.spin, b.force, b.torque
        );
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
        Command::Uq { case, threads } => uq(&case, threads)?,
        Command::Fit { curve } => fit(&curve)?,
        Command::Dataset {
            recipe,
            output,
            verify: _,
            reproduce,
        } => dataset(&recipe, output.as_deref(), reproduce)?,
        Command::Train { data, output, lost } => train(&data, &output, lost)?,
        Command::Ask {
            task,
            model_port,
            model,
            port,
            budget,
            runs,
            service,
        } => {
            let planner = Planner {
                model,
                ..Planner::new(model_port)
            };
            let budget = Budget {
                cell_updates: budget,
                runs,
            };
            with_agent(port, budget, &service, |a| ask(&planner, a, &task))??;
        }
        Command::Run {
            case,
            resolution,
            output,
            resume,
            start,
            threads,
            quiet,
            #[cfg(feature = "mpi")]
            mpi,
        } => {
            #[cfg(feature = "mpi")]
            let world = match mpi {
                true => Some(olb_comm::World::start().ok_or("MPI did not start")?),
                false => None,
            };
            #[cfg(feature = "mpi")]
            let processes = world.as_ref().map(|(_, comm)| *comm);
            #[cfg(not(feature = "mpi"))]
            let processes: Option<olb_comm::Solo> = None;
            let (rank, share) = processes.map_or((0, 1), |c| (c.rank(), c.size()));
            let work = || -> Result<(), Box<dyn Error>> {
                let quiet = quiet || rank > 0;
                let guess = match &start {
                    Some(model) => {
                        // a model knows one grid, so the resolution is part of the comparison
                        if resolution.is_some() {
                            return Err("--start needs the resolution of the training".into());
                        }
                        let text = std::fs::read_to_string(&case)?;
                        let mut model = Pod::from_tensors(&Tensors::load(model)?)?;
                        Some(model.predict_case(&text)?)
                    }
                    None => None,
                };
                let case = read(&case, resolution)?;
                let check = case.check()?;
                // before the run and not after it: hours may lie between
                if let Some(dir) = &output {
                    std::fs::create_dir_all(dir)?;
                }
                if !quiet {
                    println!("{}: {}", case.name(), case.description());
                    println!("{check}\n");
                }
                let threads =
                    threads.map_or_else(|| useful_threads(check.cells / share), NonZeroUsize::get);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()?;
                let options = Options {
                    blocks: threads,
                    processes: processes.map_or(Options::default().processes, |c| Arc::new(c)),
                    output,
                    resume,
                    start: guess.as_ref().map(|g| Arc::new(g.flow.clone())),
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
                if rank > 0 {
                    return Ok(());
                }
                summary(&report);
                if let (Some(s), Some(g)) = (&report.start, &guess) {
                    let what = if s.admitted {
                        "used"
                    } else {
                        "refused by the trial, started from rest"
                    };
                    println!("prediction         {what}{}", outside(g));
                }
                Ok(())
            };
            let result = work();
            // whatever stops one process has to stop those that wait for its messages
            #[cfg(feature = "mpi")]
            if let (Err(e), Some(comm)) = (&result, processes) {
                eprintln!("error in process {rank}: {e}");
                comm.abort(1);
            }
            result?;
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
        } => with_agent(
            port,
            Budget {
                cell_updates: budget,
                runs,
            },
            &service,
            |a| a.serve(std::io::stdin().lock(), std::io::stdout().lock()),
        )??,
    }
    Ok(())
}

/// A study of uncertain inputs.
fn uq(case: &std::path::Path, threads: Option<NonZeroUsize>) -> Result<(), Box<dyn Error>> {
    let text = std::fs::read_to_string(case)?;
    let cells = Case::from_toml(&text)?.check()?.cells;
    let threads = threads.map_or_else(|| useful_threads(cells), NonZeroUsize::get);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let options = Options {
        blocks: threads,
        ..Options::default()
    };
    let mut heard = |k: usize, n: usize| eprintln!("run {k} of {n}");
    let study = pool.install(|| olb_uq::study(&text, &options, &mut heard))?;
    println!("inputs             {}", study.inputs.join(", "));
    println!(
        "{:<18} {:>14} {:>14}  share of the variance per input",
        "result", "mean", "deviation"
    );
    for o in &study.outputs {
        let shares: Vec<String> = o.sensitivity.iter().map(|s| format!("{s:.3}")).collect();
        println!(
            "{:<18} {:>14.6e} {:>14.6e}  {}",
            o.name,
            o.mean,
            o.deviation,
            shares.join(" ")
        );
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
