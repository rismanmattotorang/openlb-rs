// SPDX-License-Identifier: GPL-3.0-or-later
//! Runs, their queue and their limits.

use crate::json;
use olb_case::{Case, CaseError, Frame, Observer, Options, Preflight, Progress};
use olb_core::units::Length;
use olb_geometry::Mesh;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

/// Number of a run in its data directory.
pub type RunId = u64;

/// What a client may ask for. Requests beyond a limit are refused before they cost anything.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Memory of one run, GiB.
    pub memory_gib: f64,
    /// Cell updates of one run: cells times steps.
    pub cell_updates: f64,
    /// Files of one run, GiB.
    pub output_gib: f64,
    /// Wall-clock time of one run; then it stops with a checkpoint.
    pub wall_time: Duration,
    /// Runs that wait or compute.
    pub queue: usize,
    /// Threads of a run.
    pub threads: usize,
    /// Points of the picture that clients can look at.
    pub frame_cells: usize,
    /// All uploaded surfaces together, GiB.
    pub surfaces_gib: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            memory_gib: 4.0,
            cell_updates: 1e13,
            output_gib: 20.0,
            wall_time: Duration::from_secs(24 * 3600),
            queue: 32,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            frame_cells: 1 << 24,
            surfaces_gib: 4.0,
        }
    }
}

/// Why a request was refused.
#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    /// The case is wrong.
    #[error(transparent)]
    Case(#[from] CaseError),
    /// The case is right, but costs more than allowed.
    #[error("{0}")]
    Limit(String),
    /// There is no such run, case or file.
    #[error("{0} does not exist")]
    Missing(String),
    /// The request does not fit the state of the run.
    #[error("{0}")]
    Conflict(String),
    /// The data directory cannot be used.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Where a run is in its life.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Waits for the runs before it.
    Queued,
    /// Computes.
    Running,
    /// Reached its end time or its residual.
    Finished,
    /// Ended early, on request or by the time limit.
    Stopped,
    /// Ended with an error.
    Failed(String),
}

impl Status {
    /// Will the run change no more?
    pub fn is_final(&self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
    fn name(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Finished => "finished",
            Self::Stopped => "stopped",
            Self::Failed(_) => "failed",
        }
    }
}

struct State {
    status: Status,
    history: Vec<Progress>,
    /// Every how many intervals a sample enters the history.
    thinning: usize,
    intervals: usize,
    report: Value,
    /// Version of the program and checksums of the files.
    provenance: Value,
    frame: Option<Arc<Frame>>,
}

/// One simulation.
pub struct Run {
    /// Its number.
    pub id: RunId,
    /// Name of the case.
    pub name: String,
    dir: PathBuf,
    parent: Option<RunId>,
    /// The run that this one repeats.
    repeats: Option<RunId>,
    /// Cells per characteristic length, if it differs from the case file.
    resolution: Option<u64>,
    check: Value,
    /// Absent for runs of an earlier process.
    /// Until the run starts; surfaces can be large.
    case: Mutex<Option<Case>>,
    stop: AtomicBool,
    watched: AtomicBool,
    state: Mutex<State>,
}

/// Longer histories are thinned out by half.
const HISTORY: usize = 2000;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // a panic of another thread leaves plain data behind, never a half-made one
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Run {
    /// Where the run is in its life.
    pub fn status(&self) -> Status {
        lock(&self.state).status.clone()
    }
    /// Go from one state to the next, unless the run is in another state by now.
    fn advance(&self, from: Status, to: Status) -> bool {
        let mut s = lock(&self.state);
        let fits = s.status == from;
        if fits {
            s.status = to;
        }
        fits
    }
    /// Everything about the run except its history.
    pub fn summary(&self) -> Value {
        let s = lock(&self.state);
        json!({
            "id": self.id,
            "name": self.name,
            "parent": self.parent,
            "resolution": self.resolution,
            "status": s.status.name(),
            "error": match &s.status { Status::Failed(e) => Some(e), _ => None },
            "check": self.check,
            "progress": s.history.last().map(json::progress),
            "report": s.report,
            "repeats": self.repeats,
            "provenance": s.provenance,
        })
    }
    /// Samples of the progress over the whole run.
    pub fn history(&self) -> Value {
        lock(&self.state)
            .history
            .iter()
            .map(json::progress)
            .collect()
    }
    /// The latest picture of the flow. Asking for it makes the run take a new one.
    pub fn frame(&self) -> Option<Arc<Frame>> {
        self.watched.store(true, Ordering::Relaxed);
        lock(&self.state).frame.clone()
    }
    /// A file that the run wrote.
    pub fn file(&self, name: &str) -> Result<PathBuf, ServiceError> {
        let known = [
            "case.toml".to_string(),
            format!("{}.vti", self.name),
            format!("{}.ckpt", self.name),
        ];
        let path = self.dir.join(name);
        if known.iter().any(|k| k == name) && path.is_file() {
            Ok(path)
        } else {
            Err(ServiceError::Missing(format!("file {name:?}")))
        }
    }
}

/// Connects a run with the solver.
struct Watcher<'a> {
    run: &'a Run,
    events: &'a broadcast::Sender<String>,
    deadline: Instant,
    frame_cells: usize,
}

impl Observer for Watcher<'_> {
    fn progress(&mut self, p: &Progress) {
        let mut s = lock(&self.run.state);
        // the latest sample is always there; older ones stay in regular distances
        if !(s.intervals.saturating_sub(1)).is_multiple_of(s.thinning) {
            s.history.pop();
        }
        s.history.push(*p);
        s.intervals += 1;
        if s.history.len() > HISTORY {
            let mut keep = false;
            s.history.retain(|_| {
                keep = !keep;
                keep
            });
            s.thinning *= 2;
        }
        drop(s);
        let event = json!({ "run": self.run.id, "progress": json::progress(p) });
        // no listener is no problem
        let _ = self.events.send(event.to_string());
    }
    fn stop(&mut self) -> bool {
        self.run.stop.load(Ordering::Relaxed) || Instant::now() > self.deadline
    }
    fn wants_frame(&mut self) -> bool {
        self.run.watched.swap(false, Ordering::Relaxed)
    }
    fn frame_cells(&self) -> usize {
        self.frame_cells
    }
    fn frame(&mut self, frame: Frame) {
        lock(&self.run.state).frame = Some(Arc::new(frame));
    }
}

/// The control plane. Clones share the same runs.
#[derive(Clone)]
pub struct Service {
    data: PathBuf,
    /// Surfaces that a case holds in memory; also the lock for new ones.
    surfaces: Arc<Mutex<BTreeMap<String, Weak<Vec<u8>>>>>,
    cases: Option<PathBuf>,
    limits: Limits,
    runs: Arc<Runs>,
    queue: Sender<Arc<Run>>,
    events: broadcast::Sender<String>,
}

impl Service {
    /// Keep runs in `data` and offer the case files in `cases`. Runs that an earlier process
    /// left in `data` are listed again.
    pub fn new(data: &Path, cases: Option<&Path>, limits: Limits) -> Result<Self, ServiceError> {
        fs::create_dir_all(data)?;
        // what a crash left behind would count against the limit
        for entry in fs::read_dir(data.join(SURFACES)).into_iter().flatten() {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "part") {
                fs::remove_file(path)?;
            }
        }
        let runs = Arc::new(Mutex::new(earlier_runs(data)?));
        let (queue, jobs) = channel();
        let events = broadcast::channel(1024).0;
        let service = Self {
            data: data.to_path_buf(),
            surfaces: Arc::default(),
            cases: cases.map(Path::to_path_buf),
            limits,
            runs,
            queue,
            events,
        };
        let all = service.runs.clone();
        let (limits, events) = (service.limits.clone(), service.events.clone());
        std::thread::Builder::new()
            .name("olb-runs".into())
            .spawn(move || work(&jobs, &all, &limits, &events))?;
        Ok(service)
    }

    /// The limits of this service.
    pub fn limits(&self) -> &Limits {
        &self.limits
    }
    /// Progress of all runs, one JSON object per message.
    pub fn events(&self) -> broadcast::Receiver<String> {
        self.events.subscribe()
    }

    /// Names of the offered case files.
    pub fn cases(&self) -> Result<Vec<String>, ServiceError> {
        let Some(dir) = &self.cases else {
            return Ok(Vec::new());
        };
        let mut names = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "toml") {
                names.extend(path.file_stem().and_then(|s| s.to_str()).map(String::from));
            }
        }
        names.sort();
        Ok(names)
    }
    /// Text of an offered case file.
    pub fn case(&self, name: &str) -> Result<String, ServiceError> {
        // only names from the listing, so no request can leave the directory
        match &self.cases {
            Some(dir) if self.cases()?.iter().any(|n| n == name) => {
                Ok(fs::read_to_string(dir.join(format!("{name}.toml")))?)
            }
            _ => Err(ServiceError::Missing(format!("case {name:?}"))),
        }
    }

    fn prepare(&self, text: &str, resolution: Option<usize>) -> Result<Checked, ServiceError> {
        // a case names surfaces only by their contents, so its text cannot reach other files
        let find = |name: &str| {
            let known = is_surface(name).then(|| self.data.join(SURFACES).join(name));
            let known = known?;
            // runs with the same surface share its bytes
            let mut open = lock(&self.surfaces);
            open.retain(|_, bytes| bytes.strong_count() > 0);
            if let Some(bytes) = open.get(name).and_then(Weak::upgrade) {
                return Some(bytes);
            }
            let bytes = Arc::new(fs::read(known).ok()?);
            open.insert(name.to_string(), Arc::downgrade(&bytes));
            Some(bytes)
        };
        let mut case = Case::from_toml_with(text, find)?.with_memory_limit(self.limits.memory_gib);
        if let Some(n) = resolution {
            case = case.with_resolution(n);
        }
        let check = case.check()?;
        Ok((case, check))
    }

    /// Keep a surface in STL format. The name it gets for cases is made of its contents, so
    /// a run can be repeated as long as the directory exists.
    pub fn keep_surface(&self, bytes: &[u8]) -> Result<Value, ServiceError> {
        let mesh = Mesh::from_stl(bytes, Length::new(1.0))
            .map_err(|e| CaseError::Invalid(format!("the surface: {e}")))?;
        let name: String = (Sha256::digest(bytes).iter())
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            + ".stl";
        let dir = self.data.join(SURFACES);
        fs::create_dir_all(&dir)?;
        let path = dir.join(&name);
        // one after the other, so that together they keep the limit
        let _alone = lock(&self.surfaces);
        if !path.exists() {
            let mut all = bytes.len() as u64;
            for entry in fs::read_dir(&dir)? {
                all += entry?.metadata()?.len();
            }
            if all as f64 > self.limits.surfaces_gib * f64::from(1 << 30) {
                return Err(ServiceError::Limit(format!(
                    "the surfaces would need more than the limit of {} GiB",
                    self.limits.surfaces_gib
                )));
            }
            // under its name only when it is complete
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let k = NEXT.fetch_add(1, Ordering::Relaxed);
            let part = dir.join(format!("{}-{k}.part", std::process::id()));
            let kept = fs::write(&part, bytes).and_then(|()| fs::rename(&part, &path));
            if let Err(e) = kept {
                let _ = fs::remove_file(&part);
                return Err(e.into());
            }
        }
        let [low, high] = mesh.bounds().map(|p| p.si());
        Ok(json!({ "name": name, "triangles": mesh.len(), "low": low, "high": high }))
    }

    /// The geometry of a case as bytes, see [`olb_case::Preview::to_bytes`].
    pub fn preview(&self, text: &str, resolution: Option<usize>) -> Result<Vec<u8>, ServiceError> {
        let (case, _) = self.prepare(text, resolution)?;
        Ok(case.preview(self.limits.frame_cells)?.to_bytes())
    }

    /// Check a case and return its cost.
    pub fn check(&self, text: &str, resolution: Option<usize>) -> Result<Value, ServiceError> {
        Ok(json::check(&self.prepare(text, resolution)?.1))
    }

    /// Check a case and put it into the queue. With `parent` it continues from the checkpoint
    /// of that run.
    pub fn submit(
        &self,
        text: &str,
        resolution: Option<usize>,
        parent: Option<RunId>,
    ) -> Result<Arc<Run>, ServiceError> {
        let start = match parent {
            Some(id) => {
                let parent = self.run(id)?;
                if !parent.status().is_final() {
                    return Err(ServiceError::Conflict(format!("run {id} is not over yet")));
                }
                Some(parent.file(&format!("{}.ckpt", parent.name))?)
            }
            None => None,
        };
        self.enqueue(text, resolution, parent, None, start)
    }

    /// Run a finished run again from what its directory holds, and compare all files bit by
    /// bit. The result is in `provenance.identical` and `provenance.different`.
    pub fn repeat(&self, id: RunId) -> Result<Arc<Run>, ServiceError> {
        let old = self.run(id)?;
        let known = lock(&old.state).provenance["files"].is_object();
        if old.status() != Status::Finished || !known {
            return Err(ServiceError::Conflict(format!(
                "run {id} has not finished or has no checksums"
            )));
        }
        let text = fs::read_to_string(old.dir.join("case.toml"))?;
        let start = Some(old.dir.join(START)).filter(|s| s.exists());
        let resolution = old.resolution.map(|n| n as usize);
        self.enqueue(&text, resolution, old.parent, Some(id), start)
    }

    fn enqueue(
        &self,
        text: &str,
        resolution: Option<usize>,
        parent: Option<RunId>,
        repeats: Option<RunId>,
        start: Option<PathBuf>,
    ) -> Result<Arc<Run>, ServiceError> {
        let (case, check) = self.prepare(text, resolution)?;
        let updates = check.stored_cells as f64 * check.steps as f64;
        if updates > self.limits.cell_updates {
            return Err(ServiceError::Limit(format!(
                "the case needs {updates:.2e} cell updates, more than the limit of {:.2e}",
                self.limits.cell_updates
            )));
        }
        let output = check.output_bytes / f64::from(1 << 30);
        if output > self.limits.output_gib {
            return Err(ServiceError::Limit(format!(
                "the run writes up to {output:.1} GiB, more than the limit of {} GiB; use a longer interval or no series",
                self.limits.output_gib
            )));
        }
        let mut runs = lock(&self.runs);
        let open = runs.values().filter(|r| !r.status().is_final()).count();
        if open >= self.limits.queue {
            return Err(ServiceError::Limit(format!(
                "{open} runs are waiting already"
            )));
        }
        let (id, dir) = self.new_dir(runs.keys().next_back().map_or(1, |k| k + 1))?;
        let run = Arc::new(Run {
            id,
            name: case.name().to_string(),
            dir: dir.clone(),
            parent,
            repeats,
            resolution: resolution.map(|n| n as u64),
            check: json::check(&check),
            case: Mutex::new(Some(case)),
            stop: AtomicBool::new(false),
            watched: AtomicBool::new(false),
            state: Mutex::new(State {
                status: Status::Queued,
                history: Vec::new(),
                thinning: 1,
                intervals: 0,
                report: Value::Null,
                provenance: Value::Null,
                frame: None,
            }),
        });
        let write = || {
            fs::write(dir.join("case.toml"), text)?;
            if let Some(checkpoint) = start {
                fs::copy(checkpoint, dir.join(START))?;
            }
            save(&run)
        };
        if let Err(e) = write() {
            // a run that never existed leaves nothing behind
            let _ = fs::remove_dir_all(&dir);
            return Err(e.into());
        }
        runs.insert(id, run.clone());
        let sent = self.queue.send(run.clone());
        sent.map_err(|_| ServiceError::Conflict("the service is shutting down".into()))?;
        Ok(run)
    }

    /// The first free number from `id` on. Another process may use the same directory, and
    /// creating a directory is atomic.
    fn new_dir(&self, mut id: RunId) -> io::Result<(RunId, PathBuf)> {
        loop {
            let dir = self.data.join(id.to_string());
            match fs::create_dir(&dir) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => id += 1,
                result => return result.map(|()| (id, dir)),
            }
        }
    }

    /// All runs, oldest first.
    pub fn runs(&self) -> Vec<Arc<Run>> {
        lock(&self.runs).values().cloned().collect()
    }
    /// One run.
    pub fn run(&self, id: RunId) -> Result<Arc<Run>, ServiceError> {
        let run = lock(&self.runs).get(&id).cloned();
        run.ok_or_else(|| ServiceError::Missing(format!("run {id}")))
    }
    /// End a run early. A computing run writes a checkpoint first; a waiting one is over at
    /// once.
    pub fn stop(&self, id: RunId) -> Result<Arc<Run>, ServiceError> {
        let run = self.run(id)?;
        if run.status().is_final() {
            return Err(ServiceError::Conflict(format!("run {id} is over already")));
        }
        run.stop.store(true, Ordering::Relaxed);
        if run.advance(Status::Queued, Status::Stopped) {
            announce(&run, &self.events);
        }
        Ok(run)
    }
    /// Stop all runs and wait until their checkpoints are written.
    pub fn finish(&self) {
        loop {
            let mut open = self.runs();
            open.retain(|r| !r.status().is_final());
            if open.is_empty() {
                return;
            }
            for run in open {
                // an error means that the run ended by itself in the meantime
                let _ = self.stop(run.id);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

type Checked = (Case, Preflight);
type Runs = Mutex<BTreeMap<RunId, Arc<Run>>>;

/// Checkpoint from which a run starts.
const START: &str = "start.ckpt";
/// Summary of a run, for the next process.
const SUMMARY: &str = "run.json";

fn save(run: &Run) -> io::Result<()> {
    let text = json!({ "summary": run.summary(), "history": run.history() }).to_string();
    // a crash must not leave half a file
    let new = run.dir.join("run.json.new");
    fs::write(&new, text)?;
    fs::rename(new, run.dir.join(SUMMARY))
}

/// Directory of the uploaded surfaces.
const SURFACES: &str = "surfaces";

/// Is this a name that [`Service::keep_surface`] gives?
fn is_surface(name: &str) -> bool {
    let digit = |b: u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    (name.strip_suffix(".stl")).is_some_and(|n| n.len() == 64 && n.bytes().all(digit))
}

fn earlier_runs(data: &Path) -> io::Result<BTreeMap<RunId, Arc<Run>>> {
    let mut runs = BTreeMap::new();
    for entry in fs::read_dir(data)? {
        let dir = entry?.path();
        let id = dir.file_name().and_then(|n| n.to_str()?.parse().ok());
        let (Some(id), true) = (id, dir.is_dir()) else {
            continue;
        };
        let text = fs::read_to_string(dir.join(SUMMARY)).unwrap_or_default();
        let v: Value = serde_json::from_str(&text).unwrap_or_default();
        let s = &v["summary"];
        if !(s["name"].is_string() && s["check"].is_object()) {
            // not a run, or one whose first file was never written
            continue;
        }
        let status = match s["status"].as_str() {
            Some("finished") => Status::Finished,
            Some("stopped") => Status::Stopped,
            Some("failed") => Status::Failed(s["error"].as_str().unwrap_or_default().into()),
            _ => Status::Failed("interrupted: the service ended during the run".into()),
        };
        let run = Run {
            id,
            name: s["name"].as_str().unwrap_or_default().into(),
            dir,
            parent: s["parent"].as_u64(),
            repeats: s["repeats"].as_u64(),
            resolution: s["resolution"].as_u64(),
            check: s["check"].clone(),
            case: Mutex::new(None),
            stop: AtomicBool::new(false),
            watched: AtomicBool::new(false),
            state: Mutex::new(State {
                status,
                history: json::history(&v["history"]),
                thinning: 1,
                intervals: 0,
                report: s["report"].clone(),
                provenance: s["provenance"].clone(),
                frame: None,
            }),
        };
        runs.insert(id, Arc::new(run));
    }
    Ok(runs)
}

/// What made the files of a run, and their checksums. A repeated run is compared with its
/// original.
fn provenance(run: &Run, r: &olb_case::Report, runs: &Runs) -> io::Result<Value> {
    let files = olb_data::checksums(&run.dir, &r.files)?;
    let mut p = json!({ "version": env!("CARGO_PKG_VERSION"), "files": files });
    let old = run.repeats.and_then(|id| lock(runs).get(&id).cloned());
    if let Some(old) = old {
        let old = lock(&old.state).provenance["files"].clone();
        let old = old.as_object().cloned().unwrap_or_default();
        let new = p["files"].as_object().cloned().unwrap_or_default();
        let names = old.keys().chain(new.keys());
        let different: std::collections::BTreeSet<_> =
            names.filter(|n| old.get(*n) != new.get(*n)).collect();
        p["identical"] = json!(different.is_empty() && !r.stopped);
        p["different"] = json!(different);
    }
    Ok(p)
}

fn work(
    jobs: &Receiver<Arc<Run>>,
    runs: &Runs,
    limits: &Limits,
    events: &broadcast::Sender<String>,
) {
    let mut pictures = VecDeque::new();
    // ends when the last `Service` is dropped
    while let Ok(run) = jobs.recv() {
        if !run.advance(Status::Queued, Status::Running) {
            // stopped while it was waiting
            continue;
        }
        announce(&run, events);
        // a defect in one case must not take the service down
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let report = compute(&run, limits, events)?;
            let provenance = provenance(&run, &report, runs).map_err(|e| e.to_string())?;
            Ok::<_, String>((report, provenance))
        }));
        let (status, report, provenance) = match result {
            Ok(Ok((r, p))) if r.stopped => (Status::Stopped, json::report(&r), p),
            Ok(Ok((r, p))) => (Status::Finished, json::report(&r), p),
            Ok(Err(e)) => (Status::Failed(e), Value::Null, Value::Null),
            Err(_) => (
                Status::Failed("internal error".into()),
                Value::Null,
                Value::Null,
            ),
        };
        {
            let mut s = lock(&run.state);
            s.status = status;
            s.report = report;
            s.provenance = provenance;
        }
        announce(&run, events);
        pictures.push_back(run);
        if pictures.len() > PICTURES
            && let Some(old) = pictures.pop_front()
        {
            lock(&old.state).frame = None;
        }
    }
}

/// Finished runs whose picture stays in memory. The full fields are in their files.
const PICTURES: usize = 4;

/// Save the new state of a run and tell the clients.
fn announce(run: &Run, events: &broadcast::Sender<String>) {
    if let Err(e) = save(run) {
        eprintln!("run {}: cannot save the summary: {e}", run.id);
    }
    let event = json!({ "run": run.id, "status": run.status().name() });
    let _ = events.send(event.to_string());
}

fn compute(
    run: &Run,
    limits: &Limits,
    events: &broadcast::Sender<String>,
) -> Result<olb_case::Report, String> {
    let case = lock(&run.case).take();
    let case = case.ok_or("the case is not available")?;
    // a step on a small grid takes less time than waking another thread
    let cells = run.check["stored_cells"].as_u64().unwrap_or(0) as usize;
    let threads = (cells / 32_768).clamp(1, limits.threads.max(1));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    let start = run.dir.join(START);
    let options = Options {
        blocks: threads,
        output: Some(run.dir.clone()),
        resume: start.exists().then_some(start),
        ..Options::default()
    };
    let mut watcher = Watcher {
        run,
        events,
        deadline: Instant::now() + limits.wall_time,
        frame_cells: limits.frame_cells,
    };
    let pool = pool.map_err(|e| e.to_string())?;
    pool.install(|| case.observe(&options, &mut watcher))
        .map_err(|e| e.to_string())
}
