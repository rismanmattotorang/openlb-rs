// SPDX-License-Identifier: GPL-3.0-or-later
//! What is known about the server. Views observe it and change it only by its methods.

use crate::api::{Api, Method, Reply};
use gpui_kit::{AppContext as _, AsyncApp, Context, Task, WeakEntity};
use olb_view::protocol::{self, Check, Run, Sample, Submission, Surface};
use olb_view::{Grid, vti};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

/// Time between two looks at the server while a run is open.
pub const FAST: Duration = Duration::from_millis(500);
/// The same while nothing happens.
pub const SLOW: Duration = Duration::from_secs(3);

/// Results with more cells are not loaded as a whole.
const LARGEST_FILE: u64 = 1 << 24;

/// Completed steps, and has the run ended? The picture may be older than the last step, so its
/// own step does not tell whether there is a newer one; and the end may bring a newer one.
type Stage = (u64, bool);
/// Runs of which something is out of date.
type Due = Vec<(u64, Stage)>;

fn stage(r: &Run) -> Stage {
    let step = r.progress.as_ref().map_or(0, |p| p.step);
    (step, !r.status.is_open())
}

/// Runs, their histories and pictures.
pub struct Store {
    api: Rc<dyn Api>,
    cases: Vec<String>,
    runs: Vec<Run>,
    selected: Option<u64>,
    /// Runs other than the selected one whose pictures are needed.
    wanted: BTreeMap<&'static str, BTreeSet<u64>>,
    /// Flows from files, and the one that is shown instead of a run.
    files: BTreeMap<String, Arc<Grid>>,
    file: Option<String>,
    /// Runs whose histories only are needed.
    compared: BTreeSet<u64>,
    /// Ended runs without a picture.
    empty: BTreeSet<u64>,
    /// How far a run was when its history and its picture came.
    seen: [BTreeMap<u64, Stage>; 2],
    histories: BTreeMap<u64, Arc<Vec<Sample>>>,
    grids: BTreeMap<u64, Arc<Grid>>,
    offline: Option<String>,
    _follow: Task<()>,
}

fn json<T: serde::de::DeserializeOwned>(reply: Reply) -> Result<T, String> {
    serde_json::from_slice(&reply?).map_err(|e| format!("unexpected answer: {e}"))
}

impl Store {
    /// Start to follow a server.
    pub fn new(api: Rc<dyn Api>, cx: &mut Context<Self>) -> Self {
        let mut store = Self {
            api,
            cases: Vec::new(),
            runs: Vec::new(),
            selected: None,
            wanted: BTreeMap::new(),
            files: BTreeMap::new(),
            file: None,
            compared: BTreeSet::new(),
            empty: BTreeSet::new(),
            seen: Default::default(),
            histories: BTreeMap::new(),
            grids: BTreeMap::new(),
            offline: None,
            _follow: Task::ready(()),
        };
        store.follow(cx);
        store
    }

    /// Names of the offered cases.
    pub fn cases(&self) -> &[String] {
        &self.cases
    }
    /// All runs, the newest first.
    pub fn runs(&self) -> &[Run] {
        &self.runs
    }
    /// A run.
    pub fn run(&self, id: u64) -> Option<&Run> {
        self.runs.iter().find(|r| r.id == id)
    }
    /// The run that the user looks at.
    pub fn selected(&self) -> Option<&Run> {
        self.run(self.selected?)
    }
    /// The last picture of a run.
    pub fn grid(&self, id: u64) -> Option<&Arc<Grid>> {
        self.grids.get(&id)
    }
    /// The flow that the user looks at: an opened file, or the last picture of the run.
    pub fn picture(&self) -> Option<&Arc<Grid>> {
        match &self.file {
            Some(name) => self.files.get(name),
            None => self.grid(self.selected?),
        }
    }
    /// The opened files.
    pub fn files(&self) -> &BTreeMap<String, Arc<Grid>> {
        &self.files
    }
    /// The file that is shown instead of a run.
    pub fn file(&self) -> Option<&str> {
        self.file.as_deref()
    }
    /// Keep a flow from a file and show it.
    pub fn add_file(&mut self, name: String, grid: Grid, cx: &mut Context<Self>) {
        self.files.insert(name.clone(), Arc::new(grid));
        self.show_file(Some(name), cx);
    }
    /// Show a file, or the selected run again.
    pub fn show_file(&mut self, name: Option<String>, cx: &mut Context<Self>) {
        self.file = name.filter(|n| self.files.contains_key(n));
        cx.notify();
    }
    /// Forget a file.
    pub fn close_file(&mut self, name: &str, cx: &mut Context<Self>) {
        self.files.remove(name);
        self.file = self.file.take().filter(|f| f != name);
        cx.notify();
    }
    /// Progress of a run.
    pub fn history(&self, id: u64) -> Option<&Arc<Vec<Sample>>> {
        self.histories.get(&id)
    }
    /// Why the server does not answer.
    pub fn offline(&self) -> Option<&str> {
        self.offline.as_deref()
    }
    /// The way to the server.
    pub fn api(&self) -> &Rc<dyn Api> {
        &self.api
    }

    /// Look at another run.
    pub fn select(&mut self, id: u64, cx: &mut Context<Self>) {
        if self.file.take().is_some() {
            cx.notify();
        }
        if self.selected != Some(id) {
            self.selected = Some(id);
            cx.notify();
            self.follow(cx);
        }
    }
    /// The runs besides the selected one that a view needs.
    pub fn want(&mut self, view: &'static str, runs: BTreeSet<u64>, cx: &mut Context<Self>) {
        if self.wanted.get(view) != Some(&runs) {
            self.wanted.insert(view, runs);
            self.follow(cx);
        }
    }

    /// The runs whose histories are needed besides.
    pub fn compare(&mut self, runs: BTreeSet<u64>, cx: &mut Context<Self>) {
        if self.compared != runs {
            self.compared = runs;
            self.follow(cx);
        }
    }

    fn get(&self, path: String, cx: &Context<Self>) -> Task<Reply> {
        self.api.send(Method::Get, path, Vec::new(), cx)
    }

    /// Start to look at the server from the beginning, now.
    fn follow(&mut self, cx: &mut Context<Self>) {
        self._follow = cx.spawn(async move |this, cx| {
            let mut known = false;
            loop {
                if !known {
                    let Ok(names) = this.update(cx, |s, cx| s.get("/api/cases".into(), cx)) else {
                        return;
                    };
                    if let Ok(names) = json::<Vec<String>>(names.await) {
                        known = true;
                        let set = |s: &mut Self, cx: &mut Context<Self>| {
                            s.cases = names;
                            cx.notify();
                        };
                        if this.update(cx, set).is_err() {
                            return;
                        }
                    }
                }
                let Some(open) = Self::look(&this, cx).await else {
                    return;
                };
                let pause = if open { FAST } else { SLOW };
                cx.background_executor().timer(pause).await;
            }
        });
    }

    /// One look at the server: `true` if a run is open, `None` if the store is gone.
    async fn look(this: &WeakEntity<Self>, cx: &mut AsyncApp) -> Option<bool> {
        let runs = this
            .update(cx, |s, cx| s.get("/api/runs".into(), cx))
            .ok()?;
        let runs = json::<Vec<Run>>(runs.await);
        let (open, mut histories, mut pictures) = this.update(cx, |s, cx| s.take(runs, cx)).ok()?;
        for (id, stage) in histories.drain(..) {
            let path = format!("/api/runs/{id}/history");
            let reply = this.update(cx, |s, cx| s.get(path, cx)).ok()?;
            if let Ok(h) = json::<Vec<Sample>>(reply.await) {
                this.update(cx, |s, cx| {
                    s.histories.insert(id, Arc::new(h));
                    s.seen[0].insert(id, stage);
                    cx.notify();
                })
                .ok()?;
            }
        }
        for (id, stage) in pictures.drain(..) {
            let path = format!("/api/runs/{id}/frame");
            let reply = this.update(cx, |s, cx| s.get(path, cx)).ok()?;
            let grid = match reply.await {
                Ok(bytes) => cx
                    .background_spawn(async move { protocol::frame(&bytes) })
                    .await
                    .ok(),
                // a run that has just started has no picture yet
                Err(_) => Self::from_result(this, id, cx).await?,
            };
            if let Some(g) = grid {
                this.update(cx, |s, cx| {
                    s.seen[1].insert(id, stage);
                    let new = s.grids.get(&id).is_none_or(|old| old.step != g.step);
                    if new {
                        s.grids.insert(id, Arc::new(g));
                        cx.notify();
                    }
                })
                .ok()?;
            }
        }
        Some(open)
    }

    /// The server forgets old pictures; then the file with the result has to do. The outer
    /// `None` means that the store is gone.
    async fn from_result(
        this: &WeakEntity<Self>,
        id: u64,
        cx: &mut AsyncApp,
    ) -> Option<Option<Grid>> {
        let ended = this.update(cx, |s, cx| {
            let r = s.run(id).filter(|r| !r.status.is_open())?;
            let step = r.report.as_ref().map_or(stage(r).0, |p| p.steps);
            let fits = r.check.cells <= LARGEST_FILE;
            let path = format!("/api/runs/{id}/files/{}.vti", r.name);
            Some((step, fits.then(|| s.get(path, cx))))
        });
        let Some((step, reply)) = ended.ok()? else {
            return Some(None);
        };
        let bytes = match reply {
            Some(reply) => reply.await.ok(),
            None => None,
        };
        let grid = cx
            .background_spawn(async move { vti::read(&bytes?).ok() })
            .await;
        let there = this.update(cx, |s, cx| s.get("/api/runs".into(), cx));
        if grid.is_none() && there.ok()?.await.is_ok() {
            // the server is there but has no picture: ask only once
            let forget = |s: &mut Self, _: &mut Context<Self>| s.empty.insert(id);
            this.update(cx, forget).ok()?;
        }
        Some(grid.map(|g| Grid {
            step,
            time: f64::NAN,
            ..g
        }))
    }

    /// Take the list of runs; gives the runs whose histories and pictures are out of date.
    fn take(&mut self, runs: Result<Vec<Run>, String>, cx: &mut Context<Self>) -> (bool, Due, Due) {
        let mut runs = match runs {
            Ok(runs) => runs,
            Err(e) => {
                if self.offline.as_ref() != Some(&e) {
                    self.offline = Some(e);
                    cx.notify();
                }
                return (false, Vec::new(), Vec::new());
            }
        };
        runs.sort_by_key(|r| std::cmp::Reverse(r.id));
        if self.offline.take().is_some() || self.runs != runs {
            self.runs = runs;
            cx.notify();
        }
        if self.selected().is_none() {
            self.selected = self.runs.first().map(|r| r.id);
        }
        let pictures: BTreeSet<u64> = (self.wanted.values().flatten().copied())
            .chain(self.selected)
            .collect();
        let histories = &pictures | &self.compared;
        self.grids.retain(|id, _| pictures.contains(id));
        self.histories.retain(|id, _| histories.contains(id));
        self.seen[0].retain(|id, _| histories.contains(id));
        self.seen[1].retain(|id, _| pictures.contains(id));
        let old = |k: usize, r: &Run| self.seen[k].get(&r.id) != Some(&stage(r));
        let histories = (self.runs.iter()).filter(|r| histories.contains(&r.id) && old(0, r));
        let pictures = (self.runs.iter())
            .filter(|r| pictures.contains(&r.id) && old(1, r) && !self.empty.contains(&r.id));
        let ids = |r: &Run| (r.id, stage(r));
        (
            self.runs.iter().any(|r| r.status.is_open()),
            histories.map(ids).collect(),
            pictures.map(ids).collect(),
        )
    }

    /// Text of an offered case.
    pub fn case(&self, name: &str, cx: &mut Context<Self>) -> Task<Result<String, String>> {
        let reply = self.get(format!("/api/cases/{name}"), cx);
        cx.background_spawn(async move {
            String::from_utf8(reply.await?).map_err(|_| "the case is not text".into())
        })
    }

    /// The case file of a run.
    pub fn text_of(&self, id: u64, cx: &mut Context<Self>) -> Task<Result<String, String>> {
        let reply = self.get(format!("/api/runs/{id}/files/case.toml"), cx);
        cx.background_spawn(async move {
            String::from_utf8(reply.await?).map_err(|_| "the case is not text".into())
        })
    }

    fn post<T: serde::de::DeserializeOwned + Send + 'static>(
        &self,
        path: String,
        body: &impl serde::Serialize,
        cx: &mut Context<Self>,
    ) -> Task<Result<T, String>> {
        let body = serde_json::to_vec(body).unwrap_or_default();
        let reply = self.api.send(Method::Post, path, body, cx);
        cx.background_spawn(async move { json(reply.await) })
    }

    /// Cost and warnings of a case.
    pub fn check(&self, s: &Submission, cx: &mut Context<Self>) -> Task<Result<Check, String>> {
        self.post("/api/check".into(), s, cx)
    }

    /// The cells of a case.
    pub fn preview(
        &self,
        s: &Submission,
        cx: &mut Context<Self>,
    ) -> Task<Result<protocol::Geometry, String>> {
        let body = serde_json::to_vec(s).unwrap_or_default();
        let reply = self.api.send(Method::Post, "/api/preview".into(), body, cx);
        cx.background_spawn(
            async move { protocol::geometry(&reply.await?).map_err(|e| e.to_string()) },
        )
    }

    /// Give the server a surface in STL format; the answer has its name for cases.
    pub fn send_surface(
        &self,
        bytes: Vec<u8>,
        cx: &mut Context<Self>,
    ) -> Task<Result<Surface, String>> {
        let reply = self
            .api
            .send(Method::Post, "/api/surfaces".into(), bytes, cx);
        cx.background_spawn(async move { json(reply.await) })
    }

    /// Start a run and look at it.
    pub fn submit(&mut self, s: &Submission, cx: &mut Context<Self>) -> Task<Result<u64, String>> {
        let reply = self.post::<Run>("/api/runs".into(), s, cx);
        self.then_select(reply, cx)
    }
    /// Start a run again from its beginning.
    pub fn repeat(&mut self, id: u64, cx: &mut Context<Self>) -> Task<Result<u64, String>> {
        let nothing = serde_json::json!({});
        let reply = self.post::<Run>(format!("/api/runs/{id}/repeat"), &nothing, cx);
        self.then_select(reply, cx)
    }
    /// Save the fields of a run as a `.vti` file.
    pub fn save_fields(&self, id: u64, cx: &mut Context<Self>) -> Task<Result<u64, String>> {
        let name = self.run(id).map(|r| r.name.clone()).unwrap_or_default();
        let bytes = self.get(format!("/api/runs/{id}/files/{name}.vti"), cx);
        let api = self.api.clone();
        cx.spawn(async move |_, cx| {
            let bytes = bytes.await?;
            let saved = cx.update(|cx| api.save(format!("{name}-{id}.vti"), bytes, cx));
            saved.await.map(|_| id)
        })
    }
    /// End a run; it leaves a checkpoint.
    pub fn stop(&mut self, id: u64, cx: &mut Context<Self>) -> Task<Result<u64, String>> {
        let nothing = serde_json::json!({});
        let reply = self.post::<Run>(format!("/api/runs/{id}/stop"), &nothing, cx);
        self.then_select(reply, cx)
    }

    fn then_select(
        &mut self,
        reply: Task<Result<Run, String>>,
        cx: &mut Context<Self>,
    ) -> Task<Result<u64, String>> {
        cx.spawn(async move |this, cx| {
            let id = reply.await?.id;
            let look = |s: &mut Self, cx: &mut Context<Self>| {
                // not what a file shows
                s.file = None;
                s.selected = Some(id);
                s.follow(cx);
                cx.notify();
            };
            this.update(cx, look).map_err(|e| e.to_string())?;
            Ok(id)
        })
    }
}
