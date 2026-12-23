// SPDX-License-Identifier: GPL-3.0-or-later
//! The network of processors with its pictures. The view in space and the editor of the
//! network are two looks at the same [`Analysis`].

use crate::picture::Picture;
use crate::store::Store;
use gpui_kit::{AppContext as _, BackgroundExecutor, Context, Entity, Subscription, Task};
use olb_render::{Renderer, Scene};
use olb_view::analyse::Table;
use olb_view::cast::{Look, cast};
use olb_view::net::{Evaluator, Id, Kind, Layer, Net, NetError, Property, Value};
use olb_view::{Camera, Grid, Image, Mesh, Points, Scalar, Transfer};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Duration;

/// Everything that a picture depends on.
struct Request {
    net: Net,
    flows: HashMap<i64, Arc<Grid>>,
    files: BTreeMap<String, Arc<Grid>>,
    camera: Camera,
    clip: [[f32; 2]; 3],
    background: [f32; 3],
    size: [usize; 2],
    scale: f32,
}

/// What comes back.
struct Answer {
    image: Option<Image>,
    problems: BTreeMap<Id, String>,
    plots: BTreeMap<Id, Vec<Arc<Table>>>,
    device: String,
    points: Option<Points>,
}

/// Lives on a background thread while it draws.
#[derive(Default)]
struct Engine {
    evaluator: Evaluator,
    renderer: Option<Result<Renderer, String>>,
    drawn: Vec<Layer>,
}

/// Are two layers drawn from the same data? Opacities and the range of a volume are not data
/// on the GPU.
fn same(a: &Layer, b: &Layer) -> bool {
    match (a, b) {
        (Layer::Volume { field: a, .. }, Layer::Volume { field: b, .. }) => Arc::ptr_eq(a, b),
        (Layer::Mesh(_, a, m, r), Layer::Mesh(_, b, n, s)) => Arc::ptr_eq(a, b) && m == n && r == s,
        (Layer::Lines(_, a, m, r), Layer::Lines(_, b, n, s)) => {
            Arc::ptr_eq(a, b) && m == n && r == s
        }
        _ => false,
    }
}

impl Engine {
    async fn answer(&mut self, r: &Request, timer: &BackgroundExecutor) -> Answer {
        let flows = |run: i64, file: &str| {
            if !file.is_empty() {
                let none = || format!("the file {file:?} is not open");
                return r.files.get(file).cloned().ok_or_else(none);
            }
            let none = || "no picture of this run yet".to_string();
            r.flows.get(&run).cloned().ok_or_else(none)
        };
        let mut plots = BTreeMap::new();
        let mut layers = Vec::new();
        let first = r.net.first(Kind::View);
        for node in r.net.nodes() {
            let value = self.evaluator.value(&r.net, node.id, &flows);
            match value {
                Ok(Value::Plot(tables)) => {
                    plots.insert(node.id, tables);
                }
                Ok(Value::View(all)) if Some(node.id) == first => layers = all,
                _ => {}
            }
        }
        let problem = |id: Id| Some((id, self.evaluator.last(id)?.as_ref().err()?.clone()));
        let mut problems: BTreeMap<Id, String> =
            r.net.nodes().filter_map(|n| problem(n.id)).collect();
        let points = layers.first().map(Layer::points);
        let mut image = None;
        let visible = r.size.iter().all(|n| *n > 0);
        if let (Some(points), Some(view), true) = (points, first, visible) {
            match self.draw(r, layers, points, timer).await {
                Ok((i, missing)) => {
                    image = Some(i);
                    problems.extend(missing.map(|m| (view, m)));
                }
                Err(e) => {
                    problems.insert(view, e);
                }
            }
        }
        let device = match &self.renderer {
            Some(Ok(gpu)) => gpu.name().to_string(),
            Some(Err(e)) => format!("drawn without GPU: {e}"),
            None => String::new(),
        };
        Answer {
            image,
            problems,
            plots,
            device,
            points,
        }
    }

    async fn draw(
        &mut self,
        r: &Request,
        layers: Vec<Layer>,
        points: Points,
        timer: &BackgroundExecutor,
    ) -> Result<(Image, Option<String>), String> {
        let mut look = Look::new([0.0, 1.0]);
        (look.clip, look.background) = (r.clip, r.background);
        let mut volume: Option<Arc<Scalar>> = None;
        for l in &layers {
            if l.points().size != points.size {
                return Err("the layers come from different grids".into());
            }
            if let Layer::Volume {
                field,
                transfer,
                range,
                density,
            } = l
            {
                (look.transfer, look.range) = (transfer.clone(), *range);
                look.density = *density;
                volume = Some(field.clone());
            }
        }
        if self.renderer.is_none() {
            self.renderer = Some(Renderer::new().await.map_err(|e| e.to_string()));
        }
        let [w, h] = r.size;
        let Some(Ok(gpu)) = &mut self.renderer else {
            // a coarse picture of the volume is better than none
            look.samples = 1.0;
            let field = volume.ok_or("surfaces and lines need a GPU")?;
            let image = cast(&field, &look, &r.camera, w.div_ceil(4), h.div_ceil(4));
            let missing = layers.len() > 1;
            let missing =
                missing.then(|| "surfaces and lines are left out: they need a GPU".into());
            return Ok((image, missing));
        };
        let as_before = self.drawn.len() == layers.len()
            && self.drawn.iter().zip(&layers).all(|(a, b)| same(a, b));
        if !as_before {
            self.drawn.clear();
            gpu.set_field(volume.as_deref());
            let surfaces: Vec<_> = (layers.iter())
                .filter_map(|l| match l {
                    Layer::Mesh(_, mesh, map, range) => Some((&**mesh as &Mesh, *map, *range)),
                    _ => None,
                })
                .collect();
            let lines: Vec<_> = (layers.iter())
                .filter_map(|l| match l {
                    Layer::Lines(_, lines, map, range) => Some((&**lines, *map, *range)),
                    _ => None,
                })
                .collect();
            if !gpu.set_surfaces(&surfaces) || !gpu.set_lines(&lines) {
                return Err("the surfaces and lines are too large for this GPU".into());
            }
            self.drawn = layers;
        }
        let scene = Scene {
            points,
            look,
            line_width: 1.5 * r.scale,
            outline: true,
        };
        let pending = gpu.draw(&scene, &r.camera, w, h);
        let mut pending = pending.map_err(|e| e.to_string())?;
        while !pending.is_ready().map_err(|e| e.to_string())? {
            timer.timer(Duration::from_millis(4)).await;
        }
        let image = pending.image().await;
        image.map(|i| (i, None)).map_err(|e| e.to_string())
    }
}

/// The network, the camera and the last pictures.
pub struct Analysis {
    store: Entity<Store>,
    net: Net,
    camera: Camera,
    clip: [[f32; 2]; 3],
    background: [f32; 3],
    size: [usize; 2],
    scale: f32,
    picture: Picture,
    last: Option<Image>,
    problems: BTreeMap<Id, String>,
    plots: BTreeMap<Id, Vec<Arc<Table>>>,
    device: String,
    points: Option<Points>,
    engine: Option<Engine>,
    again: bool,
    /// Is somebody looking?
    visible: bool,
    drawn: u64,
    _work: Task<()>,
    _subscription: Subscription,
}

impl Analysis {
    /// The network for the view in space.
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let observe = cx.observe(&store, |this, _, cx| this.refresh(cx));
        Self {
            store,
            net: Net::space(),
            camera: Camera::default(),
            clip: [[0.0, 1.0]; 3],
            background: [0.07, 0.08, 0.1],
            size: [0; 2],
            scale: 1.0,
            picture: Picture::default(),
            last: None,
            problems: BTreeMap::new(),
            plots: BTreeMap::new(),
            device: String::new(),
            points: None,
            engine: Some(Engine::default()),
            again: false,
            visible: false,
            drawn: 0,
            _work: Task::ready(()),
            _subscription: observe,
        }
    }

    /// The server.
    pub fn store(&self) -> &Entity<Store> {
        &self.store
    }
    /// The network.
    pub fn net(&self) -> &Net {
        &self.net
    }
    /// The camera.
    pub fn camera(&self) -> &Camera {
        &self.camera
    }
    /// The shown part of the box.
    pub fn clip(&self) -> [[f32; 2]; 3] {
        self.clip
    }
    /// The picture in space.
    pub fn picture(&self) -> &Picture {
        &self.picture
    }
    /// Its pixels, to save them.
    pub fn image(&self) -> Option<&Image> {
        self.last.as_ref()
    }
    /// What is wrong with a processor.
    pub fn problem(&self, id: Id) -> Option<&str> {
        self.problems.get(&id).map(String::as_str)
    }
    /// The tables of a plot.
    pub fn plot(&self, id: Id) -> &[Arc<Table>] {
        self.plots.get(&id).map_or(&[], Vec::as_slice)
    }
    /// The GPU, or why there is none.
    pub fn device(&self) -> &str {
        &self.device
    }
    /// The grid of the picture.
    pub fn points(&self) -> Option<&Points> {
        self.points.as_ref()
    }
    /// How many pictures were drawn since the start.
    pub fn drawn(&self) -> u64 {
        self.drawn
    }

    /// Change the network. A refused change leaves it as it was.
    pub fn edit<R>(
        &mut self,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Net) -> Result<R, NetError>,
    ) -> Result<R, NetError> {
        let mut net = self.net.clone();
        let result = f(&mut net)?;
        self.net = net;
        let run = |id: Id| match self.net.get(id, "run") {
            Some(Property::Whole(n)) => u64::try_from(n).ok().filter(|n| *n > 0),
            _ => None,
        };
        let runs: BTreeSet<u64> = self.net.nodes().filter_map(|n| run(n.id)).collect();
        self.store.update(cx, |s, cx| s.want("analysis", runs, cx));
        self.refresh(cx);
        cx.notify();
        Ok(result)
    }
    /// Change a property; a value that does not fit is ignored.
    pub fn set(&mut self, id: Id, name: &str, value: Property, cx: &mut Context<Self>) {
        let _ = self.edit(cx, |n| n.set(id, name, value));
    }

    /// Is a layer connected with the view?
    pub fn is_shown(&self, id: Id) -> bool {
        let view = self.net.first(Kind::View);
        let mut all = self.net.connections().iter();
        all.any(|c| c.from == id && Some(c.to) == view)
    }
    /// Connect a layer with the view, or disconnect it.
    pub fn show(&mut self, id: Id, shown: bool, cx: &mut Context<Self>) {
        let Some(view) = self.net.first(Kind::View) else {
            return;
        };
        let _ = self.edit(cx, |n| {
            if shown {
                return n.connect(id, view, "layers");
            }
            let all: Vec<_> = n.connections().to_vec();
            for c in all.iter().filter(|c| c.from == id && c.to == view) {
                n.disconnect(c);
            }
            Ok(())
        });
    }

    /// Move the camera.
    pub fn look(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut Camera)) {
        f(&mut self.camera);
        self.refresh(cx);
    }
    /// Show a part of the box along an axis.
    pub fn cut(&mut self, axis: usize, part: [f32; 2], cx: &mut Context<Self>) {
        self.clip[axis] = part;
        self.refresh(cx);
    }
    /// The size of the picture in pixels of the screen, and how many of them make a point.
    pub fn resize(&mut self, size: [usize; 2], scale: f32, cx: &mut Context<Self>) {
        if self.size != size {
            (self.size, self.scale) = (size, scale);
            self.refresh(cx);
        }
    }
    /// Nothing is computed while nobody looks.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible != visible {
            self.visible = visible;
            self.refresh(cx);
        }
    }

    fn request(&self, cx: &Context<Self>) -> Request {
        let store = self.store.read(cx);
        let mut flows = HashMap::new();
        if let Some(g) = store.picture() {
            flows.insert(0, g.clone());
        }
        for r in store.runs() {
            if let Some(g) = store.grid(r.id) {
                flows.insert(r.id as i64, g.clone());
            }
        }
        Request {
            net: self.net.clone(),
            flows,
            files: store.files().clone(),
            camera: self.camera,
            clip: self.clip,
            background: self.background,
            size: self.size,
            scale: self.scale,
        }
    }

    /// Draw again; while a picture is in work, the next one waits and takes the newest state.
    fn refresh(&mut self, cx: &mut Context<Self>) {
        if !self.visible {
            return;
        }
        let Some(mut engine) = self.engine.take() else {
            self.again = true;
            return;
        };
        let request = self.request(cx);
        let timer = cx.background_executor().clone();
        let work = cx.background_spawn(async move {
            let answer = engine.answer(&request, &timer).await;
            (engine, answer)
        });
        self._work = cx.spawn(async move |this, cx| {
            let (engine, answer) = work.await;
            let _ = this.update(cx, |this, cx| {
                this.engine = Some(engine);
                this.take(answer, cx);
                if std::mem::take(&mut this.again) {
                    this.refresh(cx);
                }
            });
        });
    }

    fn take(&mut self, a: Answer, cx: &mut Context<Self>) {
        match a.image {
            Some(image) => {
                self.picture.replace(image.clone(), cx);
                self.last = Some(image);
                self.drawn += 1;
            }
            None => {
                self.picture.clear(cx);
                self.last = None;
            }
        }
        (self.problems, self.plots) = (a.problems, a.plots);
        (self.device, self.points) = (a.device, a.points);
        cx.notify();
    }
}

/// Opacities that show the layer kinds well at the start.
pub fn default_opacity(signed: bool) -> Vec<[f32; 2]> {
    let t = if signed {
        Transfer::signed()
    } else {
        Transfer::default()
    };
    t.points().to_vec()
}
