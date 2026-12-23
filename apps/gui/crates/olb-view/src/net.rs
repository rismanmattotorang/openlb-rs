// SPDX-License-Identifier: GPL-3.0-or-later
//! Analyses as networks of processors (`docs/gui/SPECS-GUI.md`, section 6.1). A processor
//! takes values at its inputs and gives one value. Only what depends on a change is computed
//! again.

use crate::Quantity;
use crate::analyse::{self, Table};
use crate::color::{Map, Transfer, color_range};
use crate::grid::{Grid, Points, Scalar};
use crate::iso::{Mesh, isosurface};
use crate::slice::Slice;
use crate::stream::{Lines, Trace, seeds, streamlines};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// Number of a processor in its network.
pub type Id = u32;

/// What a processor does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// The flow of a run or of a file.
    Source,
    /// A quantity of the flow.
    Quantity,
    /// Values times a factor plus a number, for example a pressure coefficient.
    Scale,
    /// The first field minus the second.
    Difference,
    /// Mean of several fields at each point.
    Mean,
    /// Standard deviation of several fields at each point.
    Deviation,
    /// A plane in space.
    Slice,
    /// The surface where a field has a value.
    Isosurface,
    /// Lines along the velocity.
    Streamlines,
    /// The field as a cloud.
    Volume,
    /// Walls and obstacles.
    Geometry,
    /// Values along a line.
    Profile,
    /// Smallest, largest, mean, deviation.
    Statistics,
    /// How often values occur.
    Histogram,
    /// Everything that is drawn in one picture.
    View,
    /// Tables in one plot.
    Plot,
}

/// Type of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    /// A flow.
    Grid,
    /// One number per point.
    Scalar,
    /// Something to draw in space.
    Layer,
    /// Columns of numbers.
    Table,
    /// A finished picture or plot; no processor takes it.
    Result,
}

/// An input of a processor.
#[derive(Clone, Copy, Debug)]
pub struct Input {
    /// Name.
    pub name: &'static str,
    /// What it takes.
    pub ty: Type,
    /// Does it take any number of connections?
    pub many: bool,
    /// Can it stay empty?
    pub optional: bool,
}

const fn input(name: &'static str, ty: Type) -> Input {
    Input {
        name,
        ty,
        many: false,
        optional: false,
    }
}
const fn many(name: &'static str, ty: Type) -> Input {
    Input {
        many: true,
        ..input(name, ty)
    }
}
const fn optional(name: &'static str, ty: Type) -> Input {
    Input {
        optional: true,
        ..input(name, ty)
    }
}

/// Value of a property.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Property {
    /// Yes or no.
    Switch(bool),
    /// A whole number.
    Whole(i64),
    /// A number.
    Number(f64),
    /// A name from a list, or free text.
    Text(String),
    /// Places and opacities of a transfer function.
    Points(Vec<[f32; 2]>),
}

/// What a property may be; interfaces build their controls from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Form {
    /// Yes or no.
    Switch(bool),
    /// Between two limits.
    Whole(i64, [i64; 2]),
    /// Between two limits.
    Number(f64, [f64; 2]),
    /// One of a list; the first is the default.
    Choice(&'static [&'static str]),
    /// Free text.
    Text,
    /// Opacity from 0 to 1.
    Opacity,
}

impl Form {
    fn default(self) -> Property {
        match self {
            Self::Switch(v) => Property::Switch(v),
            Self::Whole(v, _) => Property::Whole(v),
            Self::Number(v, _) => Property::Number(v),
            Self::Choice(all) => Property::Text(all[0].into()),
            Self::Text => Property::Text(String::new()),
            Self::Opacity => Property::Points(Transfer::default().points().to_vec()),
        }
    }
    /// The value if it fits, moved into the limits; `None` if it has another type.
    fn fit(self, p: Property) -> Option<Property> {
        Some(match (self, p) {
            (Self::Switch(_), p @ Property::Switch(_)) => p,
            (Self::Whole(_, [a, b]), Property::Whole(v)) => Property::Whole(v.clamp(a, b)),
            (Self::Number(_, [a, b]), Property::Number(v)) if !v.is_nan() => {
                Property::Number(v.clamp(a, b))
            }
            // a file may say 1 where 1.0 is meant
            (Self::Number(_, [a, b]), Property::Whole(v)) => {
                Property::Number((v as f64).clamp(a, b))
            }
            (Self::Choice(all), Property::Text(v)) if all.contains(&v.as_str()) => {
                Property::Text(v)
            }
            (Self::Text, p @ Property::Text(_)) => p,
            (Self::Opacity, Property::Points(v)) => {
                Property::Points(Transfer::new(Map::Grey, &v).points().to_vec())
            }
            _ => return None,
        })
    }
}

const MAX: f64 = 1e30;
const QUANTITIES: Form = Form::Choice(&[
    "speed",
    "u",
    "v",
    "w",
    "pressure",
    "vorticity",
    "vorticity_z",
    "q",
    "helicity",
]);
const MAPS: Form = Form::Choice(&["auto", "viridis", "inferno", "cool_warm", "grey"]);
const AXES: Form = Form::Choice(&["x", "y", "z"]);
const SHARE: Form = Form::Number(0.5, [0.0, 1.0]);
const ANY: Form = Form::Number(0.0, [-MAX, MAX]);

/// Colours of a layer: map, and either the whole range of the field or a fixed one.
macro_rules! colored {
    ($($other:expr),* $(,)?) => {
        &[$($other,)* ("map", MAPS), ("fixed", Form::Switch(false)), ("from", ANY), ("to", ANY)]
    };
}

impl Kind {
    /// All kinds.
    pub const ALL: [Self; 16] = [
        Self::Source,
        Self::Quantity,
        Self::Scale,
        Self::Difference,
        Self::Mean,
        Self::Deviation,
        Self::Slice,
        Self::Isosurface,
        Self::Streamlines,
        Self::Volume,
        Self::Geometry,
        Self::Profile,
        Self::Statistics,
        Self::Histogram,
        Self::View,
        Self::Plot,
    ];

    /// Name for people.
    pub fn name(self) -> &'static str {
        match self {
            Self::Source => "Source",
            Self::Quantity => "Quantity",
            Self::Scale => "Scale",
            Self::Difference => "Difference",
            Self::Mean => "Mean",
            Self::Deviation => "Deviation",
            Self::Slice => "Slice",
            Self::Isosurface => "Isosurface",
            Self::Streamlines => "Streamlines",
            Self::Volume => "Volume",
            Self::Geometry => "Geometry",
            Self::Profile => "Profile",
            Self::Statistics => "Statistics",
            Self::Histogram => "Histogram",
            Self::View => "View",
            Self::Plot => "Plot",
        }
    }

    /// The inputs.
    pub fn inputs(self) -> &'static [Input] {
        const FLOW: Input = input("flow", Type::Grid);
        const FIELD: Input = input("field", Type::Scalar);
        const COLOR: Input = optional("colour", Type::Scalar);
        match self {
            Self::Source => &[],
            Self::Quantity | Self::Geometry => &[FLOW],
            Self::Scale | Self::Slice | Self::Volume => &[FIELD],
            Self::Profile | Self::Statistics | Self::Histogram => &[FIELD],
            Self::Difference => const { &[FIELD, input("minus", Type::Scalar)] },
            Self::Mean | Self::Deviation => const { &[many("fields", Type::Scalar)] },
            Self::Isosurface => &[FIELD, COLOR],
            Self::Streamlines => &[FLOW, COLOR],
            Self::View => const { &[many("layers", Type::Layer)] },
            Self::Plot => const { &[many("tables", Type::Table)] },
        }
    }

    /// Type of the output.
    pub fn output(self) -> Type {
        match self {
            Self::Source => Type::Grid,
            Self::Quantity | Self::Scale | Self::Difference | Self::Mean | Self::Deviation => {
                Type::Scalar
            }
            Self::Slice | Self::Isosurface | Self::Streamlines | Self::Volume | Self::Geometry => {
                Type::Layer
            }
            Self::Profile | Self::Statistics | Self::Histogram => Type::Table,
            Self::View | Self::Plot => Type::Result,
        }
    }

    /// Names and forms of the properties.
    pub fn properties(self) -> &'static [(&'static str, Form)] {
        match self {
            // run 0 is the one that the user looks at
            Self::Source => &[("run", Form::Whole(0, [0, i64::MAX])), ("file", Form::Text)],
            Self::Quantity => &[("quantity", QUANTITIES)],
            Self::Scale => &[("factor", Form::Number(1.0, [-MAX, MAX])), ("plus", ANY)],
            Self::Slice => colored![("axis", AXES), ("place", SHARE)],
            Self::Isosurface => colored![
                ("relative", Form::Switch(true)),
                ("level", Form::Number(0.5, [-MAX, MAX])),
            ],
            Self::Streamlines => colored![
                ("axis", AXES),
                ("place", Form::Number(0.05, [0.0, 1.0])),
                ("count", Form::Whole(100, [1, 5000])),
            ],
            Self::Volume => colored![
                ("opacity", Form::Opacity),
                ("density", Form::Number(4.0, [0.0, 20.0])),
            ],
            Self::Profile => &[("axis", AXES), ("x", SHARE), ("y", SHARE), ("z", SHARE)],
            Self::Histogram => &[("bins", Form::Whole(50, [1, 1000]))],
            Self::Difference
            | Self::Mean
            | Self::Deviation
            | Self::Geometry
            | Self::Statistics
            | Self::View
            | Self::Plot => &[],
        }
    }

    fn form(self, name: &str) -> Option<Form> {
        let all = self.properties().iter();
        all.clone().find(|p| p.0 == name).map(|p| p.1)
    }
}

/// Something to draw in space.
#[derive(Clone, Debug)]
pub enum Layer {
    /// A cloud.
    Volume {
        /// The values.
        field: Arc<Scalar>,
        /// Colours and opacities.
        transfer: Transfer,
        /// Values with the first and the last colour.
        range: [f32; 2],
        /// Factor for the opacities.
        density: f32,
    },
    /// A surface.
    Mesh(Points, Arc<Mesh>, Map, [f32; 2]),
    /// Lines.
    Lines(Points, Arc<Lines>, Map, [f32; 2]),
}

impl Layer {
    /// The grid that it comes from.
    pub fn points(&self) -> Points {
        match self {
            Self::Volume { field, .. } => field.points,
            Self::Mesh(p, ..) | Self::Lines(p, ..) => *p,
        }
    }
}

/// What a processor gives.
#[derive(Clone, Debug)]
pub enum Value {
    /// A flow.
    Grid(Arc<Grid>),
    /// One number per point.
    Scalar(Arc<Scalar>),
    /// Something to draw.
    Layer(Layer),
    /// Numbers.
    Table(Arc<Table>),
    /// The layers of a picture.
    View(Vec<Layer>),
    /// The tables of a plot.
    Plot(Vec<Arc<Table>>),
}

/// A processor in a network.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// Its number.
    pub id: Id,
    /// What it does.
    pub kind: Kind,
    /// Its place in the editor.
    #[serde(default)]
    pub at: [f32; 2],
    #[serde(default)]
    properties: BTreeMap<String, Property>,
}

/// From the output of one processor to an input of another.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Connection {
    /// The processor that gives the value.
    pub from: Id,
    /// The processor that takes it.
    pub to: Id,
    /// Name of the input.
    pub input: String,
}

/// Two properties that stay equal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    /// Processor and property.
    pub a: (Id, String),
    /// Processor and property.
    pub b: (Id, String),
}

/// Why a change of a network is refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NetError {
    /// No such processor.
    #[error("there is no processor {0}")]
    Node(Id),
    /// No such input.
    #[error("{0} has no input {1:?}")]
    Input(&'static str, String),
    /// No such property, or the value does not fit.
    #[error("{0} has no property {1:?} with this value")]
    Property(&'static str, String),
    /// The types differ.
    #[error("{0} gives something else than {1} takes")]
    Type(&'static str, &'static str),
    /// A processor would depend on itself.
    #[error("this connection would close a circle")]
    Circle,
    /// The file is not a network.
    #[error("not a network: {0}")]
    File(String),
}

/// Processors and their connections.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Net {
    nodes: BTreeMap<Id, Node>,
    connections: Vec<Connection>,
    links: Vec<Link>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u32,
    #[serde(default)]
    node: Vec<Node>,
    #[serde(default)]
    connection: Vec<Connection>,
    #[serde(default)]
    link: Vec<Link>,
}

const VERSION: u32 = 1;
/// More processors than this are refused; a file cannot make the program hang.
const MOST: usize = 1000;
const MOST_CONNECTIONS: usize = 10_000;
const LAST: Id = 1_000_000;

impl Net {
    /// The processors in the order of their numbers.
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }
    /// A processor.
    pub fn node(&self, id: Id) -> Option<&Node> {
        self.nodes.get(&id)
    }
    /// The first processor of a kind.
    pub fn first(&self, kind: Kind) -> Option<Id> {
        self.nodes().find(|n| n.kind == kind).map(|n| n.id)
    }
    /// The connections.
    pub fn connections(&self) -> &[Connection] {
        &self.connections
    }
    /// The links.
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Add a processor with its default properties.
    pub fn add(&mut self, kind: Kind, at: [f32; 2]) -> Id {
        let next = self.nodes.last_key_value().map_or(1, |(id, _)| id + 1);
        let id = if next <= LAST {
            next
        } else {
            let free = (1..=LAST).find(|id| !self.nodes.contains_key(id));
            free.expect("fewer processors than numbers")
        };
        let node = Node {
            id,
            kind,
            at,
            properties: BTreeMap::new(),
        };
        self.nodes.insert(id, node);
        id
    }
    /// Remove a processor with its connections and links.
    pub fn remove(&mut self, id: Id) {
        self.nodes.remove(&id);
        self.connections.retain(|c| c.from != id && c.to != id);
        self.links.retain(|l| l.a.0 != id && l.b.0 != id);
    }
    /// Move a processor in the editor.
    pub fn place(&mut self, id: Id, at: [f32; 2]) {
        if let Some(n) = self
            .nodes
            .get_mut(&id)
            .filter(|_| at.iter().all(|v| v.is_finite()))
        {
            n.at = at;
        }
    }

    fn need(&self, id: Id) -> Result<&Node, NetError> {
        self.nodes.get(&id).ok_or(NetError::Node(id))
    }

    /// Connect an output with an input. A connection that the input already has is replaced,
    /// unless it takes many.
    pub fn connect(&mut self, from: Id, to: Id, name: &str) -> Result<(), NetError> {
        let (a, b) = (self.need(from)?.kind, self.need(to)?.kind);
        let mut inputs = b.inputs().iter();
        let input = inputs.find(|i| i.name == name);
        let input = input.ok_or_else(|| NetError::Input(b.name(), name.into()))?;
        if a.output() != input.ty {
            return Err(NetError::Type(a.name(), b.name()));
        }
        if self.sources_of(from).contains(&to) {
            return Err(NetError::Circle);
        }
        self.connections.retain(|c| {
            let same = c.to == to && c.input == name;
            !same || (input.many && c.from != from)
        });
        self.connections.push(Connection {
            from,
            to,
            input: name.into(),
        });
        Ok(())
    }
    /// Remove a connection.
    pub fn disconnect(&mut self, c: &Connection) {
        self.connections.retain(|d| d != c);
    }

    /// A processor and everything that it depends on.
    fn sources_of(&self, id: Id) -> BTreeSet<Id> {
        let mut found = BTreeSet::from([id]);
        let mut open = vec![id];
        while let Some(id) = open.pop() {
            for c in self.connections.iter().filter(|c| c.to == id) {
                if found.insert(c.from) {
                    open.push(c.from);
                }
            }
        }
        found
    }

    /// Value of a property.
    pub fn get(&self, id: Id, name: &str) -> Option<Property> {
        let node = self.node(id)?;
        let form = node.kind.form(name)?;
        let own = node.properties.get(name).cloned();
        Some(own.unwrap_or_else(|| form.default()))
    }

    /// Change a property and all that are linked with it.
    pub fn set(&mut self, id: Id, name: &str, value: Property) -> Result<(), NetError> {
        let mut open = vec![(id, name.to_string())];
        let mut fitted = Vec::new();
        while let Some((id, name)) = open.pop() {
            if fitted.iter().any(|(i, n, _)| *i == id && *n == name) {
                continue;
            }
            let kind = self.need(id)?.kind;
            let form = kind.form(&name);
            let fit = form.and_then(|f| f.fit(value.clone()));
            let Some(fit) = fit else {
                return Err(NetError::Property(kind.name(), name));
            };
            for l in &self.links {
                for (this, other) in [(&l.a, &l.b), (&l.b, &l.a)] {
                    if this.0 == id && this.1 == name {
                        open.push(other.clone());
                    }
                }
            }
            fitted.push((id, name, fit));
        }
        for (id, name, value) in fitted {
            if let Some(node) = self.nodes.get_mut(&id) {
                node.properties.insert(name, value);
            }
        }
        Ok(())
    }

    /// Keep two properties equal from now on; the second takes the value of the first.
    pub fn link(&mut self, a: (Id, &str), b: (Id, &str)) -> Result<(), NetError> {
        let kind = self.need(a.0)?.kind.name();
        let value = self.get(a.0, a.1);
        let value = value.ok_or_else(|| NetError::Property(kind, a.1.into()))?;
        self.set(b.0, b.1, value)?;
        let link = Link {
            a: (a.0, a.1.into()),
            b: (b.0, b.1.into()),
        };
        if link.a != link.b && !self.links.contains(&link) {
            self.links.push(link);
        }
        Ok(())
    }
    /// End a link.
    pub fn unlink(&mut self, link: &Link) {
        self.links.retain(|l| l != link);
    }

    /// As text.
    pub fn to_toml(&self) -> String {
        let file = File {
            version: VERSION,
            node: self.nodes.values().cloned().collect(),
            connection: self.connections.clone(),
            link: self.links.clone(),
        };
        toml::to_string(&file).expect("numbers, names and lists")
    }

    /// From text. Everything is checked as if it were entered by hand.
    pub fn from_toml(text: &str) -> Result<Self, NetError> {
        let file: File = toml::from_str(text).map_err(|e| NetError::File(e.to_string()))?;
        if file.version != VERSION {
            let e = format!("version {} is not {VERSION}", file.version);
            return Err(NetError::File(e));
        }
        if file.node.len() > MOST {
            return Err(NetError::File(format!("more than {MOST} processors")));
        }
        if file.connection.len().max(file.link.len()) > MOST_CONNECTIONS {
            let e = format!("more than {MOST_CONNECTIONS} connections or links");
            return Err(NetError::File(e));
        }
        let mut net = Self::default();
        for mut node in file.node {
            let id = node.id;
            let properties = std::mem::take(&mut node.properties);
            if node.at.iter().any(|v| !v.is_finite()) {
                node.at = [0.0; 2];
            }
            if id > LAST || net.nodes.insert(id, node).is_some() {
                return Err(NetError::File(format!(
                    "processor {id} twice or impossible"
                )));
            }
            for (name, value) in properties {
                net.set(id, &name, value)?;
            }
        }
        for c in file.connection {
            net.connect(c.from, c.to, &c.input)?;
        }
        for l in file.link {
            net.link((l.a.0, &l.a.1), (l.b.0, &l.b.1))?;
        }
        Ok(net)
    }

    /// The network behind the view in space: a volume, and prepared but not connected an
    /// isosurface, streamlines, a slice and the walls.
    pub fn space() -> Self {
        let mut n = Self::default();
        let column = |c: f32, r: f32| [40.0 + 220.0 * c, 40.0 + 110.0 * r];
        let source = n.add(Kind::Source, column(0.0, 1.0));
        let quantity = n.add(Kind::Quantity, column(1.0, 0.0));
        let layers = [
            Kind::Volume,
            Kind::Isosurface,
            Kind::Streamlines,
            Kind::Slice,
            Kind::Geometry,
        ];
        let layers: Vec<Id> = (layers.into_iter().enumerate())
            .map(|(k, kind)| n.add(kind, column(2.0, k as f32)))
            .collect();
        let view = n.add(Kind::View, column(3.0, 1.0));
        let mut connect = |a, b, name| n.connect(a, b, name).expect("types fit");
        connect(source, quantity, "flow");
        connect(quantity, layers[0], "field");
        connect(quantity, layers[1], "field");
        connect(source, layers[2], "flow");
        connect(quantity, layers[2], "colour");
        connect(quantity, layers[3], "field");
        connect(source, layers[4], "flow");
        connect(layers[0], view, "layers");
        n
    }
}

impl Net {
    /// Compare runs: the difference of the first two, and mean and deviation of all, for
    /// one quantity, with the statistics of the difference.
    pub fn compare(runs: &[i64]) -> Self {
        let mut n = Self::default();
        let column = |c: f32, r: f32| [40.0 + 220.0 * c, 40.0 + 110.0 * r];
        let mut fields = Vec::new();
        for (k, run) in runs.iter().enumerate() {
            let source = n.add(Kind::Source, column(0.0, k as f32));
            let _ = n.set(source, "run", Property::Whole(*run));
            let field = n.add(Kind::Quantity, column(1.0, k as f32));
            n.connect(source, field, "flow").expect("types fit");
            // one choice of the quantity for all
            if let Some(first) = fields.first() {
                n.link((*first, "quantity"), (field, "quantity"))
                    .expect("same form");
            }
            fields.push(field);
        }
        let difference = n.add(Kind::Difference, column(2.0, 0.0));
        let mean = n.add(Kind::Mean, column(2.0, 1.0));
        let deviation = n.add(Kind::Deviation, column(2.0, 2.0));
        let numbers = n.add(Kind::Statistics, column(3.0, 1.0));
        let slice = n.add(Kind::Slice, column(3.0, 0.0));
        let view = n.add(Kind::View, column(4.0, 0.0));
        let plot = n.add(Kind::Plot, column(4.0, 1.0));
        let mut connect = |a, b, name| n.connect(a, b, name).expect("types fit");
        for (f, name) in fields.iter().zip(["field", "minus"]) {
            connect(*f, difference, name);
        }
        for f in &fields {
            connect(*f, mean, "fields");
            connect(*f, deviation, "fields");
        }
        connect(difference, numbers, "field");
        connect(difference, slice, "field");
        connect(slice, view, "layers");
        connect(numbers, plot, "tables");
        n
    }
}

/// Outcome of a processor.
pub type Outcome = Result<Value, String>;

struct Cached {
    kind: Kind,
    properties: BTreeMap<String, Property>,
    /// Input and version of each value.
    inputs: Vec<(&'static str, Id, u64)>,
    version: u64,
    outcome: Outcome,
}

/// Computes networks and keeps the results.
#[derive(Default)]
pub struct Evaluator {
    cache: HashMap<Id, Cached>,
    version: u64,
    runs: u64,
}

/// Gives the flow for a source: number of the run (0: the one that the user looks at) and
/// name of the file (empty: none).
pub type Flows<'a> = dyn Fn(i64, &str) -> Result<Arc<Grid>, String> + 'a;

impl Evaluator {
    /// How many processors have run since the start.
    pub fn runs(&self) -> u64 {
        self.runs
    }

    /// The value of a processor. Everything that it needs is computed first, if it changed.
    pub fn value(&mut self, net: &Net, id: Id, flows: &Flows) -> Outcome {
        self.cache.retain(|id, _| net.node(*id).is_some());
        for id in order(net, id) {
            self.step(net, id, flows);
        }
        let none = || Err(NetError::Node(id).to_string());
        self.cache.get(&id).map_or_else(none, |c| c.outcome.clone())
    }

    /// The last outcome of a processor, if it has run.
    pub fn last(&self, id: Id) -> Option<&Outcome> {
        self.cache.get(&id).map(|c| &c.outcome)
    }

    fn step(&mut self, net: &Net, id: Id, flows: &Flows) {
        let Some(node) = net.node(id) else { return };
        let mut inputs = Vec::new();
        for i in node.kind.inputs() {
            for c in net.connections.iter() {
                if c.to == id && c.input == i.name {
                    let version = self.cache.get(&c.from).map_or(0, |c| c.version);
                    inputs.push((i.name, c.from, version));
                }
            }
        }
        // a flow may be new although no property changed
        let flow = (node.kind == Kind::Source).then(|| {
            let p = Reader { net, id };
            flows(p.whole("run"), &p.text("file")).map(Value::Grid)
        });
        if let Some(c) = self.cache.get(&id)
            && c.kind == node.kind
            && c.properties == node.properties
            && c.inputs == inputs
            && flow.as_ref().is_none_or(|f| same(f, &c.outcome))
        {
            return;
        }
        let outcome = flow.unwrap_or_else(|| self.compute(net, node, &inputs));
        self.runs += 1;
        self.version += 1;
        let cached = Cached {
            kind: node.kind,
            properties: node.properties.clone(),
            inputs,
            version: self.version,
            outcome,
        };
        self.cache.insert(id, cached);
    }

    fn compute(&self, net: &Net, node: &Node, inputs: &[(&'static str, Id, u64)]) -> Outcome {
        let mut values: HashMap<&str, Vec<&Value>> = HashMap::new();
        for (name, from, _) in inputs {
            match self.cache.get(from).map(|c| &c.outcome) {
                Some(Ok(v)) => values.entry(name).or_default().push(v),
                _ => return Err(format!("waits for processor {from}")),
            }
        }
        for i in node.kind.inputs() {
            if !i.optional && !values.contains_key(i.name) {
                return Err(format!("the input {:?} is not connected", i.name));
            }
        }
        let all = |name: &str| values.get(name).map_or(&[][..], |v| v);
        let scalars = |name: &str| -> Vec<&Arc<Scalar>> {
            let each = all(name).iter();
            each.filter_map(|v| match v {
                Value::Scalar(s) => Some(s),
                _ => None,
            })
            .collect()
        };
        let scalar = |name: &str| scalars(name).first().copied().ok_or("no field");
        let flow = || match all("flow").first() {
            Some(Value::Grid(g)) => Ok(g),
            _ => Err("no flow"),
        };
        let p = Reader { net, id: node.id };
        let field = |s: Scalar| Ok(Value::Scalar(Arc::new(s)));
        let table = |columns: &[&str], rows: Vec<Vec<f64>>| {
            let columns = columns.iter().map(|c| c.to_string()).collect();
            Ok(Value::Table(Arc::new(Table { columns, rows })))
        };
        match node.kind {
            Kind::Source => Err("no flow".into()),
            Kind::Quantity => field(p.quantity().of(flow()?)),
            Kind::Scale => {
                let s = scalar("field")?;
                let (a, b) = (p.number("factor") as f32, p.number("plus") as f32);
                field(Scalar::new(
                    s.points,
                    s.values.iter().map(|v| a * v + b).collect(),
                ))
            }
            Kind::Difference => {
                let d = analyse::difference(scalar("field")?, scalar("minus")?);
                field(d.map_err(|e| e.to_string())?)
            }
            Kind::Mean | Kind::Deviation => {
                let all: Vec<&Scalar> = scalars("fields").into_iter().map(|s| &**s).collect();
                let both = analyse::mean_and_deviation(&all).ok_or("no field")?;
                let [mean, deviation] = both.map_err(|e| e.to_string())?;
                field(if node.kind == Kind::Mean {
                    mean
                } else {
                    deviation
                })
            }
            Kind::Slice => {
                let s = scalar("field")?;
                let axis = p.axis();
                let last = s.points.size[axis].saturating_sub(1);
                let index = (p.number("place") * last as f64).round() as usize;
                let plane = Slice::new(s, axis, index).ok_or("no such plane")?;
                let mesh = Arc::new(plane.mesh(&s.points, axis, index));
                let (map, range) = p.colors(s);
                Ok(Value::Layer(Layer::Mesh(s.points, mesh, map, range)))
            }
            Kind::Isosurface => {
                let s = scalar("field")?;
                let color = scalar("colour").unwrap_or(s);
                if color.points.size != s.points.size {
                    return Err("the colour comes from another grid".into());
                }
                let level = p.number("level") as f32;
                let [low, high] = s.range;
                let level = if p.switch("relative") {
                    low + level * (high - low)
                } else {
                    level
                };
                let mesh = Arc::new(isosurface(s, level, color));
                let (map, range) = p.colors(color);
                Ok(Value::Layer(Layer::Mesh(s.points, mesh, map, range)))
            }
            Kind::Streamlines => {
                let g = flow()?;
                let speed;
                let color = match scalar("colour") {
                    Ok(s) => s,
                    Err(_) => {
                        speed = Arc::new(Quantity::Speed.of(g));
                        &speed
                    }
                };
                if color.points.size != g.points.size {
                    return Err("the colour comes from another grid".into());
                }
                let count = p.whole("count").max(1) as usize;
                let from: Vec<[f32; 3]> =
                    seeds(&g.points, p.axis(), p.number("place") as f32, count);
                let lines = Arc::new(streamlines(g, &from, color, Trace::default()));
                let (map, range) = p.colors(color);
                Ok(Value::Layer(Layer::Lines(g.points, lines, map, range)))
            }
            Kind::Volume => {
                let s = scalar("field")?;
                if s.points.is_flat() {
                    return Err("a plane flow has no volume".into());
                }
                let (map, range) = p.colors(s);
                let opacity = match net.get(node.id, "opacity") {
                    Some(Property::Points(v)) => v,
                    _ => Vec::new(),
                };
                Ok(Value::Layer(Layer::Volume {
                    field: s.clone(),
                    transfer: Transfer::new(map, &opacity),
                    range,
                    density: p.number("density") as f32,
                }))
            }
            Kind::Geometry => {
                let g = flow()?;
                let solid = |k| if g.solid(k) { 1.0 } else { 0.0 };
                let n = g.points.len();
                let solid = Scalar::new(g.points, (0..n).map(solid).collect());
                let grey = Scalar::new(g.points, vec![0.65; n]);
                let mesh = Arc::new(isosurface(&solid, 0.5, &grey));
                Ok(Value::Layer(Layer::Mesh(
                    g.points,
                    mesh,
                    Map::Grey,
                    [0.0, 1.0],
                )))
            }
            Kind::Profile => {
                let place = ["x", "y", "z"].map(|n| p.number(n) as f32);
                let rows = analyse::profile(scalar("field")?, p.axis(), place);
                table(
                    &["position, m", "value"],
                    rows.into_iter().map(Vec::from).collect(),
                )
            }
            Kind::Histogram => {
                let rows = analyse::histogram(scalar("field")?, p.whole("bins").max(1) as usize);
                table(
                    &["value", "points"],
                    rows.into_iter().map(Vec::from).collect(),
                )
            }
            Kind::Statistics => {
                let s = analyse::statistics(scalar("field")?).ok_or("everything is solid")?;
                let row = vec![s.points as f64, s.low, s.high, s.mean, s.deviation, s.rms];
                table(
                    &["points", "min", "max", "mean", "deviation", "rms"],
                    vec![row],
                )
            }
            Kind::View => {
                let layers = all("layers").iter().filter_map(|v| match v {
                    Value::Layer(l) => Some(l.clone()),
                    _ => None,
                });
                let layers: Vec<Layer> = layers.collect();
                let clouds = layers.iter().filter(|l| matches!(l, Layer::Volume { .. }));
                if clouds.count() > 1 {
                    return Err("a view can show one volume only".into());
                }
                Ok(Value::View(layers))
            }
            Kind::Plot => {
                let tables = all("tables").iter().filter_map(|v| match v {
                    Value::Table(t) => Some(t.clone()),
                    _ => None,
                });
                Ok(Value::Plot(tables.collect()))
            }
        }
    }
}

fn same(a: &Outcome, b: &Outcome) -> bool {
    match (a, b) {
        (Ok(Value::Grid(a)), Ok(Value::Grid(b))) => Arc::ptr_eq(a, b),
        (Err(a), Err(b)) => a == b,
        _ => false,
    }
}

/// What a processor needs, each after its own inputs.
fn order(net: &Net, id: Id) -> Vec<Id> {
    let all = net.sources_of(id);
    let mut done: Vec<Id> = Vec::with_capacity(all.len());
    while done.len() < all.len() {
        let before = done.len();
        for &id in &all {
            let ready = |c: &Connection| c.to != id || done.contains(&c.from);
            if !done.contains(&id) && net.connections.iter().all(ready) {
                done.push(id);
            }
        }
        if done.len() == before {
            break; // a circle; connect refuses them
        }
    }
    done
}

/// Reads the properties of a processor.
struct Reader<'a> {
    net: &'a Net,
    id: Id,
}

impl Reader<'_> {
    fn number(&self, name: &str) -> f64 {
        match self.net.get(self.id, name) {
            Some(Property::Number(v)) => v,
            _ => 0.0,
        }
    }
    fn whole(&self, name: &str) -> i64 {
        match self.net.get(self.id, name) {
            Some(Property::Whole(v)) => v,
            _ => 0,
        }
    }
    fn switch(&self, name: &str) -> bool {
        self.net.get(self.id, name) == Some(Property::Switch(true))
    }
    fn text(&self, name: &str) -> String {
        match self.net.get(self.id, name) {
            Some(Property::Text(v)) => v,
            _ => String::new(),
        }
    }
    fn axis(&self) -> usize {
        ["x", "y", "z"]
            .iter()
            .position(|a| *a == self.text("axis"))
            .unwrap_or(0)
    }
    fn quantity(&self) -> Quantity {
        let name = self.text("quantity");
        let known = |q: &Quantity| q.key() == name;
        Quantity::ALL.into_iter().find(known).unwrap_or_default()
    }
    /// Colours for a field. Without a choice quantities with a sign, and results with both signs, get a map with a middle.
    fn colors(&self, s: &Scalar) -> (Map, [f32; 2]) {
        let [low, high] = s.range;
        let signed = s.signed || (low < 0.0 && high > 0.0);
        let map = match self.text("map").as_str() {
            "viridis" => Map::Viridis,
            "inferno" => Map::Inferno,
            "cool_warm" => Map::CoolWarm,
            "grey" => Map::Grey,
            _ if signed => Map::CoolWarm,
            _ => Map::Viridis,
        };
        let range = if self.switch("fixed") {
            [self.number("from") as f32, self.number("to") as f32]
        } else {
            color_range(s.range, signed && map == Map::CoolWarm)
        };
        (map, range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::tests::grid;

    fn flow() -> Arc<Grid> {
        let inside = |[x, y, z]: [f64; 3]| x * x + y * y + z * z > 4.0;
        Arc::new(grid(
            [17, 13, 11],
            1.0,
            |[_, y, _]| [1.0 + 0.1 * y, 0.0, 0.0],
            move |r| if inside(r) { r[0] } else { f64::NAN },
        ))
    }

    fn view(e: &mut Evaluator, net: &Net, g: &Arc<Grid>) -> Vec<Layer> {
        let id = net.first(Kind::View).unwrap();
        match e.value(net, id, &|_, _| Ok(g.clone())) {
            Ok(Value::View(layers)) => layers,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn only_what_depends_on_a_change_runs_again() {
        let (mut net, mut e) = (Net::space(), Evaluator::default());
        let g = flow();
        assert_eq!(view(&mut e, &net, &g).len(), 1);
        assert_eq!(e.runs(), 4, "source, quantity, volume, view");
        view(&mut e, &net, &g);
        assert_eq!(e.runs(), 4);
        let id = |net: &Net, kind| net.first(kind).unwrap();
        let volume = id(&net, Kind::Volume);
        net.set(volume, "density", Property::Number(2.0)).unwrap();
        view(&mut e, &net, &g);
        assert_eq!(e.runs(), 6, "volume and view");
        // a processor that nobody looks at does not run
        let surface = id(&net, Kind::Isosurface);
        net.set(surface, "level", Property::Number(0.2)).unwrap();
        net.place(volume, [7.0, 7.0]);
        view(&mut e, &net, &g);
        assert_eq!(e.runs(), 6);
        net.connect(surface, id(&net, Kind::View), "layers")
            .unwrap();
        assert_eq!(view(&mut e, &net, &g).len(), 2);
        assert_eq!(e.runs(), 8);
        // a new picture changes everything
        view(&mut e, &net, &flow());
        assert_eq!(e.runs(), 13);
    }

    #[test]
    fn every_kind_computes() {
        let mut net = Net::default();
        let source = net.add(Kind::Source, [0.0; 2]);
        let q = net.add(Kind::Quantity, [0.0; 2]);
        net.connect(source, q, "flow").unwrap();
        let mut e = Evaluator::default();
        let g = flow();
        for kind in Kind::ALL {
            let id = net.add(kind, [0.0; 2]);
            for i in kind.inputs() {
                let from = match i.ty {
                    Type::Grid => source,
                    Type::Scalar => q,
                    Type::Layer => net.first(Kind::Slice).unwrap(),
                    Type::Table => net.first(Kind::Profile).unwrap(),
                    Type::Result => unreachable!(),
                };
                net.connect(from, id, i.name).unwrap();
            }
            let v = e.value(&net, id, &|_, _| Ok(g.clone()));
            let fits = matches!(
                (kind.output(), &v),
                (Type::Grid, Ok(Value::Grid(_)))
                    | (Type::Scalar, Ok(Value::Scalar(_)))
                    | (Type::Layer, Ok(Value::Layer(_)))
                    | (Type::Table, Ok(Value::Table(_)))
                    | (Type::Result, Ok(Value::View(_) | Value::Plot(_)))
            );
            assert!(fits, "{kind:?}: {:?}", v.err());
            for (name, form) in kind.properties() {
                assert_eq!(form.fit(form.default()), Some(form.default()), "{name}");
            }
        }
        let Some(Ok(Value::Layer(Layer::Mesh(_, walls, ..)))) =
            net.first(Kind::Geometry).and_then(|id| e.last(id))
        else {
            panic!("no walls")
        };
        assert!(walls.triangles() > 50);
        assert_eq!(Net::from_toml(&net.to_toml()).unwrap(), net);
    }

    #[test]
    fn errors_stay_where_they_are() {
        let (net, mut e) = (Net::space(), Evaluator::default());
        let id = |kind| net.first(kind).unwrap();
        let offline = |_: i64, _: &str| Err("no run yet".to_string());
        let end = e.value(&net, id(Kind::View), &offline);
        assert!(end.unwrap_err().contains("waits for"));
        let first = e.last(id(Kind::Source)).unwrap();
        assert_eq!(first.as_ref().unwrap_err(), "no run yet");
        // it recovers
        let g = flow();
        assert_eq!(view(&mut e, &net, &g).len(), 1);
        let mut lonely = Net::default();
        let v = lonely.add(Kind::View, [0.0; 2]);
        assert!(
            e.value(&lonely, v, &offline)
                .unwrap_err()
                .contains("not connected")
        );
        assert!(e.value(&lonely, 77, &offline).is_err());
    }

    #[test]
    fn wrong_connections_are_refused() {
        let mut net = Net::default();
        let [a, b] = [0; 2].map(|_| net.add(Kind::Scale, [0.0; 2]));
        let source = net.add(Kind::Source, [0.0; 2]);
        assert_eq!(net.connect(a, a, "field"), Err(NetError::Circle));
        net.connect(a, b, "field").unwrap();
        assert_eq!(net.connect(b, a, "field"), Err(NetError::Circle));
        assert!(matches!(
            net.connect(source, a, "field"),
            Err(NetError::Type(..))
        ));
        assert!(matches!(net.connect(a, b, "x"), Err(NetError::Input(..))));
        assert_eq!(net.connect(a, 9, "field"), Err(NetError::Node(9)));
        // one connection per input, many where many are allowed
        let q = net.add(Kind::Quantity, [0.0; 2]);
        net.connect(q, b, "field").unwrap();
        assert_eq!(net.connections().len(), 1);
        let mean = net.add(Kind::Mean, [0.0; 2]);
        for from in [a, q, a] {
            net.connect(from, mean, "fields").unwrap();
        }
        assert_eq!(net.connections().len(), 3);
        net.remove(q);
        assert_eq!(net.connections().len(), 1);
    }

    #[test]
    fn links_keep_properties_equal() {
        let mut net = Net::default();
        let ids = [0; 3].map(|_| net.add(Kind::Slice, [0.0; 2]));
        net.set(ids[0], "place", Property::Number(0.2)).unwrap();
        net.link((ids[0], "place"), (ids[1], "place")).unwrap();
        net.link((ids[1], "place"), (ids[2], "place")).unwrap();
        let place = |net: &Net, id| net.get(id, "place").unwrap();
        assert_eq!(place(&net, ids[2]), Property::Number(0.2));
        net.set(ids[2], "place", Property::Number(7.0)).unwrap();
        assert_eq!(place(&net, ids[0]), Property::Number(1.0), "with its limit");
        let link = net.links()[0].clone();
        net.unlink(&link);
        net.set(ids[2], "place", Property::Whole(0)).unwrap();
        assert_eq!(place(&net, ids[0]), Property::Number(1.0));
        assert_eq!(place(&net, ids[1]), Property::Number(0.0));
        assert!(net.link((ids[0], "place"), (ids[1], "axis")).is_err());
        assert!(net.set(ids[0], "axis", Property::Text("w".into())).is_err());
    }

    #[test]
    fn numbers_never_run_out() {
        let text = "version = 1\n[[node]]\nid = 1000000\nkind = \"plot\"\nat = [0.0, 0.0]\n";
        let mut net = Net::from_toml(text).unwrap();
        for k in 1..4 {
            assert_eq!(net.add(Kind::Plot, [0.0; 2]), k);
        }
        assert_eq!(Net::from_toml(&net.to_toml()).unwrap(), net);
    }

    #[test]
    fn files_are_checked() {
        let net = Net::space();
        let text = net.to_toml();
        assert_eq!(Net::from_toml(&text).unwrap(), net);
        for (from, to) in [
            ("version = 1", "version = 2"),
            ("kind = \"volume\"", "kind = \"rocket\""),
            ("input = \"field\"", "input = \"flow\""),
            ("id = 2", "id = 1"),
            ("id = 2", "id = 4294967295"),
            ("id = 2", "id = 1000001"),
        ] {
            assert!(text.contains(from), "{from}");
            assert!(Net::from_toml(&text.replacen(from, to, 1)).is_err(), "{to}");
        }
        assert!(Net::from_toml("").is_err());
    }

    #[test]
    fn runs_are_compared() {
        let mut net = Net::compare(&[4, 7]);
        let mut e = Evaluator::default();
        let (g, mut h) = (flow(), (*flow()).clone());
        h.pressure.iter_mut().for_each(|p| *p += 2.0);
        let h = Arc::new(h);
        let flows = |run: i64, _: &str| Ok(if run == 4 { g.clone() } else { h.clone() });
        // the link carries the quantity to the second run
        let first = net.first(Kind::Quantity).unwrap();
        net.set(first, "quantity", Property::Text("pressure".into()))
            .unwrap();
        let plot = net.first(Kind::Plot).unwrap();
        let Ok(Value::Plot(tables)) = e.value(&net, plot, &flows) else {
            panic!("{:?}", e.last(plot));
        };
        let t = &tables[0];
        let mean = t.columns.iter().position(|c| c == "mean").unwrap();
        assert!((t.rows[0][mean] + 2.0).abs() < 1e-6, "{t:?}");
        assert_eq!(Net::from_toml(&net.to_toml()).unwrap(), net);
    }
}
