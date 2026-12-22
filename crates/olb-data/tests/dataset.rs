// SPDX-License-Identifier: GPL-3.0-or-later
//! M1: a data set can be made again from its manifest, bit by bit.
use olb_data::{DataError, Manifest, Recipe, Split, parameter, with_parameters};
use std::path::PathBuf;

const CAVITY: &str = include_str!("../../../cases/cavity2d.toml");
const RECIPE: &str = r#"
name = "cavity"
case = "cavity.toml"
samples = 5
seed = 7
test = 0.2
[vary]
"physics.viscosity" = { from = 0.01, to = 0.04, scale = "log" }
"opening.0.velocity.0" = { from = 0.8, to = 1.0 }
"#;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("olb-data-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn small() -> String {
    CAVITY
        .replace("reference = \"ghia_re100\"", "")
        .replace("resolution = 128", "resolution = 16")
        .replace("max_time = 60.0", "max_time = 2.0")
}

fn plan() -> Manifest {
    toml::from_str::<Recipe>(RECIPE)
        .unwrap()
        .plan(small())
        .unwrap()
}

#[test]
fn a_set_can_be_made_again() {
    let dir = Dir::new("again");
    let mut told = 0;
    let set = dir.0.join("set");
    let made = plan().generate(&set, &mut |k, _| told += k + 1).unwrap();
    assert_eq!(told, 15);
    let m = Manifest::open(&set).unwrap();
    assert_eq!(m, made);
    m.verify(&set).unwrap();
    m.reproduce(3, &dir.0.join("scratch")).unwrap();

    // four entries of two components and a third that is zero, on 17 x 17 nodes
    let u = m.array(&set, 0, "velocity").unwrap();
    assert_eq!((u.len(), u.shape()), (4, &[17, 17, 1, 3][..]));
    let lid = m.samples[0].parameters["opening.0.velocity.0"];
    let last = u.read(3).unwrap();
    assert!((last[3 * (8 * 17 + 16)] - lid).abs() < 1e-3 * lid);
    assert_eq!(m.array(&set, 0, "time").unwrap().read(1).unwrap().len(), 1);
    assert!(u.read(4).is_err());

    // a changed byte shows, and another case does not give the same files
    let name = m.samples[1]
        .files
        .keys()
        .find(|f| f.contains("velocity/c"))
        .unwrap();
    let path = set.join("1").join(name);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(matches!(m.verify(&set), Err(DataError::Changed(_))));
    let mut other = m.clone();
    *other.samples[3]
        .parameters
        .get_mut("physics.viscosity")
        .unwrap() *= 1.0 + 1e-6;
    assert!(other.reproduce(3, &dir.0.join("other")).is_err());
    assert!(plan().generate(&set, &mut |_, _| {}).is_err());
}

#[test]
fn samples_cover_the_ranges() {
    let m = plan();
    assert_eq!(m, plan());
    let tests = m.samples.iter().filter(|s| s.split == Split::Test).count();
    assert_eq!(tests, 1);
    // one sample in every fifth of the range
    let part =
        |s: &olb_data::Sample| ((s.parameters["physics.viscosity"] / 0.01).log(4.0) * 5.0) as usize;
    let mut parts: Vec<usize> = m.samples.iter().map(part).collect();
    parts.sort();
    assert_eq!(parts, [0, 1, 2, 3, 4]);
}

#[test]
fn values_in_case_files() {
    assert_eq!(parameter(CAVITY, "physics.viscosity").unwrap(), 0.01);
    let set = |path: &str, v| with_parameters(CAVITY, &[(path.to_string(), v)].into());
    let text = set("numerics.resolution", 31.7).unwrap();
    assert_eq!(parameter(&text, "numerics.resolution").unwrap(), 31.7);
    // cells are whole, and the manifest says so; a velocity that is written as 1 is not
    let whole = small().replace("[1.0, 0.0, 0.0]", "[1, 0, 0]");
    assert!(whole.contains("[1, 0, 0]"));
    let r = RECIPE.replace(
        "physics.viscosity\" = { from = 0.01, to = 0.04, scale = \"log\" }",
        "numerics.resolution\" = { from = 16, to = 40 }",
    );
    let m = toml::from_str::<Recipe>(&r).unwrap().plan(whole).unwrap();
    for (k, s) in m.samples.iter().enumerate() {
        let text = m.case_text(k).unwrap();
        for (path, &v) in &s.parameters {
            assert_eq!(parameter(&text, path).unwrap(), v);
        }
        assert_eq!(s.parameters["numerics.resolution"].fract(), 0.0);
        assert_ne!(s.parameters["opening.0.velocity.0"].fract(), 0.0);
    }
    for bad in [
        "physics",
        "physics.colour",
        "opening.7.velocity.0",
        "name",
        "",
    ] {
        assert!(set(bad, 1.0).is_err(), "{bad}");
    }
    let recipe = |from: &str, to: &str| {
        let r: Recipe = toml::from_str(&RECIPE.replace(from, to)).unwrap();
        r.plan(small())
    };
    assert!(recipe("from = 0.01", "from = 0.0").is_err());
    assert!(recipe("samples = 5", "samples = 0").is_err());
    assert!(recipe("test = 0.2", "max_gib = 1e-6").is_err());
    // a value that the check refuses is found before anything runs
    assert!(matches!(
        recipe("to = 1.0 }", "to = 50.0 }"),
        Err(DataError::Case(..))
    ));
}

/// Data sets come from anywhere: a manifest cannot point outside, and broken files give an
/// error.
#[test]
fn a_foreign_set_is_data() {
    let dir = Dir::new("foreign");
    let set = dir.0.join("set");
    let mut plan = plan();
    plan.samples.truncate(1);
    let m = plan.generate(&set, &mut |_, _| {}).unwrap();
    for files in [
        vec![],
        vec![("/dev/zero", "00")],
        vec![("../manifest.json", "00")],
    ] {
        let mut other = m.clone();
        let files = files.iter().map(|(a, b)| (a.to_string(), b.to_string()));
        other.samples[0].files = files.collect();
        assert!(other.verify(&set).is_err());
    }
    let extra = set.join("0/extra");
    std::fs::write(&extra, "x").unwrap();
    assert!(m.verify(&set).is_err());
    std::fs::remove_file(&extra).unwrap();
    m.verify(&set).unwrap();

    let mut other = m.clone();
    other.samples[0].parameters.clear();
    let text = serde_json::to_string(&other).unwrap();
    std::fs::write(set.join("manifest.json"), text).unwrap();
    assert!(Manifest::open(&set).is_err());

    // metadata that claims more than there is
    let name = m.samples[0]
        .files
        .keys()
        .find(|n| n.ends_with("velocity/zarr.json"))
        .unwrap();
    let path = set.join("0").join(name);
    let text = std::fs::read_to_string(&path).unwrap();
    let mut meta: serde_json::Value = serde_json::from_str(&text).unwrap();
    meta["shape"][1] = (1u64 << 50).into();
    std::fs::write(&path, meta.to_string()).unwrap();
    let u = m.array(&set, 0, "velocity").unwrap();
    assert!(u.read(0).is_err());

    for case in ["/etc/hosts", "../case.toml"] {
        let recipe = dir.0.join("recipe.toml");
        std::fs::write(&recipe, RECIPE.replace("cavity.toml", case)).unwrap();
        assert!(matches!(
            Recipe::from_file(&recipe),
            Err(DataError::Invalid(_))
        ));
    }
}
