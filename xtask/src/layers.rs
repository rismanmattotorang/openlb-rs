// SPDX-License-Identifier: GPL-3.0-or-later
//! The rules that keep the workspace layered (SPECS.md, section 4.1) and memory safe.

use crate::sh::{Res, root};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Layer of every crate that exists or is planned.
const LAYERS: &[(u8, &[&str])] = &[
    (
        0,
        &[
            "olb-core",
            "olb-descriptor",
            "olb-vmem",
            "olb-field",
            "olb-cell",
            "olb-dynamics",
        ],
    ),
    (
        1,
        &[
            "olb-lattice",
            "olb-comm",
            "olb-codegen",
            "olb-kernels",
            "olb-platform-cpu",
            "olb-platform-simd",
            "olb-platform-wgpu",
            "olb-platform-cuda",
            "olb-platform-ffi",
        ],
    ),
    (
        2,
        &[
            "olb-case",
            "olb-geometry",
            "olb-boundary",
            "olb-couplings",
            "olb-particles",
            "olb-functors",
            "olb-io",
        ],
    ),
    (3, &["olb-bio", "olb-cosmo"]),
    (4, &["olb-ml", "olb-data", "olb-ad", "olb-opt", "olb-uq"]),
    (5, &["olb-serve", "olb-agent", "olb-cli"]),
    (6, &["olb-tui", "olb-view", "olb-render", "olb-gui"]),
];

/// Test support: allowed everywhere, but only as a dev-dependency.
const TEST_ONLY: &str = "olb-testkit";

/// The only crates that may contain `unsafe`.
const UNSAFE: [&str; 4] = [
    "olb-vmem",
    "olb-platform-simd",
    "olb-platform-cuda",
    "olb-platform-ffi",
];

const HEADER: &str = "// SPDX-License-Identifier: GPL-3.0-or-later";

pub fn check() -> Res {
    let mut crates = read_crates(&root().join("crates"))?;
    // a workspace of its own, with the same rules
    crates.extend(read_crates(&root().join("apps/gui/crates"))?);
    let mut errors = Vec::new();
    for (name, c) in &crates {
        errors.extend(check_dependencies(name, &c.dependencies));
        errors.extend(
            c.sources
                .iter()
                .flat_map(|(path, text)| check_source(name, path, text)),
        );
    }
    if errors.is_empty() {
        println!("layers: {} crates in order", crates.len());
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

struct Crate {
    dependencies: Vec<String>,
    sources: Vec<(String, String)>,
}

fn read_crates(dir: &Path) -> Res<BTreeMap<String, Crate>> {
    let mut crates = BTreeMap::new();
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for path in entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("Cargo.toml").exists())
    {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let manifest = path.join("Cargo.toml");
        let text =
            fs::read_to_string(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
        let mut sources = Vec::new();
        read_sources(&path, &mut sources)?;
        crates.insert(
            name,
            Crate {
                dependencies: dependencies(&text),
                sources,
            },
        );
    }
    Ok(crates)
}

fn read_sources(dir: &Path, out: &mut Vec<(String, String)>) -> Res {
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for path in entries.flatten().map(|e| e.path()) {
        if path.is_dir() {
            read_sources(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            out.push((path.display().to_string(), text));
        }
    }
    Ok(())
}

/// Workspace crates in `[dependencies]` and `[build-dependencies]`.
fn dependencies(manifest: &str) -> Vec<String> {
    let mut section = "";
    let mut found = Vec::new();
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            section = line;
        } else if matches!(section, "[dependencies]" | "[build-dependencies]")
            && line.starts_with("olb-")
        {
            let end = line.find([' ', '=', '.']).unwrap_or(line.len());
            found.push(line[..end].to_string());
        }
    }
    found
}

fn layer(name: &str) -> Option<u8> {
    LAYERS
        .iter()
        .find(|(_, names)| names.contains(&name))
        .map(|(l, _)| *l)
}

fn check_dependencies(name: &str, dependencies: &[String]) -> Vec<String> {
    if name == TEST_ONLY {
        return Vec::new();
    }
    let Some(own) = layer(name) else {
        return vec![format!(
            "{name}: no layer assigned; add it to SPECS.md section 4.1 and xtask/src/layers.rs"
        )];
    };
    dependencies
        .iter()
        .filter_map(|d| match layer(d) {
            _ if d == TEST_ONLY => Some(format!("{name}: {d} may only be a dev-dependency")),
            None => Some(format!("{name}: unknown dependency {d}")),
            Some(l) if l > own => Some(format!("{name} (layer {own}) depends on {d} (layer {l})")),
            _ => None,
        })
        .collect()
}

fn check_source(name: &str, path: &str, text: &str) -> Vec<String> {
    let mut errors = Vec::new();
    if !text.starts_with(HEADER) {
        errors.push(format!("{path}: missing licence header"));
    }
    let is_root = path.ends_with("src/lib.rs") || path.ends_with("src/main.rs");
    if is_root && !UNSAFE.contains(&name) && !text.contains("#![forbid(unsafe_code)]") {
        errors.push(format!("{path}: missing #![forbid(unsafe_code)]"));
    }
    if UNSAFE.contains(&name) {
        let lines: Vec<&str> = text.lines().collect();
        for (k, line) in lines.iter().enumerate() {
            let block = line.contains("unsafe {") || line.contains("unsafe impl");
            // the comment block directly above must state the invariant
            let explained = || {
                let above = lines[..k]
                    .iter()
                    .rev()
                    .take_while(|l| l.trim_start().starts_with("//"));
                line.contains("// SAFETY:") || above.into_iter().any(|l| l.contains("// SAFETY:"))
            };
            if block && !explained() {
                errors.push(format!("{path}:{}: unsafe without // SAFETY:", k + 1));
            }
        }
    }
    errors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upward_dependencies_are_refused() {
        let deps = |d: &str| vec![d.to_string()];
        assert!(check_dependencies("olb-geometry", &deps("olb-lattice")).is_empty());
        assert!(check_dependencies("olb-geometry", &deps("olb-case")).is_empty());
        assert_eq!(
            check_dependencies("olb-core", &deps("olb-lattice")).len(),
            1
        );
        assert_eq!(
            check_dependencies("olb-case", &deps("olb-testkit")).len(),
            1
        );
        assert_eq!(check_dependencies("olb-new", &[]).len(), 1);
    }

    #[test]
    fn only_real_dependencies_are_read() {
        let m = "[dependencies]\nolb-core = { path = \"x\" }\nserde = \"1\"\n[dev-dependencies]\nolb-testkit = \"1\"\n";
        assert_eq!(dependencies(m), ["olb-core"]);
    }

    #[test]
    fn unsafe_needs_a_reason() {
        let bad = format!("{HEADER}\nfn f() {{\n    unsafe {{ g() }}\n}}\n");
        assert_eq!(check_source("olb-vmem", "a.rs", &bad).len(), 1);
        let good = bad.replace(
            "    unsafe",
            "    // SAFETY: g has no preconditions\n    unsafe",
        );
        assert!(check_source("olb-vmem", "a.rs", &good).is_empty());
        assert_eq!(check_source("olb-core", "src/lib.rs", HEADER).len(), 1);
    }
}
