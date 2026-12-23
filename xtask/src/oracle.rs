// SPDX-License-Identifier: GPL-3.0-or-later
//! The numerical oracle: unmodified OpenLB plus the recorders in `oracle/`.

use crate::sh::{Res, capture, root, run};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

pub const COMMIT: &str = "11b5b76e8c756623efbb815f796849f0f734ab60";
const UPSTREAM: &str = "https://gitlab.com/openlb/release.git";

/// Flags that define "OpenLB SISD" for tolerance class T1 (SPECS.md, section 6).
///
/// `DISABLE_CSE` matters: without it OpenLB substitutes generated kernels whose
/// operation order differs from the headers.
const FLAGS: &[&str] = &[
    "-std=c++20",
    "-ffp-contract=off",
    "-DDISABLE_CSE",
    "-DPLATFORM_CPU_SISD",
    "-DDEFAULT_FLOATING_POINT_TYPE=double",
    "-DOLB_VERSION=\"oracle\"",
    "-w",
];

const SUPPORT: &[&str] = &[
    "src/communication/mpiManager.cpp",
    "src/communication/ompManager.cpp",
    "src/core/olbInit.cpp",
    "src/core/expr.cpp",
    "src/io/ostreamManager.cpp",
    "src/utilities/log/log.cpp",
    "external/tinyxml2/tinyxml2.cpp",
];

struct Program {
    name: &'static str,
    source: &'static str,
    /// Optimisation flags. `-march=native` implies the performance build.
    opt: &'static [&'static str],
    defines: &'static [&'static str],
}

const PROGRAMS: &[Program] = &[
    Program {
        name: "lockstep3",
        source: "lockstep.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=3"],
    },
    Program {
        name: "lockstep2",
        source: "lockstep.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=2"],
    },
    Program {
        name: "curved3",
        source: "lockstep.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=3", "-DORACLE_CURVED"],
    },
    Program {
        name: "curved2",
        source: "lockstep.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=2", "-DORACLE_CURVED"],
    },
    Program {
        name: "tables",
        source: "tables.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "normals",
        source: "normals.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "collide_d2q9",
        source: "collide.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DESCRIPTOR=D2Q9", "-DORACLE_NAME=\"d2q9\""],
    },
    Program {
        name: "collide_d3q15",
        source: "collide.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DESCRIPTOR=D3Q15", "-DORACLE_NAME=\"d3q15\""],
    },
    Program {
        name: "collide_d3q19",
        source: "collide.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DESCRIPTOR=D3Q19", "-DORACLE_NAME=\"d3q19\""],
    },
    Program {
        name: "collide_d3q27",
        source: "collide.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DESCRIPTOR=D3Q27", "-DORACLE_NAME=\"d3q27\""],
    },
    Program {
        name: "rheology",
        source: "rheology.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "thermal2",
        source: "thermal.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=2"],
    },
    Program {
        name: "thermal3",
        source: "thermal.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=3"],
    },
    Program {
        name: "phases2",
        source: "phases.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=2"],
    },
    Program {
        name: "phases3",
        source: "phases.cpp",
        opt: &["-O1"],
        defines: &["-DORACLE_DIM=3"],
    },
    Program {
        name: "particles",
        source: "particles.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "uq",
        source: "uq.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "refined",
        source: "refined.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "surface",
        source: "surface.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "porous",
        source: "porous.cpp",
        opt: &["-O1"],
        defines: &[],
    },
    Program {
        name: "bench_p1",
        source: "bench_p1.cpp",
        opt: &["-O3", "-march=native"],
        defines: &["-DORACLE_NAME=\"openlb-sisd\""],
    },
    Program {
        name: "bench_p1_simd",
        source: "bench_p1.cpp",
        opt: &["-O3", "-march=native"],
        defines: &["-DORACLE_NAME=\"openlb-simd\"", "-DPLATFORM_CPU_SIMD"],
    },
];

/// A checkout of the pinned commit: `$OPENLB_DIR`, `vendors/openlb`, or a shallow fetch.
pub fn source() -> Res<PathBuf> {
    if let Some(dir) = std::env::var_os("OPENLB_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let vendored = root().join("vendors/openlb");
    if vendored.join("src/olb.h").exists() {
        return Ok(vendored);
    }
    let dir = root().join("target/openlb");
    if !dir.join("src/olb.h").exists() {
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let git = |args: &[&str]| run(Command::new("git").arg("-C").arg(&dir).args(args));
        git(&["init", "-q"])?;
        git(&["fetch", "-q", "--depth", "1", UPSTREAM, COMMIT])?;
        git(&["checkout", "-q", "FETCH_HEAD"])?;
    }
    Ok(dir)
}

/// The OpenLB headers need GCC: Apple clang rejects `core/unitConverter.h`.
pub fn compiler() -> Res<String> {
    if let Ok(cxx) = std::env::var("ORACLE_CXX") {
        return Ok(cxx);
    }
    for cxx in ["g++-15", "g++-14", "g++-13", "g++"] {
        if let Ok(version) = capture(Command::new(cxx).arg("--version"))
            && !version.contains("clang")
        {
            return Ok(cxx.to_string());
        }
    }
    Err("no GCC found: install g++ 13 or later, or set ORACLE_CXX".into())
}

fn newer(target: &Path, sources: &[PathBuf]) -> bool {
    let time = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
    match time(target) {
        None => false,
        Some(t) => sources.iter().all(|s| time(s).is_some_and(|s| s <= t)),
    }
}

/// Run jobs on a few threads; the recorders need about 2 GB each to compile.
fn parallel(jobs: Vec<Command>) -> Res {
    let workers = std::thread::available_parallelism().map_or(2, |n| n.get().min(4));
    let queue = Mutex::new(VecDeque::from(jobs));
    let errors = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let job = queue.lock().ok().and_then(|mut q| q.pop_front());
                    let Some(mut job) = job else { break };
                    if let Err(e) = capture(&mut job)
                        && let Ok(mut list) = errors.lock()
                    {
                        list.push(e);
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().map_err(|e| e.to_string())?;
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

/// Build every recorder; returns the output directory.
pub fn build() -> Res<PathBuf> {
    build_some(|_| true)
}

/// Build `bench_p2` with OpenLB's own kernels, SIMD blocks and MPI.
pub fn build_parallel() -> Res<PathBuf> {
    let (src, cxx) = (source()?, compiler()?);
    // the zlib objects do not depend on MPI
    let out = build_some(|_| false)?;
    let exe = out.join("bench_p2");
    let input = root().join("oracle/bench_p2.cpp");
    if newer(&exe, &[input.clone(), root().join("oracle/common.h")]) {
        return Ok(exe);
    }
    eprintln!("oracle: compiling bench_p2 with mpicxx and {cxx}");
    let mut c = Command::new("mpicxx");
    // Open MPI and MPICH each have a variable for the compiler behind the wrapper
    c.env("OMPI_CXX", &cxx).env("MPICH_CXX", &cxx);
    let strict = |f: &&&str| !matches!(**f, "-DDISABLE_CSE" | "-ffp-contract=off");
    c.args(FLAGS.iter().filter(strict))
        .args(["-O3", "-march=native", "-DPLATFORM_CPU_SIMD"])
        .arg("-DPARALLEL_MODE_MPI")
        .arg(format!("-DOLB_UPSTREAM_COMMIT=\"{COMMIT}\""));
    for dir in ["src", "external/zlib", "external/tinyxml2"] {
        c.arg(format!("-I{}", src.join(dir).display()));
    }
    if cfg!(target_os = "macos") {
        c.arg(format!("-I{}", root().join("oracle/macos").display()));
    }
    c.arg(&input).args(SUPPORT.iter().map(|f| src.join(f)));
    let objects = fs::read_dir(&out).map_err(|e| e.to_string())?;
    let zlib = objects
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            name.starts_with("z_") && name.ends_with(".o")
        });
    c.args(zlib).arg("-o").arg(&exe);
    run(&mut c)?;
    Ok(exe)
}

fn build_some(wanted: impl Fn(&&Program) -> bool) -> Res<PathBuf> {
    let (src, cxx, out) = (source()?, compiler()?, root().join("target/oracle"));
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let includes: Vec<String> = ["src", "external/zlib", "external/tinyxml2"]
        .iter()
        .map(|d| format!("-I{}", src.join(d).display()))
        .collect();
    let mut includes = includes;
    if cfg!(target_os = "macos") {
        // CPU_SIMD includes a Linux header, see the stand-in there
        includes.push(format!("-I{}", root().join("oracle/macos").display()));
    }
    let common = root().join("oracle/common.h");
    let mut jobs = Vec::new();
    let mut support = Vec::new();

    for file in SUPPORT {
        let input = src.join(file);
        let object = out.join(format!("{}.o", file.replace(['/', '.'], "_")));
        if !newer(&object, std::slice::from_ref(&input)) {
            let mut c = Command::new(&cxx);
            c.args(FLAGS).arg("-O2").args(&includes);
            c.arg("-c").arg(&input).arg("-o").arg(&object);
            jobs.push(c);
        }
        support.push(object);
    }
    let zlib = src.join("external/zlib");
    let mut zfiles: Vec<PathBuf> = fs::read_dir(&zlib)
        .map_err(|e| format!("{}: {e}", zlib.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "c"))
        .collect();
    zfiles.sort();
    let cc = cxx.replace("g++", "gcc");
    for input in zfiles {
        let stem = input
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let object = out.join(format!("z_{stem}.o"));
        if !newer(&object, std::slice::from_ref(&input)) {
            let mut c = Command::new(&cc);
            c.args(["-O2", "-w", "-DHAVE_UNISTD_H", "-c"])
                .arg(&input)
                .arg("-o")
                .arg(&object);
            jobs.push(c);
        }
        support.push(object);
    }
    for p in PROGRAMS.iter().filter(&wanted) {
        let input = root().join("oracle").join(p.source);
        let object = out.join(format!("{}.o", p.name));
        if !newer(&object, &[input.clone(), common.clone()]) {
            let mut c = Command::new(&cxx);
            let performance = p.opt.contains(&"-march=native");
            let strict =
                |f: &&&str| !performance || !matches!(**f, "-DDISABLE_CSE" | "-ffp-contract=off");
            c.args(FLAGS.iter().filter(strict))
                .args(p.opt)
                .args(p.defines)
                .args(&includes);
            c.arg(format!("-DOLB_UPSTREAM_COMMIT=\"{COMMIT}\""));
            c.arg("-c").arg(&input).arg("-o").arg(&object);
            jobs.push(c);
        }
    }
    if !jobs.is_empty() {
        eprintln!("oracle: compiling {} files with {cxx}", jobs.len());
    }
    parallel(jobs)?;
    let mut links = Vec::new();
    for p in PROGRAMS.iter().filter(&wanted) {
        let object = out.join(format!("{}.o", p.name));
        let exe = out.join(p.name);
        let mut deps = support.clone();
        deps.push(object.clone());
        if !newer(&exe, &deps) {
            let mut c = Command::new(&cxx);
            c.arg(&object).args(&support).arg("-o").arg(&exe);
            links.push(c);
        }
    }
    parallel(links)?;
    Ok(out)
}

fn record_into(dir: &Path, filter: Option<&str>) -> Res {
    let wanted =
        |p: &&Program| !p.name.starts_with("bench") && filter.is_none_or(|f| p.name.contains(f));
    if !PROGRAMS.iter().any(|p| wanted(&p)) {
        return Err(format!("no recorder matches {:?}", filter.unwrap_or("")));
    }
    let bin = build_some(wanted)?;
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let jobs = PROGRAMS
        .iter()
        .filter(wanted)
        .map(|p| {
            let mut c = Command::new(bin.join(p.name));
            // OpenLB writes auxiliary files to ./tmp of the working directory
            c.arg(dir).current_dir(&bin);
            c
        })
        .collect();
    parallel(jobs)
}

pub fn record(filter: Option<&str>) -> Res {
    record_into(&root().join("tests/golden"), filter)
}

/// Files whose numbers come from the exponential function. Its last bit depends on the maths
/// library of the system, so they are compared to rounding (finding F43).
const ROUNDED: &str = "shan_chen_94";

/// Do two golden files hold the same numbers up to rounding? Hashes of whole fields are left
/// out; the fields themselves are in the file.
fn nearly(a: &str, b: &str) -> bool {
    // numbers are written as 16 digits; anything shorter is a count or a name
    let real = |w: &str| {
        let bits = u64::from_str_radix(w, 16).ok().filter(|_| w.len() == 16);
        bits.map(f64::from_bits)
    };
    let word = |(a, b): (&str, &str)| {
        a == b
            || matches!((real(a), real(b)),
                (Some(x), Some(y)) if (x - y).abs() <= 1e-12 * y.abs().max(1.0))
    };
    let line = |(a, b): (&str, &str)| {
        let (a, b): (Vec<_>, Vec<_>) = (a.split(' ').collect(), b.split(' ').collect());
        let hash = a[0] == "step" && b[0] == "step" && a.get(1) == b.get(1);
        hash || (a.len() == b.len() && a.into_iter().zip(b).all(word))
    };
    a.lines().count() == b.lines().count() && a.lines().zip(b.lines()).all(line)
}

/// Re-record and compare byte for byte. The compiler line is ignored so that a
/// different GCC version can confirm the same values.
pub fn verify() -> Res {
    let (fresh, kept) = (root().join("target/golden"), root().join("tests/golden"));
    if fresh.exists() {
        fs::remove_dir_all(&fresh).map_err(|e| e.to_string())?;
    }
    record_into(&fresh, None)?;
    let names = |dir: &Path| -> Res<Vec<String>> {
        let mut v: Vec<String> = fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.ends_with(".golden"))
            .collect();
        v.sort();
        Ok(v)
    };
    let (a, b) = (names(&fresh)?, names(&kept)?);
    if a != b {
        return Err(format!(
            "golden file sets differ: {} recorded, {} committed",
            a.len(),
            b.len()
        ));
    }
    let read = |p: PathBuf| -> Res<String> {
        let text = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Ok(text
            .lines()
            .filter(|l| !l.starts_with("compiler "))
            .collect::<Vec<_>>()
            .join("\n"))
    };
    let mut bad = Vec::new();
    for name in &a {
        let (new, old) = (read(fresh.join(name))?, read(kept.join(name))?);
        let same = if name.contains(ROUNDED) {
            nearly(&new, &old)
        } else {
            new == old
        };
        if !same {
            bad.push(name.clone());
        }
    }
    if bad.is_empty() {
        println!("oracle: {} golden files reproduced", a.len());
        Ok(())
    } else {
        Err(format!("golden files differ: {}", bad.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_is_no_difference_but_more_is() {
        let bits = |v: f64| format!("{:016x}", v.to_bits());
        let file =
            |hash: &str, v: f64| format!("size 1 2\nstep 3 {hash}\nf {} {}", bits(1.0), bits(v));
        let old = file("00ff", 5.5);
        assert!(nearly(&file("00aa", 5.5 + 1e-14), &old));
        assert!(!nearly(&file("00ff", 5.5 + 1e-9), &old));
        assert!(!nearly(&old.replace("step 3", "step 4"), &old));
        assert!(!nearly("size 1 2", &old));
    }
}
