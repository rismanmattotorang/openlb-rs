// SPDX-License-Identifier: GPL-3.0-or-later
//! Checks and builds of the graphical frontend, which is a workspace of its own.

use crate::gate::Steps;
use crate::sh::{Res, root, run};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn home() -> PathBuf {
    root().join("apps/gui")
}

fn cargo(args: &[&str]) -> Res {
    run(Command::new("cargo").args(args).current_dir(home()))
}

const WASM: &str = "wasm32-unknown-unknown";

/// Version of a package in the lock file.
fn locked(package: &str) -> Res<String> {
    let path = home().join("Cargo.lock");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let start = format!("name = \"{package}\"\nversion = \"");
    let version = text.split_once(&start).and_then(|(_, t)| t.split_once('"'));
    let version = version.map(|(v, _)| v.to_string());
    version.ok_or_else(|| format!("{package} is not in apps/gui/Cargo.lock"))
}

fn copy(from: &Path, to: &Path) -> Res {
    fs::copy(from, to).map_err(|e| format!("{}: {e}", from.display()))?;
    Ok(())
}

fn target() -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from);
    target.unwrap_or_else(|| home().join("target"))
}

fn make(dir: &Path) -> Res {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))
}

/// The macOS app with its icon and the cases, for this machine: it is not signed by a
/// developer that other machines know.
pub fn app() -> Res {
    if !cfg!(target_os = "macos") {
        return Err("the app can be built on macOS only".into());
    }
    cargo(&["build", "--release", "-p", "olb-gui"])?;
    let app = target().join("openlb-rs.app");
    let inside = app.join("Contents");
    if app.exists() {
        fs::remove_dir_all(&app).map_err(|e| format!("{}: {e}", app.display()))?;
    }
    make(&inside.join("MacOS"))?;
    make(&inside.join("Resources/cases"))?;
    copy(
        &target().join("release/olb-gui"),
        &inside.join("MacOS/olb-gui"),
    )?;
    for entry in fs::read_dir(root().join("cases")).map_err(|e| e.to_string())? {
        let from = entry.map_err(|e| e.to_string())?.path();
        if let (true, Some(name)) = (
            from.extension().is_some_and(|e| e == "toml"),
            from.file_name(),
        ) {
            copy(&from, &inside.join("Resources/cases").join(name))?;
        }
    }
    // every size that the Dock and the Finder ask for
    let icons = target().join("openlb-rs.iconset");
    make(&icons)?;
    for size in [16, 32, 128, 256, 512] {
        for (scale, end) in [(1, ""), (2, "@2x")] {
            let pixels = (size * scale).to_string();
            let to = icons.join(format!("icon_{size}x{size}{end}.png"));
            let mut sips = Command::new("sips");
            sips.args(["-z", &pixels, &pixels])
                .arg(home().join("brand/icon.png"));
            run(sips.arg("--out").arg(to).stdout(Stdio::null()))?;
        }
    }
    let mut iconutil = Command::new("iconutil");
    iconutil
        .args(["-c", "icns", "-o"])
        .arg(inside.join("Resources/openlb-rs.icns"));
    run(iconutil.arg(&icons))?;
    let version = locked("olb-gui")?;
    let list = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>openlb-rs</string>
<key>CFBundleDisplayName</key><string>openlb-rs</string>
<key>CFBundleIdentifier</key><string>id.gaussian.openlb-rs</string>
<key>CFBundleExecutable</key><string>olb-gui</string>
<key>CFBundleIconFile</key><string>openlb-rs</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>{version}</string>
<key>CFBundleVersion</key><string>{version}</string>
<key>LSApplicationCategoryType</key><string>public.app-category.graphics-design</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
"#
    );
    fs::write(inside.join("Info.plist"), list).map_err(|e| e.to_string())?;
    // macOS on Apple processors starts nothing without a signature; "-" is one without a name
    run(Command::new("codesign")
        .args(["--force", "--sign", "-"])
        .arg(&app))?;
    println!("{}", app.display());
    Ok(())
}

/// The page, ready for `olb serve --studio apps/gui/dist`.
pub fn web() -> Res {
    let args = [
        "build",
        "--lib",
        "-p",
        "olb-gui",
        "--profile",
        "web",
        "--target",
        WASM,
    ];
    cargo(&args)?;
    let version = locked("wasm-bindgen")?;
    // the tool must have the version of the library
    let tool = std::env::var("WASM_BINDGEN").unwrap_or("wasm-bindgen".into());
    let found = Command::new(&tool).arg("--version").output();
    let found = found.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    if found.as_deref().unwrap_or_default() != format!("wasm-bindgen {version}") {
        return Err(format!(
            "wasm-bindgen {version} is needed: cargo install wasm-bindgen-cli --version {version} --locked"
        ));
    }
    let dist = home().join("dist");
    fs::create_dir_all(&dist).map_err(|e| e.to_string())?;
    let wasm = target().join(WASM).join("web/olb_gui.wasm");
    let mut bind = Command::new(&tool);
    bind.args(["--target", "web", "--no-typescript", "--out-dir"]);
    run(bind.arg(&dist).arg(wasm))?;
    copy(&home().join("web/index.html"), &dist.join("index.html"))?;
    copy(
        &home().join("web/fonts/OFL.txt"),
        &dist.join("fonts-OFL.txt"),
    )?;
    copy(&home().join("brand/icon.svg"), &dist.join("icon.svg"))?;
    let size = fs::metadata(dist.join("olb_gui_bg.wasm")).map_err(|e| e.to_string())?;
    println!(
        "page: {:.1} MiB of WebAssembly",
        size.len() as f64 / 1048576.0
    );
    Ok(())
}

/// Every check of the frontend.
pub fn gate() -> Res {
    let mut steps = Steps::default();
    steps.run("format", &|| cargo(&["fmt", "--all", "--check"]));
    steps.run("clippy", &|| {
        cargo(&[
            "clippy",
            "--quiet",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ])
    });
    steps.run("tests", &|| cargo(&["test", "--quiet", "--workspace"]));
    steps.run("clippy for browsers", &|| {
        cargo(&[
            "clippy", "--quiet", "--lib", "-p", "olb-gui", "--target", WASM, "--", "-D", "warnings",
        ])
    });
    steps.run("page", &web);
    steps.run("page in a browser", &|| {
        run(Command::new("cargo")
            .args(["build", "--quiet", "--release", "-p", "olb-cli"])
            .current_dir(root()))?;
        run(Command::new("node").arg(home().join("web/test.mjs")))
    });
    steps.run("page in a browser without WebGPU", &|| {
        run(Command::new("node")
            .arg(home().join("web/test.mjs"))
            .env("NO_WEBGPU", "1"))
    });
    steps.end("")
}
