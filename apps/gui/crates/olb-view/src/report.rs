// SPDX-License-Identifier: GPL-3.0-or-later
//! A run as one HTML file: case, cost, result, checksums and pictures, to print or to file.

use crate::protocol::Run;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use std::fmt::Write;

/// A picture for a report.
#[derive(Clone, Debug)]
pub struct Figure {
    /// What it shows.
    pub title: String,
    /// The picture as PNG.
    pub png: Vec<u8>,
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}

fn table(out: &mut String, title: &str, rows: &[(String, String)]) {
    if rows.is_empty() {
        return;
    }
    let _ = write!(out, "<h2>{}</h2>\n<table>\n", escape(title));
    for (name, value) in rows {
        let (name, value) = (escape(name), escape(value));
        let _ = writeln!(out, "<tr><th>{name}</th><td>{value}</td></tr>");
    }
    out.push_str("</table>\n");
}

/// The report. All numbers are those of the server, with all their digits.
pub fn html(run: &Run, case: &str, figures: &[Figure]) -> String {
    let row = |name: &str, value: String| (name.to_string(), value);
    let c = &run.check;
    let mut out = String::new();
    let title = format!("Run {}: {}", run.id, run.name);
    let _ = write!(
        out,
        "<!doctype html>\n<html lang=\"en\">\n<meta charset=\"utf-8\">\n<title>{0}</title>\n\
         <style>body{{font:15px/1.5 sans-serif;max-width:60em;margin:2em auto;padding:0 1em}}\
         th{{text-align:left;font-weight:normal;color:#555;padding-right:2em}}\
         td{{overflow-wrap:anywhere}}img{{max-width:100%}}\
         pre{{background:#f4f4f4;padding:1em;overflow:auto}}</style>\n<h1>{0}</h1>\n",
        escape(&title)
    );
    let mut state = vec![row("State", run.status.name().into())];
    state.extend(run.error.clone().map(|e| row("Error", e)));
    state.extend(run.parent.map(|p| row("Continues run", p.to_string())));
    state.extend(
        run.resolution
            .map(|n| row("Resolution instead of the one in the case", n.to_string())),
    );
    if let Some(r) = &run.report {
        state.push(row("Steps", r.steps.to_string()));
        state.push(row(
            "Converged",
            if r.converged { "yes" } else { "no" }.into(),
        ));
        state.push(row("Time, s", r.seconds.to_string()));
        state.push(row("Million cell updates per second", r.mlups.to_string()));
        state.extend(r.error.map(|e| row("Relative error, L2", e.l2.to_string())));
        if let Some(f) = &r.force {
            state.push(row("Drag coefficient", f.drag.to_string()));
            state.push(row("Lift coefficient", f.lift.to_string()));
            state.extend(f.strouhal.map(|s| row("Strouhal number", s.to_string())));
        }
        state.extend(
            r.reattachment
                .map(|v| row("Reattachment, step heights", v.to_string())),
        );
    }
    table(&mut out, "Result", &state);
    for f in figures {
        let (title, data) = (escape(&f.title), STANDARD.encode(&f.png));
        let _ = writeln!(
            out,
            "<figure><img alt=\"{title}\" src=\"data:image/png;base64,{data}\">\
             <figcaption>{title}</figcaption></figure>"
        );
    }
    let domain = c.domain_m.map(|v| v.to_string()).join(" × ");
    table(
        &mut out,
        "Discretisation",
        &[
            row("Lattice", c.lattice.clone()),
            row("Domain, m", domain),
            row("Cells", c.cells.to_string()),
            row("Fluid cells", c.fluid_cells.to_string()),
            row("Reynolds number", c.reynolds.to_string()),
            row("Mach number", c.mach.to_string()),
            row("Lattice velocity", c.lattice_velocity.to_string()),
            row("Relaxation time", c.relaxation_time.to_string()),
        ],
    );
    let warnings = c.warnings.iter().enumerate();
    let warnings: Vec<_> = warnings
        .map(|(k, w)| row(&(k + 1).to_string(), w.clone()))
        .collect();
    table(&mut out, "Warnings of the check", &warnings);
    if let Some(p) = &run.provenance {
        let mut rows = vec![row("Version of openlb-rs", p.version.clone())];
        rows.extend(
            p.files
                .iter()
                .map(|(f, sum)| row(f, format!("SHA-256 {sum}"))),
        );
        if let Some(same) = p.identical {
            let text = if same { "yes, bit by bit" } else { "no" };
            rows.push(row("Repeats its original", text.into()));
        }
        table(&mut out, "Provenance", &rows);
    }
    let _ = write!(out, "<h2>Case</h2>\n<pre>{}</pre>\n</html>\n", escape(case));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_holds_everything_and_no_markup_of_others() {
        let text = r#"{"id":3,"name":"<b>x</b>","parent":2,"resolution":null,"status":"finished",
            "error":null,"check":{"lattice":"D2Q9","domain_m":[1.0,1.0,0.0],"cells":100,
            "fluid_cells":81,"steps":50,"cell_updates":5000.0,"population_bytes":7200.0,
            "reynolds":100.0,"mach":0.1,"lattice_velocity":0.05,"relaxation_time":0.6,
            "warnings":["w <1>"]},"progress":null,"report":{"steps":50,"converged":true,
            "error":{"l2":0.0123456789},"force":null,"reattachment":null,"seconds":1.5,
            "mlups":2.0,"files":["x.vti"]},"provenance":{"version":"0.1.0",
            "files":{"x.vti":"abc123"},"identical":true}}"#;
        let run: Run = serde_json::from_str(text).unwrap();
        let png = b"\x89PNG".to_vec();
        let figure = Figure {
            title: "speed".into(),
            png,
        };
        let r = html(&run, "name = \"<script>\"", &[figure]);
        for part in [
            "0.0123456789",
            "abc123",
            "&lt;b&gt;x",
            "&lt;script&gt;",
            "iVBORw",
            "w &lt;1&gt;",
        ] {
            assert!(r.contains(part), "{part}");
        }
        assert!(!r.contains("<script>") && !r.contains("<b>"));
    }
}
