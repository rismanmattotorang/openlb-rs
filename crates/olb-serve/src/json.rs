// SPDX-License-Identifier: GPL-3.0-or-later
//! The JSON that clients see. Written by hand, so that a change of an internal type does not
//! silently change the interface.

use olb_case::{Preflight, Progress, Report};
use serde_json::{Value, json};

/// Result of a check, with the cost of the run.
pub fn check(p: &Preflight) -> Value {
    json!({
        "lattice": p.lattice,
        "domain_m": p.domain.map(|l| l.si()),
        "cells": p.cells,
        "stored_cells": p.stored_cells,
        "fluid_cells": p.fluid_cells,
        "steps": p.steps,
        "cell_updates": p.stored_cells as f64 * p.steps as f64,
        "population_bytes": p.population_bytes,
        "output_bytes": p.output_bytes,
        "reynolds": p.reynolds,
        "mach": p.mach,
        "lattice_velocity": p.lattice_velocity,
        "relaxation_time": p.relaxation_time,
        "warnings": p.warnings,
    })
}

/// State of a running simulation. A residual that does not exist yet is `null`.
pub fn progress(p: &Progress) -> Value {
    json!({
        "step": p.step,
        "steps": p.steps,
        "average_rho": p.average_rho,
        "max_u": p.max_u,
        "residual": finite(p.residual),
        "drag": p.force.map(|f| f[0]),
        "lift": p.force.map(|f| f[1]),
    })
}

/// Result of a run. File names are relative to the directory of the run.
pub(crate) fn report(r: &Report) -> Value {
    let force = r.force.as_ref().map(|f| {
        json!({
            "drag": f.drag,
            "lift": f.lift,
            "max_drag": f.max_drag,
            "strouhal": f.oscillation.map(|o| o.frequency),
            "lift_range": f.oscillation.map(|o| [o.min, o.max]),
        })
    });
    let error = r
        .error
        .map(|e| json!({ "l1": e.l1, "l2": e.l2, "linf": e.linf, "samples": e.samples }));
    let files = r.files.iter().filter_map(|f| f.file_name()?.to_str());
    json!({
        "steps": r.steps,
        "converged": r.converged,
        "stopped": r.stopped,
        "residual": finite(r.residual),
        "viscosity_at_bound": r.viscosity_at_bound,
        "error": error,
        "force": force,
        "reattachment": r.reattachment,
        "particles": r.particles.as_ref().map(|p| json!({
            "count": p.count,
            "moving": p.moving,
            "deposited": p.deposited,
            "escaped": p.escaped,
        })),
        "bodies": r.bodies.iter().map(|b| json!({
            "position": b.position,
            "velocity": b.velocity,
            "spin": b.spin,
            "force": b.force,
            "torque": b.torque,
        })).collect::<Vec<_>>(),
        "fluids": r.fluids.as_ref().map(|f| json!({
            "share_at_start": f.share_at_start,
            "share": f.share,
        })),
        "wall_shear": r.wall_shear,
        "wall_shear_beside": r.wall_shear_beside,
        "seconds": r.elapsed.as_secs_f64(),
        "mlups": r.mlups,
        "files": files.collect::<Vec<_>>(),
    })
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// Read back what [`progress`] wrote.
pub(crate) fn history(v: &Value) -> Vec<Progress> {
    let read = |p: &Value| {
        Some(Progress {
            step: p["step"].as_u64()?,
            steps: p["steps"].as_u64()?,
            average_rho: p["average_rho"].as_f64()?,
            max_u: p["max_u"].as_f64()?,
            residual: p["residual"].as_f64().unwrap_or(f64::INFINITY),
            force: p["drag"]
                .as_f64()
                .zip(p["lift"].as_f64())
                .map(|(d, l)| [d, l]),
        })
    };
    let samples = v.as_array().map(Vec::as_slice).unwrap_or_default();
    samples.iter().filter_map(read).collect()
}
