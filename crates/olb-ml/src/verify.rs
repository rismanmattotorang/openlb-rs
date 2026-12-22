// SPDX-License-Identifier: GPL-3.0-or-later
//! The solver as the judge of a prediction.

use crate::{ModelError, Prediction};
use olb_case::{Case, Flow, Frame, Observer, Options, Report};
use std::sync::Arc;

/// What the solver says about a prediction.
#[derive(Clone, Debug)]
pub struct Verified {
    /// Distance of the predicted velocity from the one of the solver, relative to the latter
    /// (L2). It says little if the run ended before it was steady (`report.converged`), since
    /// the run began at the prediction.
    pub error: f64,
    /// The flow at the end of the run.
    pub flow: Flow,
    /// The run. `report.start` says whether it started from the prediction.
    pub report: Report,
}

struct Last(Option<Frame>);
impl Observer for Last {
    fn frame_cells(&self) -> usize {
        usize::MAX
    }
    fn frame(&mut self, f: Frame) {
        self.0 = Some(f);
    }
}

/// Run a case to its end, from rest or from a flow, and return the flow of all cells.
pub fn solve(
    case: &Case,
    start: Option<Flow>,
    options: Options,
) -> Result<(Flow, Report), ModelError> {
    let options = Options {
        start: start.map(Arc::new),
        ..options
    };
    let mut last = Last(None);
    let report = case.observe(&options, &mut last)?;
    let Some(f) = last.0 else {
        return crate::invalid("the run gave no picture");
    };
    let [nx, ny, nz] = f.size;
    let mut flow = Flow {
        velocity: Vec::with_capacity(f.velocity.len()),
        pressure: Vec::with_capacity(f.velocity.len()),
    };
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let k = (z * ny + y) * nx + x;
                flow.velocity.push(f.velocity[k].map(f64::from));
                // walls have none
                let p = f64::from(f.pressure[k]);
                flow.pressure.push(if p.is_finite() { p } else { 0.0 });
            }
        }
    }
    Ok((flow, report))
}

/// Start a case from a prediction, run it to its end and compare. For a steady flow, the run
/// ends where one from rest would end, usually sooner.
pub fn verify(
    case: &Case,
    prediction: &Prediction,
    options: Options,
) -> Result<Verified, ModelError> {
    let (flow, report) = solve(case, Some(prediction.flow.clone()), options)?;
    let (mut off, mut all) = (0.0, 0.0);
    // walls and moving walls are not predicted but given: the solver shows them as zero
    for (a, b) in prediction.flow.velocity.iter().zip(&flow.velocity) {
        for (a, b) in a.iter().zip(b) {
            off += (a - b).powi(2);
            all += b * b;
        }
    }
    Ok(Verified {
        error: (off / all.max(f64::MIN_POSITIVE)).sqrt(),
        flow,
        report,
    })
}
