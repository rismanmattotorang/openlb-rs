// SPDX-License-Identifier: GPL-3.0-or-later
//! Reverse mode: a simulation, and the same simulation backwards.
//!
//! A step is `stream ∘ collide`. Its transposed derivative is `collideᵀ ∘ streamᵀ`:
//! streaming backwards is streaming along the opposite directions, and the collision is
//! traced once into a program whose statements are then transposed one by one. Every
//! collision model that can be traced can therefore be differentiated as it is.
//!
//! Upstream: discreteDualDynamics.h in src/optimization/dynamics @ 11b5b76e is the
//! counterpart; it holds adjoint collisions written by hand.

use crate::schedule::reverse;
use olb_cell::{LocalCell, Params};
use olb_core::reduce::pairwise_sum;
use olb_core::trace::{Expr, Op, Program, trace};
use olb_descriptor::NavierStokes;
use olb_dynamics::equilibrium::second_order_all;
use olb_dynamics::{Bulk, Collision};
use rayon::prelude::*;
use std::marker::PhantomData;

/// What a cell does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Collides.
    Fluid,
    /// Full-way bounce-back.
    Wall,
}

/// Why a problem cannot be set up.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum AdjointError {
    /// The model needs more than the cell itself.
    #[error("{0} depends on the average density and cannot be differentiated cell by cell")]
    Model(&'static str),
    /// The grid does not fit the lattice or the list of cells.
    #[error("a grid of {0:?} cells does not fit")]
    Grid([usize; 3]),
    /// A list has the wrong length.
    #[error("{0}: one entry per cell expected")]
    Length(&'static str),
}

/// What acts on the fluid. The gradient refers to all of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Controls {
    /// Relaxation frequency, magic parameter and Smagorinsky constant.
    pub parameters: [f64; 3],
    /// Body force of every cell, or empty.
    pub force: Vec<[f64; 3]>,
}

/// Derivative of the cost.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// With respect to [`Controls::parameters`].
    pub parameters: [f64; 3],
    /// With respect to [`Controls::force`]; empty if that is.
    pub force: Vec<[f64; 3]>,
    /// With respect to the populations at the start.
    pub initial: Vec<f64>,
}

/// Cost, gradient and the final state.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// Sum of the cost over all steps.
    pub cost: f64,
    /// Its derivative.
    pub gradient: Gradient,
    /// Populations at the end.
    pub end: Vec<f64>,
}

/// The number to minimise: a sum over the states after every step.
pub trait Cost {
    /// Contribution of the state after `steps` steps. If asked, add its derivative with
    /// respect to the populations.
    fn of(&self, steps: u64, state: &[f64], gradient: Option<&mut [f64]>) -> f64;
}
impl<F: Fn(u64, &[f64], Option<&mut [f64]>) -> f64> Cost for F {
    fn of(&self, steps: u64, state: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        self(steps, state, gradient)
    }
}

/// A box of cells with one collision model. A state is the list of all populations, cell
/// after cell as `SuperLattice::gather_populations` returns them.
pub struct Adjoint<K, D> {
    size: [usize; 3],
    periodic: [bool; 3],
    kinds: Vec<Kind>,
    program: Program,
    memory: u64,
    _model: PhantomData<(K, D)>,
}

impl<K: Collision<f64> + Collision<Expr>, D: NavierStokes> Adjoint<K, D> {
    /// Set up a box. Populations that would come from outside of it are zero, as in a
    /// lattice, so its rim should be walls or periodic. The way back stores at most `memory`
    /// states at a time.
    pub fn new(
        model: K,
        size: [usize; 3],
        periodic: [bool; 3],
        kinds: Vec<Kind>,
        memory: u64,
    ) -> Result<Self, AdjointError> {
        let _ = model;
        if <K as Collision<f64>>::AVERAGE_RHO {
            return Err(AdjointError::Model(<K as Collision<f64>>::NAME));
        }
        let cells = size.iter().product::<usize>();
        if cells == 0 || cells > i32::MAX as usize || (D::D == 2 && size[2] != 1) {
            return Err(AdjointError::Grid(size));
        }
        if kinds.len() != cells {
            return Err(AdjointError::Length("kinds"));
        }
        let program = trace(D::Q + 6, |x| {
            let mut cell = LocalCell::<Expr, D>::new(D::pops(|i| x[i]));
            cell.force = [x[D::Q], x[D::Q + 1], x[D::Q + 2]];
            let mut p = Params::new(x[D::Q + 3]);
            p.magic = x[D::Q + 4];
            p.smagorinsky = x[D::Q + 5];
            <K as Collision<Expr>>::collide::<D, _, _>(Bulk, &mut cell, &mut p);
            cell.pops.as_ref().to_vec()
        });
        Ok(Self {
            size,
            periodic,
            kinds,
            program,
            memory,
            _model: PhantomData,
        })
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.kinds.len()
    }

    /// The state in which every cell has the equilibrium of a density and a velocity.
    pub fn equilibrium(&self, f: impl Fn([usize; 3]) -> (f64, [f64; 3])) -> Vec<f64> {
        let mut state = Vec::with_capacity(self.cells() * D::Q);
        for cell in 0..self.cells() {
            let (rho, u) = f(self.position(cell));
            state.extend_from_slice(second_order_all::<f64, D>(rho, &u).as_ref());
        }
        state
    }

    fn position(&self, cell: usize) -> [usize; 3] {
        let [_, ny, nz] = self.size;
        [cell / (ny * nz), cell / nz % ny, cell % nz]
    }

    /// The cell from which population `i` arrives at `cell`.
    fn source(&self, cell: usize, i: usize, sign: i32) -> Option<usize> {
        let r = self.position(cell);
        let mut from = [0; 3];
        for d in 0..3 {
            let n = self.size[d] as i32;
            let x = r[d] as i32 - sign * i32::from(D::C[i][d]);
            from[d] = if self.periodic[d] {
                x.rem_euclid(n) as usize
            } else if (0..n).contains(&x) {
                x as usize
            } else {
                return None;
            };
        }
        Some((from[0] * self.size[1] + from[1]) * self.size[2] + from[2])
    }

    /// `to[r][i] = from[r ∓ cᵢ][i]`.
    fn stream(&self, from: &[f64], to: &mut [f64], sign: i32) {
        let cells = to.par_chunks_mut(D::Q).with_min_len(PART).enumerate();
        cells.for_each(|(cell, to)| {
            for (i, to) in to.iter_mut().enumerate() {
                *to = self
                    .source(cell, i, sign)
                    .map_or(0.0, |s| from[s * D::Q + i]);
            }
        });
    }

    /// Make one step. `spare` is overwritten.
    fn step(&self, controls: &Controls, state: &mut Vec<f64>, spare: &mut Vec<f64>) {
        let [omega, magic, smagorinsky] = controls.parameters;
        let collide = |(cell, f): (usize, &mut [f64])| {
            let mut c = LocalCell::<f64, D>::new(D::pops(|i| f[i]));
            match self.kinds[cell] {
                Kind::Fluid => {
                    c.force = controls.force.get(cell).copied().unwrap_or([0.0; 3]);
                    let mut p = Params::new(omega);
                    p.magic = magic;
                    p.smagorinsky = smagorinsky;
                    <K as Collision<f64>>::collide::<D, _, _>(Bulk, &mut c, &mut p);
                    f.copy_from_slice(c.pops.as_ref());
                }
                Kind::Wall => {
                    let old = c.pops.as_ref();
                    (0..D::Q).for_each(|i| f[i] = old[usize::from(D::OPPOSITE[i])]);
                }
            }
        };
        let cells = state.par_chunks_mut(D::Q).with_min_len(PART).enumerate();
        cells.for_each(collide);
        self.stream(state, spare, 1);
        std::mem::swap(state, spare);
    }

    /// Run `steps` steps forwards.
    pub fn run(
        &self,
        controls: &Controls,
        start: &[f64],
        steps: u64,
        cost: &impl Cost,
    ) -> Result<(f64, Vec<f64>), AdjointError> {
        if start.len() != self.cells() * D::Q {
            return Err(AdjointError::Length("start"));
        }
        if !controls.force.is_empty() && controls.force.len() != self.cells() {
            return Err(AdjointError::Length("force"));
        }
        let (mut state, mut spare) = (start.to_vec(), vec![0.0; start.len()]);
        let mut total = 0.0;
        for k in 0..steps {
            self.step(controls, &mut state, &mut spare);
            total += cost.of(k + 1, &state, None);
        }
        Ok((total, state))
    }

    /// Run forwards and backwards: the cost and its derivative with respect to everything
    /// that acts on the flow.
    pub fn gradient(
        &self,
        controls: &Controls,
        start: &[f64],
        steps: u64,
        cost: &impl Cost,
    ) -> Result<Outcome, AdjointError> {
        let (total, end) = self.run(controls, start, steps, cost)?;
        let mut adjoint = vec![0.0; start.len()];
        if steps > 0 {
            cost.of(steps, &end, Some(&mut adjoint));
        }
        let mut before = vec![0.0; start.len()];
        let mut force = vec![[0.0; 3]; controls.force.len()];
        let mut parameters = [0.0; 3];
        let mut spare = vec![0.0; start.len()];
        let mut forward = |_: u64, state: &mut Vec<f64>| self.step(controls, state, &mut spare);
        let mut back = |step: u64, state: &Vec<f64>| {
            self.stream(&adjoint, &mut before, -1);
            let of = |tape: &mut Tape, (cell, (a, f)): (usize, (&mut [f64], &[f64]))| {
                self.transpose(controls, cell, f, a, tape)
            };
            let parts: Vec<[f64; 6]> = before
                .par_chunks_mut(D::Q)
                .zip(state.par_chunks(D::Q))
                .with_min_len(PART)
                .enumerate()
                .map_init(Tape::default, of)
                .collect();
            for (sum, part) in force.iter_mut().zip(&parts) {
                (0..3).for_each(|d| sum[d] += part[d]);
            }
            for (k, sum) in parameters.iter_mut().enumerate() {
                let column: Vec<f64> = parts.iter().map(|p| p[3 + k]).collect();
                *sum += pairwise_sum(&column);
            }
            std::mem::swap(&mut adjoint, &mut before);
            if step > 0 {
                cost.of(step, state, Some(&mut adjoint));
            }
        };
        reverse(&start.to_vec(), steps, self.memory, &mut forward, &mut back);
        Ok(Outcome {
            cost: total,
            gradient: Gradient {
                parameters,
                force,
                initial: adjoint,
            },
            end,
        })
    }

    /// Transposed derivative of the collision at the populations `f`: replaces `a` and
    /// returns the parts of the force and of the parameters.
    fn transpose(
        &self,
        controls: &Controls,
        cell: usize,
        f: &[f64],
        a: &mut [f64],
        tape: &mut Tape,
    ) -> [f64; 6] {
        if self.kinds[cell] == Kind::Wall {
            for i in 0..D::Q {
                let j = usize::from(D::OPPOSITE[i]);
                if i < j {
                    a.swap(i, j);
                }
            }
            return [0.0; 6];
        }
        tape.inputs.clear();
        tape.inputs.extend_from_slice(f);
        let force = controls.force.get(cell).copied().unwrap_or([0.0; 3]);
        tape.inputs
            .extend(force.into_iter().chain(controls.parameters));
        tape.transposed(&self.program, a);
        a.copy_from_slice(&tape.result[..D::Q]);
        std::array::from_fn(|k| tape.result[D::Q + k])
    }
}

/// Fewer cells than this are not worth another thread.
const PART: usize = 256;

/// Memory for the values and the slopes of a program.
#[derive(Default)]
struct Tape {
    inputs: Vec<f64>,
    value: Vec<f64>,
    slope: Vec<f64>,
    result: Vec<f64>,
}

impl Tape {
    /// Leaves `Jᵀ w` in `result`, for the derivative `J` of a program at `inputs`.
    fn transposed(&mut self, program: &Program, w: &[f64]) {
        let v = &mut self.value;
        v.clear();
        for op in &program.ops {
            let at = |n: u32| v[n as usize];
            let next = match *op {
                Op::Input(n) => self.inputs[n as usize],
                Op::Const(n, d) => n as f64 / d as f64,
                Op::Add(a, b) => at(a) + at(b),
                Op::Sub(a, b) => at(a) - at(b),
                Op::Mul(a, b) => at(a) * at(b),
                Op::Div(a, b) => at(a) / at(b),
                Op::Neg(a) => -at(a),
                Op::Sqrt(a) => at(a).sqrt(),
                Op::Lt(a, b) => f64::from(u8::from(at(a) < at(b))),
                Op::Select(m, a, b) => {
                    if at(m) != 0.0 {
                        at(a)
                    } else {
                        at(b)
                    }
                }
            };
            v.push(next);
        }
        let g = &mut self.slope;
        g.clear();
        g.resize(program.ops.len(), 0.0);
        for (&o, &w) in program.outputs.iter().zip(w) {
            g[o as usize] += w;
        }
        self.result.clear();
        self.result.resize(self.inputs.len(), 0.0);
        for (k, op) in program.ops.iter().enumerate().rev() {
            let s = g[k];
            if s == 0.0 {
                continue;
            }
            let at = |n: u32| v[n as usize];
            let mut add = |n: u32, x: f64| g[n as usize] += x;
            match *op {
                Op::Input(n) => self.result[n as usize] += s,
                Op::Const(..) | Op::Lt(..) => {}
                Op::Add(a, b) => {
                    add(a, s);
                    add(b, s);
                }
                Op::Sub(a, b) => {
                    add(a, s);
                    add(b, -s);
                }
                Op::Mul(a, b) => {
                    add(a, s * at(b));
                    add(b, s * at(a));
                }
                Op::Div(a, b) => {
                    add(a, s / at(b));
                    add(b, -s * v[k] / at(b));
                }
                Op::Neg(a) => add(a, -s),
                // as for dual numbers, the slope at zero counts as zero
                Op::Sqrt(a) => add(a, if v[k] > 0.0 { 0.5 * s / v[k] } else { 0.0 }),
                Op::Select(m, a, b) => add(if at(m) != 0.0 { a } else { b }, s),
            }
        }
    }
}
