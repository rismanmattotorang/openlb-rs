// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from OpenLB:
//   Copyright (C) 2021 Claudius Holeksa
//   Copyright (C) 2024-2025 Danial Khazaeipoul
//! Free surfaces: a liquid below a gas that is too light to matter, after N. Thürey, Physically
//! based Animation of Free Surface Flows with the Lattice Boltzmann Method (2007), and C.
//! Körner et al., J. Stat. Phys. 121 (2005), 179.
//!
//! Only liquid is computed. A closed layer of interface cells, each filled in part, lies
//! between liquid and gas. It follows the mass that streams through it.
//!
//! Upstream's surface tension is not ported: its curvature is derived from FluidX3D, whose
//! licence rules that out (F40). [`FreeSurface`] measures the curvature with height functions
//! instead, after S. J. Cummins, M. M. Francois, D. B. Kothe, Comput. Struct. 83 (2005), 425.

use crate::two_phase::density;
use olb_core::Float;
use olb_descriptor::{Descriptor, NavierStokes};
use olb_dynamics::equilibrium::{norm_sqr, second_order, second_order_all};
use olb_lattice::{LatticeError, LatticeSpec, SuperLattice};

/// What a cell contains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Content {
    /// Gas, which has a pressure but no flow.
    #[default]
    Gas,
    /// Liquid in a part of the cell.
    Interface,
    /// Liquid.
    Liquid,
    /// Wall.
    Solid,
}

/// Parameters of the free surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSettings {
    /// Surface tension in lattice units.
    pub tension: f64,
    /// An interface cell becomes gas or liquid when its fill is below `−transition` or above
    /// `1 + transition`.
    pub transition: f64,
    /// An interface cell without liquid around it becomes gas below this fill; one without gas
    /// around it becomes liquid above one minus this fill.
    pub lonely: f64,
    /// Remove interface cells that have no other interface cell around them.
    pub drop_isolated: bool,
}

impl Default for SurfaceSettings {
    fn default() -> Self {
        Self {
            tension: 0.0,
            transition: 1e-3,
            lonely: 1.0,
            drop_isolated: true,
        }
    }
}

/// Cells above and below that count for the height of a surface.
const REACH: i32 = 4;

/// `dim` is the dimension of the velocities: only along these axes there are steps.
fn margin(spec: &LatticeSpec, dim: usize, r: [i32; 3]) -> u8 {
    let deep = 0..dim;
    let free = deep.map(|d| r[d].min(spec.size[d] as i32 - 1 - r[d]));
    free.min().unwrap_or(0).min(REACH) as u8
}

/// How an interface cell is about to change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Change {
    #[default]
    None,
    ToGas,
    ToLiquid,
    /// Gas or liquid that joins the interface.
    Joins,
}

/// Which kinds of cells lie around a cell.
#[derive(Clone, Copy, Default)]
struct Company {
    liquid: bool,
    gas: bool,
    interface: usize,
}

/// A liquid with a free surface. Collide with a kernel that takes a force, and give the force
/// to all cells, gas too.
///
/// Upstream: FreeSurface2DSetup, FreeSurface3DSetup and their operators in
/// src/dynamics/freeSurfacePostProcessor2D.hh and 3D.hh @ 11b5b76e
pub struct FreeSurface<R> {
    settings: SurfaceSettings,
    spec: LatticeSpec,
    content: Vec<Content>,
    change: Vec<Change>,
    mass: Vec<R>,
    fill: Vec<R>,
    velocity: Vec<[R; 3]>,
    /// Mass that a converted cell gives to every interface cell around it.
    share: Vec<R>,
    lost: f64,
    /// Distance to the end of the grid, up to [`REACH`].
    margin: Vec<u8>,
    /// Is there gas, is there liquid around an interface cell? Interface alone counts as both.
    sides: Vec<(bool, bool)>,
}

impl<R: Float> FreeSurface<R> {
    /// Fill the lattice. `fill` gives the part of a cell that is liquid; cells without liquid
    /// that touch full cells become interface cells whatever it says. The lattice needs its
    /// dynamics, forces and populations before, and a wall wherever it is not periodic.
    pub fn new<D: NavierStokes>(
        lattice: &mut SuperLattice<R, D>,
        settings: SurfaceSettings,
        fill: impl Fn([i32; 3]) -> f64,
    ) -> Result<Self, LatticeError> {
        if lattice.communicator().size() > 1 {
            return Err(LatticeError::Processes);
        }
        let spec = lattice.spec().clone();
        let n = spec.cells();
        let mut s = Self {
            settings,
            content: vec![Content::Gas; n],
            change: vec![Change::None; n],
            mass: vec![R::zero(); n],
            fill: vec![R::zero(); n],
            velocity: vec![[R::zero(); 3]; n],
            share: vec![R::zero(); n],
            lost: 0.0,
            margin: spec.iter().map(|r| margin(&spec, D::D, r)).collect(),
            sides: vec![(true, true); n],
            spec,
        };
        for (c, r) in s.spec.clone().iter().enumerate() {
            let part = fill(r).clamp(0.0, 1.0);
            s.fill[c] = R::from_f64(part);
            s.content[c] = match lattice.dynamics_at(r) {
                None | Some(olb_lattice::DynamicsId::BOUNCE_BACK) => {
                    s.fill[c] = R::one();
                    Content::Solid
                }
                Some(_) if part >= 1.0 => Content::Liquid,
                Some(_) if part > 0.0 => Content::Interface,
                Some(_) => Content::Gas,
            };
        }
        // the layer between liquid and gas has to be closed
        let open: Vec<usize> = (0..n)
            .filter(|&c| s.content[c] == Content::Gas && s.company::<D>(c).liquid)
            .collect();
        for c in open {
            s.content[c] = Content::Interface;
        }
        for c in 0..n {
            let r = s.spec.position(c);
            if let Some(pops) = lattice.populations(r) {
                s.mass[c] = density(&pops) * s.fill[c];
            }
            if s.content[c] == Content::Gas {
                start(lattice, r, R::one(), [R::zero(); 3]);
            }
        }
        s.apply(lattice);
        Ok(s)
    }

    /// What a cell contains.
    pub fn content(&self, r: [i32; 3]) -> Content {
        self.content[self.spec.index(r)]
    }

    /// Part of a cell that is liquid. It can leave the range from 0 to 1 by a little.
    pub fn fill(&self, r: [i32; 3]) -> R {
        self.fill[self.spec.index(r)]
    }

    /// Mass of the liquid in a cell.
    pub fn mass(&self, r: [i32; 3]) -> R {
        self.mass[self.spec.index(r)]
    }

    /// Mass of all liquid.
    pub fn total_mass<D: NavierStokes>(&self, lattice: &SuperLattice<R, D>) -> f64 {
        let of = |c: usize| match self.content[c] {
            Content::Interface => self.mass[c].to_f64(),
            // `mass` of full cells is that of the time when they were filled
            Content::Liquid => lattice.rho_u(self.spec.position(c)).0.to_f64(),
            _ => 0.0,
        };
        (0..self.content.len()).map(of).sum()
    }

    /// Mass that was dropped with isolated cells, which have nobody to give it to.
    pub fn lost_mass(&self) -> f64 {
        self.lost
    }

    /// The neighbour in a direction; `None` beyond the grid.
    fn next(&self, c: usize, step: [i32; 3]) -> Option<usize> {
        if step
            .iter()
            .all(|s| s.unsigned_abs() <= u32::from(self.margin[c]))
        {
            let [_, ny, nz] = self.spec.size.map(|n| n as isize);
            let [x, y, z] = step.map(|s| s as isize);
            return c.checked_add_signed((x * ny + y) * nz + z);
        }
        let mut r = self.spec.position(c);
        for d in 0..3 {
            let n = self.spec.size[d] as i32;
            r[d] += step[d];
            if !(0..n).contains(&r[d]) {
                if !self.spec.periodic[d] {
                    return None;
                }
                r[d] = r[d].rem_euclid(n);
            }
        }
        Some(self.spec.index(r))
    }

    /// The cells around a cell with the number of their direction, beginning at 1.
    fn around<D: Descriptor>(&self, c: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (1..D::Q).filter_map(move |i| Some((i, self.next(c, D::C[i].map(i32::from))?)))
    }

    fn company<D: Descriptor>(&self, c: usize) -> Company {
        let mut k = Company::default();
        for (_, n) in self.around::<D>(c) {
            match self.content[n] {
                Content::Gas => k.gas = true,
                Content::Liquid => k.liquid = true,
                Content::Interface => k.interface += 1,
                Content::Solid => (),
            }
        }
        k
    }

    /// Move the surface. Call it after every step.
    pub fn apply<D: NavierStokes>(&mut self, lattice: &mut SuperLattice<R, D>) {
        self.change.fill(Change::None);
        self.share.fill(R::zero());
        let layer: Vec<usize> = (0..self.content.len())
            .filter(|&c| self.content[c] == Content::Interface)
            .collect();
        for &c in &layer {
            let k = self.company::<D>(c);
            let alone = !k.gas && !k.liquid;
            self.sides[c] = (k.gas || alone, k.liquid || alone);
        }
        let gained: Vec<R> = (layer.iter())
            .map(|&c| self.gain::<D>(lattice, c))
            .collect();
        for (&c, gain) in layer.iter().zip(gained) {
            self.mass[c] = self.mass[c] + gain;
        }
        for &c in &layer {
            self.rebuild::<D>(lattice, c);
            self.change[c] = self.judge::<D>(lattice, c);
        }
        let joined = self.convert::<D>(lattice, &layer);
        self.hand_over::<D>(lattice, &layer);
        self.finish::<D>(lattice, &layer, &joined);
    }

    /// Mass that streamed into an interface cell.
    fn gain<D: NavierStokes>(&self, lattice: &SuperLattice<R, D>, c: usize) -> R {
        let place = |c: usize| lattice.populations(self.spec.position(c));
        let Some(own) = place(c) else {
            return R::zero();
        };
        let own = own.as_ref();
        let (gas, liquid) = self.sides[c];
        let mut sum = R::zero();
        for (i, n) in self.around::<D>(c) {
            let back = usize::from(D::OPPOSITE[i]);
            let Some(other) = place(n) else { continue };
            let other = other.as_ref();
            match self.content[n] {
                Content::Solid | Content::Gas => (),
                Content::Liquid => sum = sum + (own[back] - other[i]),
                Content::Interface => {
                    let (its_gas, its_liquid) = self.sides[n];
                    let healthy = gas && liquid;
                    // a cell on the edge of the liquid is emptied, one on the edge of the gas
                    // is filled; the weights turn stored into full populations
                    let flow = if healthy && its_gas && its_liquid {
                        own[back] - other[i]
                    } else if (healthy && !its_gas) || (!liquid && its_liquid) {
                        -other[i] - D::t::<R>(i)
                    } else if (healthy && !its_liquid) || (!gas && its_gas) {
                        own[back] + D::t::<R>(back)
                    } else {
                        own[back] - other[i]
                    };
                    let half = R::from_ratio(1, 2);
                    sum = sum + flow * half * (self.fill[c] + self.fill[n]);
                }
            }
        }
        sum
    }

    /// Replace the populations that came from gas by those of a boundary with its pressure.
    fn rebuild<D: NavierStokes>(&self, lattice: &mut SuperLattice<R, D>, c: usize) {
        let r = self.spec.position(c);
        let Some(own) = lattice.populations(r) else {
            return;
        };
        let mut new: Vec<R> = own.as_ref().to_vec();
        let mut gas = None;
        let u = self.velocity[c];
        let u_sqr = norm_sqr::<R, D>(&u);
        for (i, n) in self.around::<D>(c) {
            if self.content[n] != Content::Gas {
                continue;
            }
            let rho = *gas.get_or_insert_with(|| self.gas_density::<D>(c));
            let back = usize::from(D::OPPOSITE[i]);
            if let Some(out) = lattice.population(self.spec.position(n), i) {
                new[back] = second_order::<R, D>(i, rho, &u, u_sqr)
                    + second_order::<R, D>(back, rho, &u, u_sqr)
                    - out;
            }
        }
        lattice.set_populations(r, &D::pops(|i| new[i]));
    }

    /// Does an interface cell stay one?
    fn judge<D: NavierStokes>(&self, lattice: &SuperLattice<R, D>, c: usize) -> Change {
        let Some(pops) = lattice.populations(self.spec.position(c)) else {
            return Change::None;
        };
        let (rho, mass) = (density(&pops), self.mass[c]);
        let transition = R::from_f64(self.settings.transition);
        let lonely = R::from_f64(self.settings.lonely);
        if mass < -transition * rho {
            return Change::ToGas;
        }
        if mass > (R::one() + transition) * rho {
            return Change::ToLiquid;
        }
        let k = self.company::<D>(c);
        let isolated = k.interface == 0;
        let (drop, attached) = (isolated && self.settings.drop_isolated, !isolated);
        if !k.liquid && (drop || attached && mass < lonely * rho) {
            return Change::ToGas;
        }
        if !k.gas && (drop || attached && mass > (R::one() - lonely) * rho) {
            return Change::ToLiquid;
        }
        Change::None
    }

    /// Close the layer around cells that leave it. Returns the cells that join.
    fn convert<D: NavierStokes>(
        &mut self,
        lattice: &mut SuperLattice<R, D>,
        layer: &[usize],
    ) -> Vec<usize> {
        let mut joined = Vec::new();
        let leaving = |s: &Self, what: Change| -> Vec<usize> {
            let mut around: Vec<usize> = (layer.iter())
                .filter(|&&c| s.change[c] == what)
                .flat_map(|&c| s.around::<D>(c).map(|(_, n)| n))
                .collect();
            around.sort_unstable();
            around.dedup();
            around
        };
        for c in leaving(self, Change::ToLiquid) {
            if self.content[c] == Content::Gas {
                self.change[c] = Change::Joins;
                self.wake::<D>(lattice, c);
                joined.push(c);
            } else if self.change[c] == Change::ToGas {
                self.change[c] = Change::None;
            }
        }
        for c in leaving(self, Change::ToGas) {
            if self.content[c] == Content::Liquid {
                self.change[c] = Change::Joins;
                self.mass[c] = lattice.rho_u(self.spec.position(c)).0;
                joined.push(c);
            }
        }
        joined
    }

    /// Give a gas cell the average state of the liquid around it.
    fn wake<D: NavierStokes>(&self, lattice: &mut SuperLattice<R, D>, c: usize) {
        let (mut rho, mut u, mut count) = (R::zero(), [R::zero(); 3], 0);
        for (_, n) in self.around::<D>(c) {
            if matches!(self.content[n], Content::Liquid | Content::Interface) {
                let (its_rho, its_u) = lattice.rho_u(self.spec.position(n));
                rho = rho + its_rho;
                u = std::array::from_fn(|d| u[d] + its_u[d]);
                count += 1;
            }
        }
        let count = R::int(count.max(1));
        // upstream leaves out half of the force here, unlike at the start
        let state = second_order_all::<R, D>(rho / count, &u.map(|v| v / count));
        lattice.set_populations(self.spec.position(c), &state);
    }

    /// Pass on the mass that a converted cell has too much or too little.
    fn hand_over<D: NavierStokes>(&mut self, lattice: &SuperLattice<R, D>, layer: &[usize]) {
        for &c in layer {
            let excess = match self.change[c] {
                Change::ToGas => std::mem::replace(&mut self.mass[c], R::zero()),
                Change::ToLiquid => {
                    let rho = lattice.rho_u(self.spec.position(c)).0;
                    std::mem::replace(&mut self.mass[c], rho) - rho
                }
                _ => continue,
            };
            let takes = |n: usize| match self.change[n] {
                Change::Joins => true,
                Change::None => self.content[n] == Content::Interface,
                _ => false,
            };
            match self.around::<D>(c).filter(|&(_, n)| takes(n)).count() {
                0 => self.lost += excess.to_f64(),
                n => self.share[c] = excess / R::int(n as i64),
            }
        }
    }

    fn finish<D: NavierStokes>(
        &mut self,
        lattice: &SuperLattice<R, D>,
        layer: &[usize],
        joined: &[usize],
    ) {
        for &c in layer.iter().chain(joined) {
            match self.change[c] {
                Change::ToLiquid => {
                    self.content[c] = Content::Liquid;
                    self.fill[c] = R::one();
                }
                Change::ToGas => {
                    self.content[c] = Content::Gas;
                    self.fill[c] = R::zero();
                }
                Change::Joins => self.content[c] = Content::Interface,
                Change::None => (),
            }
        }
        for &c in layer.iter().chain(joined) {
            if self.content[c] != Content::Interface {
                continue;
            }
            let left = |n: &usize| matches!(self.change[*n], Change::ToLiquid | Change::ToGas);
            let collected = (self.around::<D>(c).map(|(_, n)| n).filter(left))
                .fold(R::zero(), |s, n| s + self.share[n]);
            let (rho, u) = lattice.rho_u(self.spec.position(c));
            self.mass[c] = self.mass[c] + collected;
            self.fill[c] = self.mass[c] / rho;
            self.velocity[c] = u;
        }
    }

    /// Density that gives the pressure of the gas plus that of the curved surface.
    fn gas_density<D: Descriptor>(&self, c: usize) -> R {
        if self.settings.tension == 0.0 {
            return R::one();
        }
        R::from_f64(1.0 + 3.0 * self.settings.tension * self.curvature::<D>(c))
    }

    /// Sum of the principal curvatures at an interface cell, positive for a drop. Walls are
    /// met at a right angle.
    fn curvature<D: Descriptor>(&self, c: usize) -> f64 {
        let fill = |step: [i32; 3]| -> Option<f64> {
            let n = self.next(c, step)?;
            let wet = self.content[n] != Content::Solid;
            wet.then(|| self.fill[n].to_f64().clamp(0.0, 1.0))
        };
        // the axis along which the fill changes most
        let mut slope = [0.0; 3];
        for i in 1..D::Q {
            let step = D::C[i].map(i32::from);
            let value = fill(step).unwrap_or(self.fill[c].to_f64());
            for d in 0..3 {
                slope[d] += f64::from(step[d]) * value * D::t::<f64>(i);
            }
        }
        let up = (0..D::D).fold(0, |a, d| {
            if slope[d].abs() > slope[a].abs() {
                d
            } else {
                a
            }
        });
        if slope[up] == 0.0 {
            return 0.0;
        }
        let out = if slope[up] > 0.0 { -1 } else { 1 };
        // height of the liquid in a column, from [`REACH`] cells below to as many above
        let height = |side: [i32; 3]| -> Option<f64> {
            fill(side)?;
            let walk = |way: i32, end: f64| {
                let mut value = end;
                let mut done = false;
                (1..=REACH).fold(0.0, |sum, k| {
                    let mut step = side;
                    step[up] += way * k;
                    if !done {
                        value = fill(step).unwrap_or(end);
                        done = value == end;
                    }
                    sum + if done { end } else { value }
                })
            };
            Some(fill(side)? + walk(out, 0.0) + walk(-out, 1.0))
        };
        let axes: Vec<usize> = (0..D::D).filter(|&d| d != up).collect();
        let at = |a: i32, b: i32| -> Option<f64> {
            let mut side = [0; 3];
            side[axes[0]] = a;
            if let Some(&second) = axes.get(1) {
                side[second] = b;
            }
            height(side)
        };
        let Some(own) = at(0, 0) else { return 0.0 };
        // beyond a wall the surface goes on level
        let h = |a: i32, b: i32| {
            let edge = || at(a, 0).or_else(|| at(0, b)).unwrap_or(own);
            at(a, b).unwrap_or_else(edge)
        };
        let (east, west) = (h(1, 0), h(-1, 0));
        let (hx, hxx) = ((east - west) / 2.0, east + west - 2.0 * own);
        let sum = if D::D == 2 {
            hxx / (1.0 + hx * hx).powf(1.5)
        } else {
            let (north, south) = (h(0, 1), h(0, -1));
            let (hy, hyy) = ((north - south) / 2.0, north + south - 2.0 * own);
            let hxy = (h(1, 1) + h(-1, -1) - h(1, -1) - h(-1, 1)) / 4.0;
            (hxx * (1.0 + hy * hy) + hyy * (1.0 + hx * hx) - 2.0 * hx * hy * hxy)
                / (1.0 + hx * hx + hy * hy).powf(1.5)
        };
        // a cell cannot resolve a radius below its own size
        let limit = (D::D - 1) as f64;
        (-sum).clamp(-limit, limit)
    }
}

/// Equilibrium whose moments are the given ones. Half of the force belongs to the velocity.
fn start<R: Float, D: NavierStokes>(
    lattice: &mut SuperLattice<R, D>,
    r: [i32; 3],
    rho: R,
    u: [R; 3],
) {
    let force = lattice.force_at(r);
    let u = std::array::from_fn(|d| u[d] - force[d] * R::from_ratio(1, 2));
    lattice.set_populations(r, &second_order_all::<R, D>(rho, &u));
}
