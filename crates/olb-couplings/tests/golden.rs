// SPDX-License-Identifier: GPL-3.0-or-later
//! T1: transport of heat, its walls and its coupling with a flow equal OpenLB SISD bitwise.
use olb_boundary::{Boundary, set_boundary, set_bulk, set_fixed_value, set_outflow};
use olb_cell::{LocalCell, Params};
use olb_core::units::Length;
use olb_couplings::Boussinesq;
use olb_descriptor::*;
use olb_dynamics::Rlb;
use olb_dynamics::advection_diffusion::{Transport, first_order_all};
use olb_geometry::{CuboidDecomposition, Point, SuperGeometry};
use olb_lattice::{BulkKernels, DynamicsId, Model, Order, SuperLattice};
use olb_testkit::{Golden, Hash, assert_bits, at};

const MODELS: [Transport; 3] = [Transport::Bgk, Transport::UpstreamTrt, Transport::Rlb];

fn collide<D: Descriptor>() {
    for model in MODELS {
        let g = Golden::load(&format!("thermal/{}/{}", D::NAME, model.name()));
        let (inputs, outputs, stats) = (g.all("in"), g.all("out"), g.all("stat"));
        let mut n = 0;
        for (((s, i), o), st) in g.all("sample").zip(inputs).zip(outputs).zip(stats) {
            let v = i.reals();
            let mut cell = LocalCell::<f64, D>::new(D::pops(|k| v[k]));
            cell.velocity = [s.real(2), s.real(3), s.real(4)];
            let mut p = Params::new(s.real(0));
            p.magic = s.real(1);
            let stat = model.collide(&mut cell, &p);
            let what = format!("{} {model:?} sample {n}", D::NAME);
            assert_bits(&what, cell.pops.as_ref(), &o.reals());
            assert_bits(&what, &[stat.rho, stat.u_sqr], &st.reals());
            n += 1;
        }
        assert_eq!(n, 24);
    }
}

fn hash<D: Descriptor>(l: &SuperLattice<f64, D>) -> u64 {
    let mut h = Hash::default();
    for r in l.spec().iter() {
        let pops = l.populations(r).unwrap();
        pops.as_ref().iter().for_each(|&v| h.add(v));
    }
    h.0
}

struct Pair<F: Descriptor, H: Descriptor> {
    flow: Option<SuperLattice<f64, F>>,
    heat: SuperLattice<f64, H>,
    coupling: Boussinesq<f64>,
}

impl<F: BulkKernels<f64>, H: Descriptor> Pair<F, H> {
    fn new(g: &Golden, model: Transport, with_flow: bool, parts: [usize; 3], order: Order) -> Self {
        let size = std::array::from_fn(|d| g.one("size").int(d) as usize);
        let grid = CuboidDecomposition::new(H::D, Point::default(), Length::new(1.0), size)
            .unwrap()
            .split(parts)
            .unwrap();
        let material = g.one("material").ints();
        let mut it = material.iter();
        let geometry = SuperGeometry::from_fn(grid, |_| *it.next().unwrap() as u16);
        let wall = |r| geometry.get(r) > 1;
        let u = |r| {
            [1, 2, 3].map(|k| {
                if k <= H::D as u64 {
                    -0.05 + 0.1 * at(r, k)
                } else {
                    0.0
                }
            })
        };
        let temperature = |r| 0.5 + at(r, 7);

        let mut p = Params::new(g.one("omega").real(1));
        p.magic = 0.25;
        let spec: olb_lattice::LatticeSpec = geometry.grid().into();
        let mut heat = SuperLattice::with_kernel(Box::new(model), spec.clone(), p).unwrap();
        heat.order = order;
        let bulk = |r| (geometry.get(r) == 1).then_some(DynamicsId::BULK);
        heat.set_dynamics(bulk);
        for m in [2, 3] {
            set_fixed_value(&mut heat, &geometry, m).unwrap();
        }
        heat.set_dynamics(|r| (geometry.get(r) == 4).then_some(DynamicsId::BOUNCE_BACK));
        heat.define_velocity(|r| Some(u(r)));
        heat.define_density(|r| wall(r).then(|| temperature(r)));
        heat.define_populations(|r| first_order_all::<f64, H>(temperature(r), &u(r)));
        heat.initialize();

        let flow = with_flow.then(|| {
            let kernel = F::kernel(Model::Bgk, true).unwrap();
            let p = Params::new(g.one("omega").real(0));
            let mut l = SuperLattice::with_kernel(kernel, spec, p).unwrap();
            l.order = order;
            set_bulk(&mut l, &geometry, 1);
            for m in [2, 3] {
                set_boundary::<Rlb, _, _>(&mut l, &geometry, m, Boundary::LocalVelocity).unwrap();
            }
            set_boundary::<Rlb, _, _>(&mut l, &geometry, 4, Boundary::BounceBack).unwrap();
            let rho = |r| 0.99 + 0.02 * at(r, 0);
            let u = |r| {
                if wall(r) {
                    [0.0; 3]
                } else {
                    [1, 2, 3].map(|k| -0.05 + 0.1 * at(r, k))
                }
            };
            l.define_velocity(|r| wall(r).then_some([0.0; 3]));
            l.define_equilibrium(|r| (rho(r), u(r)));
            l.initialize();
            l
        });
        let b = g.one("buoyancy");
        let coupling = Boussinesq {
            buoyancy: [b.real(0), b.real(1), b.real(2)],
            reference: b.real(3),
        };
        Self {
            flow,
            heat,
            coupling,
        }
    }
    fn step(&mut self) {
        self.heat.step_with_statistics();
        if let Some(flow) = &mut self.flow {
            flow.step();
            self.coupling.apply(flow, &mut self.heat).unwrap();
        }
    }
}

fn lockstep<F: BulkKernels<f64>, H: Descriptor>(case: &str, model: Transport) {
    let unit = format!("thermal/{}/{case}", H::NAME);
    let g = Golden::load(&unit);
    let with_flow = g.all("flow").count() > 0;
    let mut pair = Pair::<F, H>::new(&g, model, with_flow, [1; 3], Order::Upstream);
    let mut flows = g.all("flow");
    let mut cells = g.all("h");
    let mut stats = g.all("stat");
    let last = g.all("heat").count() as i64 - 1;
    assert_eq!(last, 20);
    for line in g.all("heat") {
        let step = line.int(0);
        if step > 0 {
            pair.step();
            let (s, want) = (pair.heat.statistics(), stats.next().unwrap());
            let want = [want.real(1), want.real(2), want.real(3)];
            let got = [s.average_rho, s.average_energy, s.max_u];
            assert_bits(&format!("{unit} statistics {step}"), &got, &want);
        }
        if step == 1 || step == last {
            for r in pair.heat.spec().iter() {
                let what = format!("{unit} step {step} cell {r:?}");
                let pops = pair.heat.populations(r).unwrap();
                assert_bits(&what, pops.as_ref(), &cells.next().unwrap().reals());
            }
        }
        assert_eq!(hash(&pair.heat), line.bits(1), "{unit}: heat, step {step}");
        if let Some(flow) = &pair.flow {
            assert_eq!(
                hash(flow),
                flows.next().unwrap().bits(1),
                "{unit}: flow, step {step}"
            );
        }
    }
    let run = |parts| {
        let mut p = Pair::<F, H>::new(&g, model, with_flow, parts, Order::Deterministic);
        (0..12).for_each(|_| p.step());
        (
            hash(&p.heat),
            p.heat.statistics(),
            p.flow.as_ref().map(hash),
        )
    };
    let one = run([1; 3]);
    let z = if H::D == 3 { 2 } else { 1 };
    for parts in [[2, 1, 1], [2, 2, z]] {
        assert_eq!(run(parts), one, "{unit} on {parts:?} blocks");
    }
}

fn boxes<F: BulkKernels<f64>, H: Descriptor>() {
    for (case, model) in ["box_bgk", "box_trt", "box_rlb"].into_iter().zip(MODELS) {
        lockstep::<F, H>(case, model);
    }
}

#[test]
fn collisions() {
    collide::<D2Q5>();
    collide::<D3Q7>();
}
#[test]
fn walls_with_a_fixed_temperature() {
    boxes::<D2Q9, D2Q5>();
    boxes::<D3Q19, D3Q7>();
}
#[test]
fn heated_cavity() {
    lockstep::<D2Q9, D2Q5>("cavity", Transport::Bgk);
    lockstep::<D3Q19, D3Q7>("cavity", Transport::Bgk);
}
/// Upstream completes the wrong populations at half of the edges along y (F26). Here a box
/// with walls of one temperature takes on that temperature, edges included.
#[test]
fn a_box_takes_on_the_temperature_of_its_walls() {
    let far = |order| {
        let grid = CuboidDecomposition::new(3, Point::default(), Length::new(1.0), [6; 3]);
        let g = SuperGeometry::from_fn(grid.unwrap(), |r| {
            if r.iter().any(|&c| c == 0 || c == 5) {
                2
            } else {
                1
            }
        });
        let bulk = Box::new(Transport::Bgk);
        let mut l = SuperLattice::<f64, D3Q7>::with_kernel(bulk, g.grid().into(), Params::new(1.2))
            .unwrap();
        l.order = order;
        l.set_dynamics(|_| Some(DynamicsId::BULK));
        set_fixed_value(&mut l, &g, 2).unwrap();
        l.define_density(|r| (g.get(r) == 2).then_some(1.3));
        l.define_populations(|_| first_order_all::<f64, D3Q7>(1.0, &[0.0; 3]));
        l.initialize();
        (0..600).for_each(|_| l.step());
        // the sum of the populations, not the prescribed value
        let sum = |r| 1.0 + l.populations(r).unwrap().as_ref().iter().sum::<f64>();
        // on the walls one population is still missing after streaming
        l.spec()
            .iter()
            .filter(|&r| g.get(r) == 1)
            .map(|r| (sum(r) - 1.3f64).abs())
            .fold(0.0, f64::max)
    };
    let (own, upstream) = (far(Order::Deterministic), far(Order::Upstream));
    println!("largest error: {own:e}, with upstream's edges {upstream:e}");
    assert!(own < 1e-9, "{own:e}");
    assert!(upstream > 1e-3, "{upstream:e}");
}

/// A wave decays with the diffusivity that was asked for, for every collision but upstream's
/// two-rate one (F27).
#[test]
fn a_wave_decays_with_the_diffusivity() {
    let decay = |model| {
        const N: i32 = 32;
        let grid =
            CuboidDecomposition::new(2, Point::default(), Length::new(1.0), [N as usize, 4, 1]);
        let g = SuperGeometry::from_fn(grid.unwrap().with_periodicity([true, true, false]), |_| 1);
        let mut p = Params::new(1.5);
        p.magic = 0.25;
        let mut l =
            SuperLattice::<f64, D2Q5>::with_kernel(Box::new(model), g.grid().into(), p).unwrap();
        l.order = Order::Deterministic;
        l.set_dynamics(|_| Some(DynamicsId::BULK));
        let k = std::f64::consts::TAU / f64::from(N);
        l.define_populations(|r| {
            first_order_all::<f64, D2Q5>(1.0 + 0.1 * (k * f64::from(r[0])).sin(), &[0.0; 3])
        });
        l.initialize();
        let height = |l: &SuperLattice<f64, D2Q5>| l.rho_u([N / 4, 0, 0]).0 - 1.0;
        let steps = 200;
        let start = height(&l);
        (0..steps).for_each(|_| l.step());
        let measured = -(height(&l) / start).ln() / (k * k * f64::from(steps));
        measured / ((1.0 / 1.5 - 0.5) / 3.0)
    };
    for model in [Transport::Bgk, Transport::Trt, Transport::Rlb] {
        let ratio = decay(model);
        println!("{model:?} {ratio}");
        assert!((ratio - 1.0).abs() < 0.01, "{model:?} {ratio}");
    }
    let upstream = decay(Transport::UpstreamTrt);
    println!("upstream {upstream}");
    // 1.5 for the even part and magic = 1/4 give the odd part a relaxation time of 2
    assert!((upstream - 9.0).abs() < 0.2, "{upstream}");
}

/// C10: a wave that drifts and decays, in 2-D and 3-D. With the time step proportional to the
/// square of the cell size the error is of second order.
#[test]
fn advection_and_diffusion_of_second_order() {
    fn error<D: Descriptor>(model: Transport, n: i32) -> f64 {
        let (diffusivity, u) = (0.03, [0.8 / f64::from(n), 0.4 / f64::from(n), 0.0]);
        let size = [n as usize, n as usize, if D::D == 3 { 4 } else { 1 }];
        let grid = CuboidDecomposition::new(D::D, Point::default(), Length::new(1.0), size);
        let grid = grid.unwrap().with_periodicity([true, true, D::D == 3]);
        let g = SuperGeometry::from_fn(grid, |_| 1);
        let mut p = Params::new(1.0 / (diffusivity * D::inv_cs2::<f64>() + 0.5));
        p.magic = 0.25;
        let kernel = Box::new(model);
        let mut l = SuperLattice::<f64, D>::with_kernel(kernel, g.grid().into(), p).unwrap();
        l.order = Order::Deterministic;
        l.set_dynamics(|_| Some(DynamicsId::BULK));
        let k = std::f64::consts::TAU / f64::from(n);
        let steps = n * n / 4;
        let exact = |r: [i32; 3], t: f64| {
            let phase = k * (f64::from(r[0]) + f64::from(r[1]) - (u[0] + u[1]) * t);
            1.0 + 0.5 * (-2.0 * k * k * diffusivity * t).exp() * phase.sin()
        };
        l.define_velocity(|_| Some(u));
        l.define_populations(|r| first_order_all::<f64, D>(exact(r, 0.0), &u));
        l.initialize();
        (0..steps).for_each(|_| l.step());
        let off = l
            .spec()
            .iter()
            .map(|r| (l.rho_u(r).0 - exact(r, f64::from(steps))).powi(2));
        (off.sum::<f64>() / l.spec().iter().count() as f64).sqrt()
    }
    for model in [Transport::Bgk, Transport::Trt, Transport::Rlb] {
        for (dim, e) in [
            (2, [error::<D2Q5>(model, 16), error::<D2Q5>(model, 32)]),
            (3, [error::<D3Q7>(model, 16), error::<D3Q7>(model, 32)]),
        ] {
            let order = (e[0] / e[1]).log2();
            println!(
                "{model:?} {dim}-D: {:.2e} {:.2e}, order {order:.2}",
                e[0], e[1]
            );
            assert!((1.8..2.6).contains(&order), "{model:?} {dim}: {order}");
        }
    }
}

/// A duct with a fixed temperature at one end and upstream's outflow at the other. The cells
/// of the fluid equal OpenLB bitwise. In the cells of the outflow upstream leaves zeros of
/// either sign, which depend on the order of its sweep and which nothing reads: there the
/// comparison is one of numbers.
#[test]
fn outflow_of_heat() {
    let unit = "thermal/d3q7/outflow";
    let g = Golden::load(unit);
    let build = |parts, order| {
        let size = std::array::from_fn(|d| g.one("size").int(d) as usize);
        let grid = CuboidDecomposition::new(3, Point::default(), Length::new(1.0), size)
            .unwrap()
            .split(parts)
            .unwrap();
        let material = g.one("material").ints();
        let mut it = material.iter();
        let geometry = SuperGeometry::from_fn(grid, |_| *it.next().unwrap() as u16);
        let u = |r| [1, 2, 3].map(|k| -0.05 + 0.1 * at(r, k));
        let temperature = |r| 0.5 + at(r, 7);
        let p = Params::new(g.one("omega").real(1));
        let kernel = Box::new(Transport::Bgk);
        let mut heat =
            SuperLattice::<f64, D3Q7>::with_kernel(kernel, geometry.grid().into(), p).unwrap();
        heat.order = order;
        heat.set_dynamics(|r| match geometry.get(r) {
            1 => Some(DynamicsId::BULK),
            4 => Some(DynamicsId::BOUNCE_BACK),
            _ => None,
        });
        set_fixed_value(&mut heat, &geometry, 2).unwrap();
        set_outflow(&mut heat, &geometry, 3).unwrap();
        heat.define_velocity(|r| Some(u(r)));
        heat.define_density(|r| (geometry.get(r) > 1).then(|| temperature(r)));
        heat.define_populations(|r| first_order_all::<f64, D3Q7>(temperature(r), &u(r)));
        heat.initialize();
        (heat, geometry)
    };
    let fluid = |l: &SuperLattice<f64, D3Q7>, geometry: &SuperGeometry| {
        let mut h = Hash::default();
        for r in l.spec().iter().filter(|&r| geometry.get(r) == 1) {
            let pops = l.populations(r).unwrap();
            pops.as_ref().iter().for_each(|&v| h.add(v));
        }
        h.0
    };
    let (mut heat, geometry) = build([1; 3], Order::Upstream);
    let mut cells = g.all("h");
    let mut stats = g.all("stat");
    let last = g.all("heat").count() as i64 - 1;
    assert_eq!(last, 20);
    for line in g.all("heat") {
        let step = line.int(0);
        if step > 0 {
            heat.step_with_statistics();
            let (s, want) = (heat.statistics(), stats.next().unwrap());
            let want = [want.real(1), want.real(2), want.real(3)];
            let got = [s.average_rho, s.average_energy, s.max_u];
            assert_bits(&format!("{unit} statistics {step}"), &got, &want);
        }
        if step == 1 || step == last {
            for r in heat.spec().iter() {
                let what = format!("{unit} step {step} cell {r:?}");
                let pops = heat.populations(r).unwrap();
                let want = cells.next().unwrap().reals();
                if geometry.get(r) == 1 {
                    assert_bits(&what, pops.as_ref(), &want);
                } else {
                    assert_eq!(pops.as_ref(), &want[..], "{what}");
                }
            }
        }
        assert_eq!(fluid(&heat, &geometry), line.bits(1), "{unit}: step {step}");
    }
    let run = |parts| {
        let (mut l, geometry) = build(parts, Order::Deterministic);
        (0..12).for_each(|_| l.step_with_statistics());
        (fluid(&l, &geometry), l.statistics())
    };
    let one = run([1; 3]);
    for parts in [[2, 1, 1], [2, 2, 2]] {
        assert_eq!(run(parts), one, "{unit} on {parts:?} blocks");
    }
}
