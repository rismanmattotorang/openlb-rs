// SPDX-License-Identifier: GPL-3.0-or-later
// Two-phase flow: the pseudopotential model of Shan and Chen for one fluid, and the
// free-energy model for two fluids. Single collisions, and periodic boxes in lock-step.
// Compiled once per dimension: -DORACLE_DIM=2 | 3
#include "common.h"

using namespace olb;
using namespace oracle;

constexpr int DIM = ORACLE_DIM;
#if ORACLE_DIM == 2
using SC = descriptors::D2Q9<descriptors::VELOCITY, descriptors::FORCE, descriptors::EXTERNAL_FORCE,
                             descriptors::STATISTIC>;
using FE = descriptors::D2Q9<descriptors::CHEM_POTENTIAL, descriptors::FORCE>;
using Chemical = ChemicalPotentialCoupling2D;
using ForceCoupling = ForceCoupling2D;
const std::string NAME = "phases/d2q9/";
#else
using SC = descriptors::D3Q19<descriptors::VELOCITY, descriptors::FORCE, descriptors::EXTERNAL_FORCE,
                              descriptors::STATISTIC>;
using FE = descriptors::D3Q19<descriptors::CHEM_POTENTIAL, descriptors::FORCE>;
using Chemical = ChemicalPotentialCoupling3D;
using ForceCoupling = ForceCoupling3D;
const std::string NAME = "phases/d3q19/";
#endif
using Loc = Vector<int, 3>;

Loc at3(LatticeR<DIM> l) { return {l[0], l[1], DIM == 3 ? l[DIM - 1] : 0}; }

/// The field that carries the velocity into the collision
template <typename D, typename DYN, typename FIELD>
void collide(const std::string& dir, const char* model) {
  Golden g(dir, NAME + model);
  Rng rng{0x70686173ULL};
  g.key("dq").i(DIM).i(D::q).end();
  for (int sample = 0; sample < 24; ++sample) {
    ParametersOfDynamicsD<DYN> params;
    const T omega = rng.range(0.55, 1.95), gamma = rng.range(0.2, 2.0);
    const T potential = rng.range(-0.05, 0.05);
    params.template set<descriptors::OMEGA>(omega);
    if constexpr (DYN::parameters::template contains<collision::FreeEnergy::GAMMA>())
      params.template set<collision::FreeEnergy::GAMMA>(gamma);
    FullCellD<T, D, DYN> cell;
    T u[3], force[3];
    for (T& c : u) c = rng.range(-0.08, 0.08);
    for (T& c : force) c = rng.range(-1e-3, 1e-3);
    const T rho = rng.range(0.5, 1.5);
    for (int i = 0; i < D::q; ++i)
      cell[i] = equilibrium<D>::secondOrder(i, rho, u) + descriptors::t<T, D>(i) * rng.range(-0.1, 0.1);
    cell.template setField<FIELD>(Vector<T, DIM>(u));
    if constexpr (D::template provides<descriptors::CHEM_POTENTIAL>())
      cell.template setField<descriptors::CHEM_POTENTIAL>(potential);
    else
      cell.template setField<descriptors::FORCE>(Vector<T, DIM>(force));
    g.key("sample").r(omega).r(gamma).r(potential);
    for (int d = 0; d < 3; ++d) g.r(d < DIM ? u[d] : 0);
    for (int d = 0; d < 3; ++d) g.r(d < DIM ? force[d] : 0);
    g.end();
    g.key("in");
    for (int i = 0; i < D::q; ++i) g.r(cell[i]);
    g.end();
    auto stat = typename DYN::CollisionO().apply(cell, params);
    g.key("out");
    for (int i = 0; i < D::q; ++i) g.r(cell[i]);
    g.end();
    g.key("stat").r(stat.rho).r(stat.uSqr).end();
  }
}

template <typename D>
void dump(Golden& g, const char* step, const char* cells, int iT, bool full, BlockLattice<T, D>& bl) {
  Hash h;
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    auto cell = bl.get(l);
    for (int i = 0; i < D::q; ++i) h.add(cell[i]);
  });
  g.key(step).i(iT).x(h.h).end();
  if (!full) return;
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    auto cell = bl.get(l);
    g.key(cells);
    for (int i = 0; i < D::q; ++i) g.r(cell[i]);
    g.end();
  });
}

template <typename D>
void share(SuperLattice<T, D>& l, auto stage, auto field) {
  auto& communicator = l.getCommunicator(stage);
  communicator.template requestField<typename decltype(field)::type>();
  communicator.requestOverlap(l.getOverlap());
  communicator.exchangeRequests();
}

#if ORACLE_DIM == 2
const Vector<int, 2> SIZE(12, 9);
#else
const Vector<int, 3> SIZE(8, 7, 6);
#endif

struct Box {
  CuboidDecomposition<T, DIM> cuboids;
  HeuristicLoadBalancer<T> balancer;
  SuperGeometry<T, DIM> geometry;
  Box() : cuboids(Vector<T, DIM>(T(0)), T(1), SIZE, 1), balancer(periodic(cuboids)), geometry(cuboids, balancer, 3) {
    geometry.rename(0, 1);
    geometry.communicate();
  }
  static CuboidDecomposition<T, DIM>& periodic(CuboidDecomposition<T, DIM>& c) {
    c.setPeriodicity(Vector<bool, DIM>(true));
    return c;
  }
};

void header(Golden& g) {
  g.key("dq").i(DIM).i(FE::q).end();
  g.key("size").i(SIZE[0]).i(SIZE[1]).i(DIM == 3 ? SIZE[DIM - 1] : 1).end();
}

template <typename POTENTIAL>
void shanChen(const std::string& dir, const char* name, T strength, T low, T high,
              std::function<void(SuperLattice<T, SC>&)> more) {
  Golden g(dir, NAME + name);
  header(g);
  const T omega = 1.1;
  const T external[3] = {T(1e-5), T(-2e-5), T(3e-5)};
  Box box;
  UnitConverter<T, SC> converter(1., 1., 1., 1., (1. / omega - 0.5) / 3., 1.);
  SuperLattice<T, SC> lattice(converter, box.geometry);
  dynamics::set<ForcedShanChenBGKdynamics<T, SC, momenta::ExternalVelocityTuple>>(
      lattice, box.geometry.getMaterialIndicator(1));
  using COUPLING = ShanChenForcedSingleComponentPostProcessor<T, SC, POTENTIAL>;
  lattice.template addPostProcessor<stage::PreCoupling>(meta::id<RhoStatistics>());
  lattice.template addPostProcessor<stage::Coupling>(meta::id<COUPLING>{});
  share(lattice, stage::Coupling{}, meta::id<descriptors::STATISTIC>{});
  lattice.template setParameter<typename COUPLING::G>(strength);
  lattice.template setParameter<typename COUPLING::RHO0>(T(1));
  lattice.template setParameter<typename COUPLING::OMEGA>(omega);
  lattice.template setParameter<descriptors::OMEGA>(omega);
  more(lattice);
  auto& bl = lattice.getBlock(0);
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    const Loc p = at3(l);
    const T rho = low + (high - low) * at(p[0], p[1], p[2], 0);
    const T still[3] = {0, 0, 0};
    auto cell = bl.get(l);
    for (int i = 0; i < SC::q; ++i) cell[i] = equilibrium<SC>::secondOrder(i, rho, still);
    cell.template setField<descriptors::VELOCITY>(Vector<T, DIM>(still));
    cell.template setField<descriptors::FORCE>(Vector<T, DIM>(still));
    cell.template setField<descriptors::EXTERNAL_FORCE>(Vector<T, DIM>(external));
  });
  lattice.initialize();
  g.key("omega").r(omega).end();
  g.key("range").r(low).r(high).end();
  g.key("external").r(external[0]).r(external[1]).r(DIM == 3 ? external[2] : 0).end();
  dump(g, "step", "f", 0, false, bl);
  for (int iT = 1; iT <= 20; ++iT) {
    lattice.collideAndStream();
    lattice.executePostProcessors(stage::PreCoupling());
    lattice.executePostProcessors(stage::Coupling());
    dump(g, "step", "f", iT, iT == 1 || iT == 20, bl);
  }
}

void freeEnergy(const std::string& dir) {
  Golden g(dir, NAME + "free_energy_box");
  header(g);
  const T omega = 0.9, alpha = 1.5, kappa1 = 0.0075, kappa2 = 0.005, gamma = 0.8;
  Box box;
  UnitConverter<T, FE> converter(1., 1., 1., 1., (1. / omega - 0.5) / 3., 1.);
  SuperLattice<T, FE> flow(converter, box.geometry), order(converter, box.geometry);
  dynamics::set<ForcedBGKdynamics<T, FE>>(flow, box.geometry.getMaterialIndicator(1));
  dynamics::set<FreeEnergyBGKdynamics<T, FE>>(order, box.geometry.getMaterialIndicator(1));
  flow.template setParameter<descriptors::OMEGA>(omega);
  order.template setParameter<descriptors::OMEGA>(omega);
  order.template setParameter<collision::FreeEnergy::GAMMA>(gamma);
  SuperLatticeCoupling chemical(Chemical{}, names::A{}, flow, names::B{}, order);
  chemical.template setParameter<Chemical::ALPHA>(alpha);
  chemical.template setParameter<Chemical::KAPPA1>(kappa1);
  chemical.template setParameter<Chemical::KAPPA2>(kappa2);
  SuperLatticeCoupling force(ForceCoupling{}, names::A{}, order, names::B{}, flow);
  auto& bf = flow.getBlock(0);
  auto& bo = order.getBlock(0);
  bf.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    const Loc p = at3(l);
    const T still[3] = {0, 0, 0};
    const T rho = T(0.99) + T(0.02) * at(p[0], p[1], p[2], 0);
    const T phi = T(-0.8) + T(1.6) * at(p[0], p[1], p[2], 1);
    auto a = bf.get(l);
    auto b = bo.get(l);
    for (int i = 0; i < FE::q; ++i) {
      a[i] = equilibrium<FE>::secondOrder(i, rho, still);
      b[i] = equilibrium<FE>::secondOrder(i, phi, still);
    }
    for (auto* c : {&a, &b}) {
      c->template setField<descriptors::FORCE>(Vector<T, DIM>(still));
      c->template setField<descriptors::CHEM_POTENTIAL>(T(0));
    }
  });
  flow.initialize();
  order.initialize();
  // the halos that the couplings read
  share(flow, stage::PostCoupling{}, meta::id<descriptors::POPULATION>{});
  share(order, stage::PostCoupling{}, meta::id<descriptors::POPULATION>{});
  share(flow, stage::PreCoupling{}, meta::id<descriptors::CHEM_POTENTIAL>{});
  share(order, stage::PreCoupling{}, meta::id<descriptors::CHEM_POTENTIAL>{});
  g.key("omega").r(omega).end();
  g.key("parameters").r(alpha).r(kappa1).r(kappa2).r(gamma).end();
  dump(g, "flow", "f", 0, false, bf);
  dump(g, "order", "h", 0, false, bo);
  for (int iT = 1; iT <= 20; ++iT) {
    flow.collideAndStream();
    order.collideAndStream();
    flow.getCommunicator(stage::PostCoupling()).communicate();
    order.getCommunicator(stage::PostCoupling()).communicate();
    chemical.apply();
    flow.getCommunicator(stage::PreCoupling()).communicate();
    order.getCommunicator(stage::PreCoupling()).communicate();
    force.apply();
    dump(g, "flow", "f", iT, iT == 1 || iT == 20, bf);
    dump(g, "order", "h", iT, iT == 1 || iT == 20, bo);
  }
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const std::string dir = argv[1];
  collide<SC, ForcedShanChenBGKdynamics<T, SC, momenta::ExternalVelocityTuple>, descriptors::VELOCITY>(dir, "shan_chen");
  collide<FE, FreeEnergyBGKdynamics<T, FE>, descriptors::FORCE>(dir, "free_energy");
  shanChen<interaction::ShanChen94>(dir, "shan_chen_94", T(-120), T(199), T(201), [](auto&) {});
  shanChen<interaction::CarnahanStarling>(dir, "carnahan_starling", T(-1), T(0.05), T(0.35), [](auto& l) {
    l.template setParameter<interaction::CarnahanStarling::G>(T(-1));
    l.template setParameter<interaction::CarnahanStarling::A>(T(1));
    l.template setParameter<interaction::CarnahanStarling::B>(T(4));
    l.template setParameter<interaction::CarnahanStarling::T>(T(0.7));
  });
  freeEnergy(dir);
  return 0;
}
