// SPDX-License-Identifier: GPL-3.0-or-later
// Advection-diffusion: single collisions, a box with prescribed temperature on all walls, and
// a heated cavity whose flow and temperature drive each other.
// Compiled once per dimension: -DORACLE_DIM=2 | 3
#include "common.h"

using namespace olb;
using namespace oracle;

constexpr int DIM = ORACLE_DIM;
#if ORACLE_DIM == 2
using NS = descriptors::D2Q9<descriptors::FORCE>;
using HEAT = descriptors::D2Q5<descriptors::VELOCITY>;
const std::string NAME = "d2q5/";
#else
using NS = descriptors::D3Q19<descriptors::FORCE>;
using HEAT = descriptors::D3Q7<descriptors::VELOCITY>;
const std::string NAME = "d3q7/";
#endif
using Loc = Vector<int, 3>;

Loc at3(LatticeR<DIM> l) { return {l[0], l[1], DIM == 3 ? l[DIM - 1] : 0}; }

template <typename DYN>
void collide(const std::string& dir, const char* model) {
  Golden g(dir, "thermal/" + NAME + model);
  Rng rng{0x68656174ULL};
  g.key("dq").i(DIM).i(HEAT::q).end();
  for (int sample = 0; sample < 24; ++sample) {
    ParametersOfDynamicsD<DYN> params;
    const T omega = rng.range(0.55, 1.95), magic = rng.range(0.05, 0.3);
    params.template set<descriptors::OMEGA>(omega);
    if constexpr (DYN::parameters::template contains<collision::TRT::MAGIC>())
      params.template set<collision::TRT::MAGIC>(magic);
    FullCellD<T, HEAT, DYN> cell;
    T u[3];
    for (T& c : u) c = rng.range(-0.08, 0.08);
    const T heat = rng.range(0.5, 1.5);
    for (int i = 0; i < HEAT::q; ++i)
      cell[i] = equilibrium<HEAT>::firstOrder(i, heat, u) + descriptors::t<T, HEAT>(i) * rng.range(-0.1, 0.1);
    cell.template setField<descriptors::VELOCITY>(Vector<T, DIM>(u));
    g.key("sample").r(omega).r(magic).r(u[0]).r(u[1]).r(DIM == 3 ? u[2] : 0).end();
    g.key("in");
    for (int i = 0; i < HEAT::q; ++i) g.r(cell[i]);
    g.end();
    auto stat = typename DYN::CollisionO().apply(cell, params);
    g.key("out");
    for (int i = 0; i < HEAT::q; ++i) g.r(cell[i]);
    g.end();
    g.key("stat").r(stat.rho).r(stat.uSqr).end();
  }
}

struct Setup {
  std::string name;
  std::function<int(int, int, int)> material;
  std::function<void(SuperLattice<T, HEAT>&, SuperGeometry<T, DIM>&)> thermal;
  /// Absent: the velocity field is prescribed and does not change
  std::function<void(SuperLattice<T, NS>&, SuperGeometry<T, DIM>&)> flow;
  /// The hash covers the cells of material 1 only. Upstream's outflow leaves zeros of either
  /// sign in the populations of its boundary cells that nothing reads.
  bool fluidOnly = false;
};

template <typename D>
void dump(Golden& g, const char* step, const char* cells, int iT, bool full, BlockLattice<T, D>& bl,
          BlockGeometry<T, DIM>* fluid = nullptr) {
  constexpr int q = D::q;
  Hash h;
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    if (fluid && fluid->get(l) != 1) return;
    auto cell = bl.get(l);
    for (int i = 0; i < q; ++i) h.add(cell[i]);
  });
  g.key(step).i(iT).x(h.h).end();
  if (!full) return;
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    auto cell = bl.get(l);
    g.key(cells);
    for (int i = 0; i < q; ++i) g.r(cell[i]);
    g.end();
  });
}

/// Out-of-domain overlap is vacuum. OpenLB leaves stale populations there.
template <typename D>
void vacuum(BlockLattice<T, D>& bl) {
  bl.forSpatialLocations([&](LatticeR<DIM> l) {
    if (bl.isInsideCore(l)) return;
    auto cell = bl.get(l);
    for (int i = 0; i < D::q; ++i) cell[i] = 0;
  });
}

void run(const std::string& dir, const Setup& s) {
  Golden g(dir, "thermal/" + NAME + s.name);
  const int steps = 20;
#if ORACLE_DIM == 2
  const Vector<int, 2> size(11, 9);
#else
  const Vector<int, 3> size(8, 7, 6);
#endif
  const T omega = 1.4, omegaHeat = 1.2;
  const T buoyancy[3] = {T(1e-4), T(8e-4), T(-2e-4)};
  Vector<T, DIM> origin(T(0));
  CuboidDecomposition<T, DIM> cuboids(origin, T(1), size, 1);
  HeuristicLoadBalancer<T> balancer(cuboids);
  SuperGeometry<T, DIM> geometry(cuboids, balancer, 3);
  auto& block = geometry.getBlockGeometry(0);
  block.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    const Loc p = at3(l);
    block.set(l, s.material(p[0], p[1], p[2]));
  });
  geometry.rename(9, 9);
  geometry.communicate();
  geometry.updateStatistics(false);

  UnitConverter<T, NS> converter(1., 1., 1., 1., (1. / omega - 0.5) / 3., 1.);
  SuperLattice<T, NS> flow(converter, geometry);
  UnitConverter<T, HEAT> converterHeat(1., 1., 1., 1., 0.1, 1.);
  SuperLattice<T, HEAT> heat(converterHeat, geometry);
  s.thermal(heat, geometry);
  if (s.flow) s.flow(flow, geometry);
  auto& bf = flow.getBlock(0);
  auto& bh = heat.getBlock(0);

  g.key("dq").i(DIM).i(HEAT::q).end();
  g.key("size").i(size[0]).i(size[1]).i(DIM == 3 ? size[DIM - 1] : 1).end();
  g.key("omega").r(omega).r(omegaHeat).end();
  g.key("buoyancy").r(buoyancy[0]).r(buoyancy[1]).r(DIM == 3 ? buoyancy[2] : 0).r(1.0).end();
  g.key("material");
  block.forCoreSpatialLocations([&](LatticeR<DIM> l) { g.i(block.get(l)); });
  g.end();

  bh.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    const Loc p = at3(l);
    T u[3], still[3] = {0, 0, 0};
    for (int d = 0; d < 3; ++d) u[d] = -0.05 + 0.1 * at(p[0], p[1], p[2], 1 + d);
    const T rho = 0.99 + 0.02 * at(p[0], p[1], p[2], 0);
    const T temperature = 0.5 + at(p[0], p[1], p[2], 7);
    const bool wall = block.get(l) > 1;
    auto warm = bh.get(l);
    warm.template setField<descriptors::VELOCITY>(Vector<T, DIM>(u));
    if (wall) warm.defineRho(temperature);
    for (int i = 0; i < HEAT::q; ++i) warm[i] = equilibrium<HEAT>::firstOrder(i, temperature, u);
    if (!s.flow) return;
    auto cell = bf.get(l);
    if (wall) cell.defineRhoU(rho, still);
    cell.iniEquilibrium(rho, wall ? still : u);
  });
  heat.template setParameter<descriptors::OMEGA>(omegaHeat);
  flow.template setParameter<descriptors::OMEGA>(omega);
  heat.template setParameter<collision::TRT::MAGIC>(T(0.25));
  heat.initialize();
  if (s.flow) flow.initialize();

  SuperLatticeCoupling coupling(NavierStokesAdvectionDiffusionCoupling{}, names::NavierStokes{}, flow,
                                names::Temperature{}, heat);
  coupling.template setParameter<NavierStokesAdvectionDiffusionCoupling::T0>(T(1));
  coupling.template setParameter<NavierStokesAdvectionDiffusionCoupling::FORCE_PREFACTOR>(
      Vector<T, DIM>(buoyancy));

  BlockGeometry<T, DIM>* fluid = s.fluidOnly ? &block : nullptr;
  dump(g, "heat", "h", 0, false, bh, fluid);
  if (s.flow) dump(g, "flow", "f", 0, false, bf);
  for (int iT = 1; iT <= steps; ++iT) {
    const bool full = iT == 1 || iT == steps;
    if (s.flow) {
      vacuum(bf);
      flow.collideAndStream();
    }
    vacuum(bh);
    heat.collideAndStream();
    if (s.flow) {
      coupling.apply();
      dump(g, "flow", "f", iT, full, bf);
    }
    dump(g, "heat", "h", iT, full, bh, fluid);
    auto& st = heat.getStatistics();
    g.key("stat").i(iT).r(st.getAverageRho()).r(st.getAverageEnergy()).r(st.getMaxU()).end();
  }
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const std::string dir = argv[1];
  using Bgk = AdvectionDiffusionBGKdynamics<T, HEAT>;
  using Trt = AdvectionDiffusionTRTdynamics<T, HEAT>;
  using Rlb = AdvectionDiffusionRLBdynamics<T, HEAT>;
  collide<Bgk>(dir, "ad_bgk");
  collide<Trt>(dir, "ad_trt");
  collide<Rlb>(dir, "ad_rlb");

#if ORACLE_DIM == 2
  const int nx = 10, ny = 8, nz = 0;
#else
  const int nx = 7, ny = 6, nz = 5;
#endif
  auto rim = [=](int x, int y, int z) {
    return x == 0 || x == nx || y == 0 || y == ny || (DIM == 3 && (z == 0 || z == nz)) ? 2 : 1;
  };
  // side walls hot and cold, everything else insulated, edges included
  auto cavity = [=](int x, int y, int z) {
    if (y == 0 || y == ny || (DIM == 3 && (z == 0 || z == nz))) return 4;
    return x == 0 ? 2 : x == nx ? 3 : 1;
  };
  auto box = [](auto dyn) {
    return [](SuperLattice<T, HEAT>& l, SuperGeometry<T, DIM>& g) {
      dynamics::set<typename decltype(dyn)::type>(l, g.getMaterialIndicator(1));
      boundary::set<boundary::AdvectionDiffusionDirichlet>(l, g.getMaterialIndicator(2));
    };
  };
  run(dir, {"box_bgk", rim, box(meta::id<Bgk>{}), nullptr});
  run(dir, {"box_trt", rim, box(meta::id<Trt>{}), nullptr});
  run(dir, {"box_rlb", rim, box(meta::id<Rlb>{}), nullptr});
  run(dir, {"cavity", cavity,
            [](SuperLattice<T, HEAT>& l, SuperGeometry<T, DIM>& g) {
              dynamics::set<Bgk>(l, g.getMaterialIndicator({1, 2, 3}));
              boundary::set<boundary::BounceBack>(l, g.getMaterialIndicator(4));
              boundary::set<boundary::AdvectionDiffusionDirichlet>(l, g.getMaterialIndicator({2, 3}));
            },
            [](SuperLattice<T, NS>& l, SuperGeometry<T, DIM>& g) {
              dynamics::set<ForcedBGKdynamics<T, NS>>(l, g.getMaterialIndicator({1, 2, 3}));
              boundary::set<boundary::BounceBack>(l, g.getMaterialIndicator(4));
              boundary::set<boundary::LocalVelocity>(l, g.getMaterialIndicator({2, 3}));
            }});
#if ORACLE_DIM == 3
  // A fixed temperature at x = 0, an outflow at x = nx, insulated walls around
  auto duct = [=](int x, int y, int z) {
    if (y == 0 || y == ny || z == 0 || z == nz) return 4;
    return x == 0 ? 2 : x == nx ? 3 : 1;
  };
  run(dir, {"outflow", duct,
            [](SuperLattice<T, HEAT>& l, SuperGeometry<T, DIM>& g) {
              dynamics::set<Bgk>(l, g.getMaterialIndicator({1, 2}));
              boundary::set<boundary::BounceBack>(l, g.getMaterialIndicator(4));
              boundary::set<boundary::AdvectionDiffusionDirichlet>(l, g.getMaterialIndicator(2));
              setZeroGradientBoundary<T, HEAT>(l, g.getMaterialIndicator(3));
            },
            nullptr, true});
#endif
  return 0;
}
