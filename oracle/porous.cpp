// SPDX-License-Identifier: GPL-3.0-or-later
// The homogenised method for porous and moving bodies: BGK that pulls the fluid towards the
// velocity of the solid. Single collisions, and a periodic box in lock-step.
#include "common.h"

#include "fsi/dynamics.h"

using namespace olb;
using namespace oracle;

template <typename D>
using Hlbm = dynamics::Tuple<T, D, momenta::BulkTuple, equilibria::SecondOrder, collision::BGK, forcing::fsi::HLBM>;

template <typename D>
void collide(const std::string& dir, const std::string& name) {
  using DYN = Hlbm<D>;
  constexpr int DIM = D::d;
  Golden g(dir, "porous/" + name + "/hlbm");
  Rng rng{0x706f726fULL};
  g.key("dq").i(DIM).i(D::q).end();
  for (int sample = 0; sample < 24; ++sample) {
    ParametersOfDynamicsD<DYN> params;
    const T omega = rng.range(0.55, 1.95), porosity = sample % 8 == 0 ? T(sample % 16 == 0) : rng.range(0, 1);
    params.template set<descriptors::OMEGA>(omega);
    FullCellD<T, D, DYN> cell;
    T u[3], solid[3];
    for (T& c : u) c = rng.range(-0.08, 0.08);
    for (T& c : solid) c = rng.range(-0.08, 0.08);
    const T rho = rng.range(0.9, 1.1);
    for (int i = 0; i < D::q; ++i)
      cell[i] = equilibrium<D>::secondOrder(i, rho, u) + descriptors::t<T, D>(i) * rng.range(-0.1, 0.1);
    cell.template setField<descriptors::POROSITY>(porosity);
    cell.template setField<descriptors::VELOCITY>(Vector<T, DIM>(solid));
    g.key("sample").r(omega).r(porosity);
    for (int d = 0; d < 3; ++d) g.r(d < DIM ? solid[d] : 0);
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

template <typename D, unsigned DIM = D::d>
void box(const std::string& dir, const std::string& name, Vector<int, DIM> size) {
  Golden g(dir, "porous/" + name + "/box");
  const T omega = 1.3;
  CuboidDecomposition<T, DIM> cuboids(Vector<T, DIM>(T(0)), T(1), size, 1);
  cuboids.setPeriodicity(Vector<bool, DIM>(true));
  HeuristicLoadBalancer<T> balancer(cuboids);
  SuperGeometry<T, DIM> geometry(cuboids, balancer, 3);
  geometry.rename(0, 1);
  geometry.communicate();
  UnitConverter<T, D> converter(1., 1., 1., 1., (1. / omega - 0.5) / 3., 1.);
  SuperLattice<T, D> lattice(converter, geometry);
  dynamics::set<Hlbm<D>>(lattice, geometry.getMaterialIndicator(1));
  lattice.template setParameter<descriptors::OMEGA>(omega);
  auto& bl = lattice.getBlock(0);
  auto position = [](LatticeR<DIM> l) { return Vector<int, 3>(l[0], l[1], DIM == 3 ? l[DIM - 1] : 0); };
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    const auto p = position(l);
    auto field = [&](int k) { return at(p[0], p[1], p[2], k); };
    T u[3], solid[3];
    for (int d = 0; d < 3; ++d) {
      u[d] = T(-0.05) + T(0.1) * field(1 + d);
      solid[d] = T(-0.05) + T(0.1) * field(4 + d);
    }
    auto cell = bl.get(l);
    for (int i = 0; i < D::q; ++i) cell[i] = equilibrium<D>::secondOrder(i, T(0.99) + T(0.02) * field(0), u);
    cell.template setField<descriptors::POROSITY>(field(7) < 0.5 ? T(1) : field(8));
    cell.template setField<descriptors::VELOCITY>(Vector<T, DIM>(solid));
  });
  lattice.initialize();
  g.key("dq").i(DIM).i(D::q).end();
  g.key("size").i(size[0]).i(size[1]).i(DIM == 3 ? size[DIM - 1] : 1).end();
  g.key("omega").r(omega).end();
  for (int iT = 0; iT <= 20; ++iT) {
    if (iT > 0) lattice.collideAndStream();
    Hash h;
    bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
      auto cell = bl.get(l);
      for (int i = 0; i < D::q; ++i) h.add(cell[i]);
    });
    g.key("step").i(iT).x(h.h).end();
  }
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const std::string dir = argv[1];
  using D2 = descriptors::D2Q9<descriptors::POROSITY, descriptors::VELOCITY>;
  using D3 = descriptors::D3Q19<descriptors::POROSITY, descriptors::VELOCITY>;
  collide<D2>(dir, "d2q9");
  collide<D3>(dir, "d3q19");
  box<D2>(dir, "d2q9", Vector<int, 2>(12, 9));
  box<D3>(dir, "d3q19", Vector<int, 3>(8, 7, 6));
  return 0;
}
