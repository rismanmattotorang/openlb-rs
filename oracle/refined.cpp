// SPDX-License-Identifier: GPL-3.0-or-later
// A finer grid in a part of a periodic box, coupled after M. Rohde et al., in lock-step.
#include "common.h"

using namespace olb;
using namespace oracle;

template <typename D, unsigned DIM = D::d>
void box(const std::string& dir, const std::string& name, Vector<int, DIM> size, Vector<int, DIM> from,
         Vector<int, DIM> to) {
  Golden g(dir, "refined/" + name + "/box");
  const T tau = 0.56;
  Cuboid<T, DIM> mother(Vector<T, DIM>(T(0)), T(1), size);
  // the refined part has to be a block of its own on the coarse grid
  auto coarse = std::make_unique<CuboidDecomposition<T, DIM>>(mother, 1);
  coarse->cuboids().clear();
  int refined = -1;
  Vector<int, DIM> k(0);
  for (int n = 0; n < (DIM == 3 ? 27 : 9); ++n) {
    k[0] = n % 3;
    k[1] = (n / 3) % 3;
    if constexpr (DIM == 3) k[2] = n / 9;
    Vector<T, DIM> origin;
    Vector<int, DIM> extent;
    for (unsigned d = 0; d < DIM; ++d) {
      const int cut[4] = {0, from[d], to[d], size[d]};
      origin[d] = cut[k[d]];
      extent[d] = cut[k[d] + 1] - cut[k[d]];
    }
    if (k == Vector<int, DIM>(1)) refined = coarse->size();
    coarse->cuboids().push_back(Cuboid<T, DIM>(origin, T(1), extent));
  }
  coarse->setPeriodicity(Vector<bool, DIM>(true));
  auto fineMother = mother;
  fineMother.refineCellCentered(2);
  auto fine = std::make_unique<CuboidDecomposition<T, DIM>>(fineMother, 1);
  fine->cuboids().clear();
  auto part = coarse->get(refined);
  part.refineCellCentered(2);
  fine->cuboids().push_back(part);

  coarse->buildNeighborCache(3);
  auto coarseBalancer = std::make_unique<HeuristicLoadBalancer<T>>(*coarse);
  auto fineBalancer = std::make_unique<RefinedLoadBalancer<T, DIM>>(*coarse, *coarseBalancer, *fine);
  std::vector<std::unique_ptr<CuboidDecomposition<T, DIM>>> decompositions;
  decompositions.push_back(std::move(coarse));
  decompositions.push_back(std::move(fine));
  std::vector<std::unique_ptr<LoadBalancer<T>>> balancers;
  balancers.push_back(std::move(coarseBalancer));
  balancers.push_back(std::move(fineBalancer));
  RefinedMesh<T, DIM> mesh(std::move(decompositions), std::move(balancers));
  RefinedGeometry<T, DIM> geometry(mesh);
  RefinedLattice<T, D> lattice(mesh);
  lattice.setUnitConverter(UnitConverter<T, D>(1., 1., 1., 1., (tau - 0.5) / 3., 1.));

  auto place = [](LatticeR<DIM> l, Vector<int, DIM> o, int shift) {
    return Vector<int, 3>(l[0] + o[0] + shift, l[1] + o[1], DIM == 3 ? l[DIM - 1] + o[DIM - 1] : 0);
  };
  auto origin = [&](int level, int iC) {
    Vector<int, DIM> o(0);
    if (level == 0) {
      const auto r = mesh.getLevel(0).getCuboidDecomposition().get(iC).getOrigin();
      for (unsigned d = 0; d < DIM; ++d) o[d] = int(std::lround(r[d]));
    }
    return o;
  };
  g.key("dq").i(DIM).i(D::q).end();
  for (auto& [what, v] : {std::pair{"size", size}, {"from", from}, {"to", to}}) g.key(what).i(v[0]).i(v[1]).i(DIM == 3 ? v[DIM - 1] : 1).end();
  for (int level = 0; level < 2; ++level) {
    auto& l = lattice.getLevel(level);
    geometry.getLevel(level).rename(0, 1);
    dynamics::set<BGKdynamics<T, D>>(l, geometry.getLevel(level).getMaterialIndicator(1));
    const T omega = l.getUnitConverter().getLatticeRelaxationFrequency();
    g.key("omega").r(omega).end();
    l.template setParameter<descriptors::OMEGA>(omega);
    for (int iC = 0; iC < l.getLoadBalancer().size(); ++iC) {
      auto& b = l.getBlock(iC);
      const auto o = origin(level, l.getLoadBalancer().glob(iC));
      b.forCoreSpatialLocations([&](LatticeR<DIM> r) {
        const auto p = place(r, o, 100 * level);
        T u[3];
        for (int d = 0; d < 3; ++d) u[d] = T(-0.03) + T(0.06) * at(p[0], p[1], p[2], 1 + d);
        auto cell = b.get(r);
        for (int i = 0; i < D::q; ++i) cell[i] = equilibrium<D>::secondOrder(i, T(0.995) + T(0.01) * at(p[0], p[1], p[2], 0), u);
      });
    }
    l.initialize();
  }
  lattice.initialize(geometry, {1});
  auto record = [&](int iT) {
    for (int level = 0; level < 2; ++level) {
      auto& l = lattice.getLevel(level);
      Hash h;
      Vector<int, DIM> end = size;
      if (level == 1) end = 2 * (to - from);
      // every cell that collides, in the order of the grid
      for (int x = 0; x < end[0]; ++x)
        for (int y = 0; y < end[1]; ++y)
          for (int z = 0; z < (DIM == 3 ? end[DIM - 1] : 1); ++z) {
            Vector<int, DIM> p;
            p[0] = x;
            p[1] = y;
            if constexpr (DIM == 3) p[2] = z;
            bool inside = true, rim = false;
            for (unsigned d = 0; d < DIM; ++d) {
              inside &= p[d] >= from[d] && p[d] < to[d];
              rim |= p[d] < 2 || p[d] >= end[d] - 2;
            }
            if (level == 0 ? inside : rim) continue;
            for (int iC = 0; iC < l.getLoadBalancer().size(); ++iC) {
              const auto o = origin(level, l.getLoadBalancer().glob(iC));
              auto& b = l.getBlock(iC);
              LatticeR<DIM> r = p - o;
              bool own = true;
              for (unsigned d = 0; d < DIM; ++d) own &= r[d] >= 0 && r[d] < b.getExtent()[d];
              if (!own) continue;
              auto cell = b.get(r);
              for (int i = 0; i < D::q; ++i) h.add(cell[i]);
            }
          }
      g.key(level == 0 ? "coarse" : "fine").i(iT).x(h.h).end();
    }
  };
  record(0);
  for (int iT = 1; iT <= 20; ++iT) {
    refinement::rohde::executeStep(lattice, 0, iT, [](unsigned, std::size_t) {});
    record(iT);
  }
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  box<descriptors::D2Q9<>>(argv[1], "d2q9", Vector<int, 2>(16, 12), Vector<int, 2>(5, 4), Vector<int, 2>(11, 9));
  box<descriptors::D3Q19<>>(argv[1], "d3q19", Vector<int, 3>(12, 11, 10), Vector<int, 3>(3, 4, 3), Vector<int, 3>(8, 8, 7));
  return 0;
}
