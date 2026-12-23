// SPDX-License-Identifier: GPL-3.0-or-later
// A free surface: a column of liquid collapses in a closed box and a drop falls next to it.
// Without surface tension: upstream's curvature is derived from FluidX3D, whose licence does
// not fit, so nothing of it may enter this project.
#include "common.h"

using namespace olb;
using namespace oracle;

template <typename D, unsigned DIM = D::d>
void box(const std::string& dir, const std::string& name, Vector<int, DIM> size, int steps) {
  using Kind = FreeSurface::Type;
  Golden g(dir, "surface/" + name + "/collapse");
  const T omega = 1.6, gravity = 1e-3;
  CuboidDecomposition<T, DIM> cuboids(Vector<T, DIM>(T(0)), T(1), size, 1);
  HeuristicLoadBalancer<T> balancer(cuboids);
  SuperGeometry<T, DIM> geometry(cuboids, balancer, 3);
  geometry.rename(0, 2);
  geometry.rename(2, 1, Vector<int, DIM>(1));
  geometry.communicate();
  UnitConverter<T, D> converter(1., 1., 1., 1., (1. / omega - 0.5) / 3., 1.);
  SuperLattice<T, D> lattice(converter, geometry);
  dynamics::set<ForcedBGKdynamics<T, D>>(lattice, geometry.getMaterialIndicator(1));
  boundary::set<boundary::BounceBack>(lattice, geometry, 2);
  lattice.template setParameter<descriptors::OMEGA>(omega);
  auto& bl = lattice.getBlock(0);
  auto solid = [&](LatticeR<DIM> l) {
    for (unsigned d = 0; d < DIM; ++d)
      if (l[d] == 0 || l[d] == size[d] - 1) return true;
    return false;
  };
  auto liquid = [&](LatticeR<DIM> l) {
    if (solid(l)) return false;
    const int z = DIM == 3 ? l[DIM - 1] : 4;
    if (3 * l[0] <= size[0] && 2 * l[1] <= size[1]) return true;
    const int dx = 10 * l[0] - 7 * size[0], dy = 10 * l[1] - 7 * size[1], dz = 10 * (z - 4);
    return dx * dx + dy * dy + dz * dz <= 600;
  };
  T u[3] = {0, 0, 0};
  bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    auto cell = bl.get(l);
    cell.iniEquilibrium(T(1), u);
    Kind kind = Kind::Gas;
    if (solid(l)) kind = Kind::Solid;
    else if (liquid(l)) kind = Kind::Fluid;
    else
      for (int i = 1; i < D::q; ++i)
        if (liquid(l + descriptors::c<D>(i))) kind = Kind::Interface;
    const T fill = kind == Kind::Gas ? 0 : kind == Kind::Interface ? 0.5 : 1;
    cell.template setField<FreeSurface::CELL_TYPE>(kind);
    cell.template setField<FreeSurface::CELL_FLAGS>(FreeSurface::Flags::None);
    cell.template setField<FreeSurface::EPSILON>(fill);
    cell.template setField<FreeSurface::MASS>(fill);
    Vector<T, DIM> force(T(0));
    if (!solid(l)) force[1] = -gravity;
    cell.template setField<descriptors::FORCE>(force);
  });
  using Setup = std::conditional_t<DIM == 2, FreeSurface2DSetup<T, D>, FreeSurface3DSetup<T, D>>;
  Setup setup(lattice);
  setup.addPostProcessor();
  lattice.template setParameter<FreeSurface::DROP_ISOLATED_CELLS>(true);
  lattice.template setParameter<FreeSurface::TRANSITION>(1e-3);
  lattice.template setParameter<FreeSurface::LONELY_THRESHOLD>(1.0);
  lattice.template setParameter<FreeSurface::HAS_SURFACE_TENSION>(false);
  lattice.template setParameter<FreeSurface::SURFACE_TENSION_PARAMETER>(0.);
  FreeSurface::initialize(lattice);
  lattice.initialize();
  g.key("dq").i(DIM).i(D::q).end();
  g.key("size").i(size[0]).i(size[1]).i(DIM == 3 ? size[DIM - 1] : 1).end();
  g.key("omega").r(omega).end();
  g.key("gravity").r(gravity).end();
  for (int iT = 0; iT <= steps; ++iT) {
    if (iT > 0) lattice.collideAndStream();
    if (iT % 5 != 0) continue;
    Hash h;
    int count[5] = {};
    bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
      if (solid(l)) return;
      auto cell = bl.get(l);
      ++count[int(cell.template getField<FreeSurface::CELL_TYPE>())];
      h.add(cell.template getField<FreeSurface::MASS>());
      h.add(cell.template getField<FreeSurface::EPSILON>());
      for (int i = 0; i < D::q; ++i) h.add(cell[i]);
    });
    g.key("step").i(iT).i(count[0]).i(count[1]).i(count[2]).x(h.h).end();
  }
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const std::string dir = argv[1];
  using namespace FreeSurface;
  using D2 = descriptors::D2Q9<descriptors::FORCE, MASS, EPSILON, CELL_TYPE, CELL_FLAGS, TEMP_MASS_EXCHANGE,
                               PREVIOUS_VELOCITY, HAS_INTERFACE_NBRS>;
  using D3 = descriptors::D3Q19<descriptors::FORCE, MASS, EPSILON, CELL_TYPE, CELL_FLAGS, TEMP_MASS_EXCHANGE,
                                PREVIOUS_VELOCITY, HAS_INTERFACE_NBRS>;
  box<D2>(dir, "d2q9", Vector<int, 2>(30, 24), 400);
  box<D3>(dir, "d3q19", Vector<int, 3>(16, 14, 9), 200);
  return 0;
}
