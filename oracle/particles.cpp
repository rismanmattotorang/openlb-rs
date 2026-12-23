// SPDX-License-Identifier: GPL-3.0-or-later
// Small spheres carried by a resting flow field: interpolation, Stokes drag and velocity
// Verlet. The lattice and the physical units are the same.
#include "common.h"

using namespace olb;
using namespace oracle;
using namespace olb::particles;
using namespace olb::descriptors;

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  using D = D3Q19<>;
  using P = PARTICLE_DESCRIPTOR<3, GENERAL_TMP<3>, MOBILITY_VERLET_NO_ANGLE<3>, FORCING_SUBGRID<3>,
                                PHYSPROPERTIES_SUBGRID<3>, DYNBEHAVIOUR_BASIC>;
  Golden g(argv[1], "particles/d3q19/stokes");
  const Vector<int, 3> size(9, 8, 7);
  const T omega = 1.1, nu = (1. / omega - 0.5) / 3.;
  CuboidDecomposition<T, 3> cuboids(Vector<T, 3>(T(0)), T(1), size, 1);
  HeuristicLoadBalancer<T> balancer(cuboids);
  SuperGeometry<T, 3> geometry(cuboids, balancer, 3);
  geometry.rename(0, 1);
  UnitConverter<T, D> converter(1., 1., 1., 1., nu, 1.);
  SuperLattice<T, D> lattice(converter, geometry);
  olb::dynamics::set<BGKdynamics<T, D>>(lattice, geometry.getMaterialIndicator(1));
  auto& block = lattice.getBlock(0);
  block.forCoreSpatialLocations([&](LatticeR<3> l) {
    T u[3];
    for (int d = 0; d < 3; ++d) u[d] = T(-0.05) + T(0.1) * at(l[0], l[1], l[2], 1 + d);
    auto cell = block.get(l);
    for (int i = 0; i < D::q; ++i) cell[i] = equilibrium<D>::secondOrder(i, T(0.99) + T(0.02) * at(l[0], l[1], l[2], 0), u);
  });
  lattice.initialize();
  g.key("size").i(size[0]).i(size[1]).i(size[2]).end();
  g.key("viscosity").r(converter.getPhysViscosity()).end();
  Rng rng{0x70617274ULL};
  for (int k = 0; k < 12; ++k) {
    ParticleSystem<T, P> system;
    system.extend();
    auto p = system.get(0);
    Vector<T, 3> x, v;
    for (int d = 0; d < 3; ++d) {
      x[d] = rng.range(2, size[d] - 3);
      v[d] = rng.range(-0.05, 0.05);
    }
    const T radius = rng.range(0.01, 0.3), mass = rng.range(0.001, 0.2);
    p.template setField<GENERAL, POSITION>(x);
    p.template setField<MOBILITY, VELOCITY>(v);
    p.template setField<MOBILITY, ACCELERATION_STRD>(Vector<T, 3>(T(0)));
    p.template setField<PHYSPROPERTIES, RADIUS>(radius);
    p.template setField<PHYSPROPERTIES, MASS>(mass);
    p.template setField<DYNBEHAVIOUR, ACTIVE>(true);
    g.key("particle").r(radius).r(mass);
    for (int d = 0; d < 3; ++d) g.r(x[d]);
    for (int d = 0; d < 3; ++d) g.r(v[d]);
    g.end();
    BlockLatticeStokesDragForce<T, D, P, false> drag(block, geometry.getBlockGeometry(0), system, converter,
                                                     Vector<T, 3>(T(0)), Vector<T, 3>(size));
    for (int step = 0; step < 10; ++step) {
      p.template setField<FORCING, FORCE>(Vector<T, 3>(T(0)));
      T none[3]{};
      drag.evaluate(none, p, 0);
      const Vector<T, 3> force = p.template getField<FORCING, FORCE>();
      olb::particles::dynamics::velocityVerletTranslation(p, T(1), T(1), force * (1. / mass));
      x = p.template getField<GENERAL, POSITION>();
      v = p.template getField<MOBILITY, VELOCITY>();
      g.key("step").i(step);
      for (int d = 0; d < 3; ++d) g.r(force[d]);
      for (int d = 0; d < 3; ++d) g.r(x[d]);
      for (int d = 0; d < 3; ++d) g.r(v[d]);
      g.end();
    }
  }
  return 0;
}
