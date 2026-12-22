// SPDX-License-Identifier: GPL-3.0-or-later
// P1: lid-driven cavity3d, D3Q19 BGK, bounce-back walls, single block.
// Unlike the golden recorders this program is built with OpenLB's own CSE kernels
// and -march=native: it is the performance reference, not the bitwise one. It is compiled
// twice, for the scalar platform and for CPU_SIMD.
#include "common.h"

#include <ctime>

using namespace olb;

template <typename V>
void bench(int n, int steps, const char* label) {
  using D = descriptors::D3Q19<>;
  Vector<V, 3> origin(V(0));
  CuboidDecomposition<V, 3> cuboids(origin, V(1), Vector<int, 3>(n), 1);
  HeuristicLoadBalancer<V> balancer(cuboids);
  SuperGeometry<V, 3> geometry(cuboids, balancer, 1);
  auto& block = geometry.getBlockGeometry(0);
  block.forCoreSpatialLocations([&](LatticeR<3> l) {
    const bool wall = l[0] == 0 || l[1] == 0 || l[2] == 0 || l[0] == n - 1 || l[1] == n - 1 || l[2] == n - 1;
    block.set(l, wall ? 2 : 1);
  });
  geometry.communicate();
  geometry.updateStatistics(false);
  UnitConverter<V, D> converter(1., 1., 1., 1., 0.1, 1.);
  SuperLattice<V, D> lattice(converter, geometry);
  lattice.setStatisticsOff();
  dynamics::set<BGKdynamics<V, D>>(lattice, geometry.getMaterialIndicator(1));
  boundary::set<boundary::BounceBack>(lattice, geometry.getMaterialIndicator(2));
  lattice.template setParameter<descriptors::OMEGA>(V(1.25));
  lattice.initialize();
  for (int i = 0; i < 5; ++i) lattice.collideAndStream();
  double best = 0;
  for (int round = 0; round < 3; ++round) {
    // processor time: a busy machine interrupts both programs, but does not count
    const std::clock_t t0 = std::clock();
    for (int i = 0; i < steps; ++i) lattice.collideAndStream();
    const double s = double(std::clock() - t0) / CLOCKS_PER_SEC;
    best = std::max(best, double(n) * n * n * steps / s / 1e6);
  }
  std::printf("RESULT " ORACLE_NAME " %s %d %d %.3f\n", label, n, steps, best);
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const int n = std::atoi(argv[1]), steps = std::atoi(argv[2]);
  bench<double>(n, steps, "f64");
  bench<float>(n, steps, "f32");
  return 0;
}
