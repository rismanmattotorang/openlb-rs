// SPDX-License-Identifier: GPL-3.0-or-later
// P2: the closed box of bench_p1.cpp spread over MPI processes, one cuboid each. Wall time:
// waiting for the others is what is measured.
#include "common.h"

using namespace olb;

#ifdef __APPLE__
// OpenLB sends std::uint64_t, which is `unsigned long long` here, and has these two functions
// for the `unsigned long` of Linux only.
namespace olb::singleton {
template <>
void MpiManager::receive<unsigned long long>(unsigned long long* data, int count, int from, int tag,
                                             MPI_Comm comm) {
  MPI_Status status;
  MPI_Recv(data, count, MPI_UNSIGNED_LONG_LONG, from, tag, comm, &status);
}
template <>
void MpiManager::sendInit<unsigned long long>(unsigned long long* data, int count, int to, MPI_Request* request,
                                              int tag, MPI_Comm comm) {
  MPI_Send_init(data, count, MPI_UNSIGNED_LONG_LONG, to, tag, comm, request);
}
}  // namespace olb::singleton
#endif

template <typename V>
void bench(int n, int steps, const char* label) {
  using D = descriptors::D3Q19<>;
  auto& mpi = singleton::mpi();
  Vector<V, 3> origin(V(0));
  CuboidDecomposition<V, 3> cuboids(origin, V(1), Vector<int, 3>(n), mpi.getSize());
  HeuristicLoadBalancer<V> balancer(cuboids);
  SuperGeometry<V, 3> geometry(cuboids, balancer, 1);
  for (int iC = 0; iC < balancer.size(); ++iC) {
    auto& block = geometry.getBlockGeometry(iC);
    const auto at = cuboids.get(balancer.glob(iC)).getOrigin();
    block.forCoreSpatialLocations([&](LatticeR<3> l) {
      bool wall = false;
      for (int d = 0; d < 3; ++d) {
        const int r = int(std::lround(at[d])) + l[d];
        wall = wall || r == 0 || r == n - 1;
      }
      block.set(l, wall ? 2 : 1);
    });
  }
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
  for (int round = 0; round < 5; ++round) {
    const double t0 = MPI_Wtime();
    for (int i = 0; i < steps; ++i) lattice.collideAndStream();
    best = std::max(best, double(n) * n * n * steps / (MPI_Wtime() - t0) / 1e6);
  }
  if (mpi.isMainProcessor())
    std::printf("RESULT openlb-simd %s/%d %d %d %.3f\n", label, mpi.getSize(), n, steps, best);
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const int n = std::atoi(argv[1]), steps = std::atoi(argv[2]);
  bench<double>(n, steps, "f64");
  bench<float>(n, steps, "f32");
  return 0;
}
