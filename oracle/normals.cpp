// SPDX-License-Identifier: GPL-3.0-or-later
// Discrete-normal classification on random material fields.
#include "common.h"

using namespace olb;
using namespace oracle;

/// Material field number `kind`: unions of random boxes (fluid), rim (wall) and noise.
template <int D>
std::vector<int> material_field(int kind, int n) {
  Rng rng{static_cast<std::uint64_t>(1000 * D + kind)};
  const int nz = D == 3 ? n : 1;
  std::vector<int> fluid(n * n * nz, 0), mat(n * n * nz, 0);
  auto id = [&](int x, int y, int z) { return (x * n + y) * nz + z; };
  const int boxes = 3 + 3 * kind;
  for (int b = 0; b < boxes; ++b) {
    int lo[3]{}, hi[3]{};
    for (int d = 0; d < 3; ++d) {
      lo[d] = 2 + static_cast<int>(rng.next() % (n - 6));
      hi[d] = lo[d] + 2 + static_cast<int>(rng.next() % 6);
      if (hi[d] > n - 3) hi[d] = n - 3;
    }
    if (D == 2) { lo[2] = 0; hi[2] = 0; }
    for (int x = lo[0]; x <= hi[0]; ++x)
      for (int y = lo[1]; y <= hi[1]; ++y)
        for (int z = lo[2]; z <= hi[2]; ++z) fluid[id(x, y, z)] = 1;
  }
  for (int x = 0; x < n; ++x)
    for (int y = 0; y < n; ++y)
      for (int z = 0; z < nz; ++z) {
        int m = fluid[id(x, y, z)];
        if (!m) {
          for (int i = -1; i <= 1; ++i)
            for (int j = -1; j <= 1; ++j)
              for (int k = -1; k <= 1; ++k) {
                const int a = x + i, b = y + j, c = z + k;
                if (a < 0 || b < 0 || c < 0 || a >= n || b >= n || c >= nz) continue;
                if (fluid[id(a, b, c)]) m = 2;
              }
        }
        // odd kinds: 3 % of the cells are replaced by a random material
        if (kind % 2 == 1 && rng.next() % 100 < 3) m = static_cast<int>(rng.next() % 3);
        mat[id(x, y, z)] = m;
      }
  return mat;
}

template <int D>
void classify(const std::string& dir, int n) {
  Golden g(dir, D == 2 ? "geometry/normals2d" : "geometry/normals3d");
  const int nz = D == 3 ? n : 1;
  g.key("dq").i(D).i(0).end();
  for (int kind = 0; kind < 6; ++kind) {
    const auto mat = material_field<D>(kind, n);
    Vector<T, D> origin(T(0));
    CuboidDecomposition<T, D> cuboids(origin, T(1), Vector<int, D>(n), 1);
    HeuristicLoadBalancer<T> balancer(cuboids);
    SuperGeometry<T, D> geometry(cuboids, balancer, 3);
    auto& block = geometry.getBlockGeometry(0);
    auto id = [&](LatticeR<D> l) { return (l[0] * n + l[1]) * nz + (D == 3 ? l[D - 1] : 0); };
    block.forCoreSpatialLocations([&](LatticeR<D> l) { block.set(l, mat[id(l)]); });
    auto fluid = geometry.getMaterialIndicator(1);
    auto outside = geometry.getMaterialIndicator(0);
    g.key("field").i(kind).i(n).end();
    g.key("material");
    for (int m : mat) g.i(m);
    g.end();
    g.key("normal");
    block.forCoreSpatialLocations([&](LatticeR<D> l) {
      auto [type, normal] = computeBoundaryTypeAndNormal(fluid->getBlockIndicatorF(0), outside->getBlockIndicatorF(0), l);
      // code = type * 27 + (nx+1)*9 + (ny+1)*3 + (nz+1)
      const int z = D == 3 ? normal[D - 1] : 0;
      g.i(static_cast<int>(type) * 27 + (normal[0] + 1) * 9 + (normal[1] + 1) * 3 + z + 1);
    });
    g.end();
  }
}

/// Material number after every step of two typical geometry set-ups
template <int D>
void operations(const std::string& dir) {
  Golden g(dir, D == 2 ? "geometry/ops2d" : "geometry/ops3d");
  const T dx = 0.1;
  Vector<T, D> extent(T(1)), origin(T(0));
  extent[0] = 2.;
  std::unique_ptr<IndicatorF<T, D>> domain, inflow, outflow, solid;
  Vector<T, D> slab = extent, out(T(0));
  slab[0] = 0.25 * dx;
  out[0] = 2. - dx / 4;
  if constexpr (D == 2) {
    domain.reset(new IndicatorCuboid2D<T>(extent, origin));
    inflow.reset(new IndicatorCuboid2D<T>(slab, origin));
    outflow.reset(new IndicatorCuboid2D<T>(slab, out));
    solid.reset(new IndicatorCircle2D<T>({0.83, 0.47}, 0.21));
  } else {
    domain.reset(new IndicatorCuboid3D<T>(extent, origin));
    inflow.reset(new IndicatorCuboid3D<T>(slab, origin));
    outflow.reset(new IndicatorCuboid3D<T>(slab, out));
    solid.reset(new IndicatorSphere3D<T>({0.83, 0.47, 0.52}, 0.27));
  }
  CuboidDecomposition<T, D> cuboids(*domain, dx, 1);
  HeuristicLoadBalancer<T> balancer(cuboids);
  SuperGeometry<T, D> geometry(cuboids, balancer, 3);
  auto& block = geometry.getBlockGeometry(0);
  const auto n = block.getExtent();
  g.key("size").i(n[0]).i(n[1]).i(D == 3 ? n[D - 1] : 1).end();
  auto dump = [&](const char* label) {
    geometry.communicate();
    g.key("after").s(label);
    block.forCoreSpatialLocations([&](LatticeR<D> l) { g.i(block.get(l)); });
    g.end();
  };
  geometry.rename(0, 2);
  dump("fill");
  geometry.rename(2, 1, LatticeR<D>(1));
  dump("shrink");
  geometry.rename(2, 3, 1, *inflow);
  dump("inflow");
  geometry.rename(2, 4, 1, *outflow);
  dump("outflow");
  geometry.rename(1, 5, *solid);
  dump("solid");
  geometry.clean(false);
  dump("clean");
  geometry.innerClean(false);
  dump("inner_clean");
  g.key("errors").i(geometry.checkForErrors(false)).end();
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  classify<2>(argv[1], 24);
  classify<3>(argv[1], 18);
  operations<2>(argv[1]);
  operations<3>(argv[1]);
  return 0;
}
