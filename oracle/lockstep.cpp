// SPDX-License-Identifier: GPL-3.0-or-later
// Lock-step recorder: small lattices, populations after every step.
// Compiled once per dimension: -DORACLE_DIM=2 | 3, and once more with -DORACLE_CURVED for
// the cases with a curved wall
#include "common.h"

using namespace olb;
using namespace oracle;

constexpr int DIM = ORACLE_DIM;
#if ORACLE_DIM == 2
using NS = descriptors::D2Q9<descriptors::FORCE>;
using OTHER = descriptors::D2Q9<descriptors::FORCE>;
#else
using NS = descriptors::D3Q19<descriptors::FORCE>;
using OTHER = descriptors::D3Q27<descriptors::FORCE>;
#endif

using Loc = Vector<int, 3>;
using MaterialMap = std::function<int(int, int, int)>;

/// Fluid predicate -> material numbers: 1 fluid, 2 wall (non-fluid touching fluid), 0 outside
MaterialMap rim(std::function<bool(int, int, int)> fluid) {
  return [fluid](int x, int y, int z) {
    if (fluid(x, y, z)) return 1;
    for (int i = -1; i <= 1; ++i)
      for (int j = -1; j <= 1; ++j)
        for (int k = (DIM == 3 ? -1 : 0); k <= (DIM == 3 ? 1 : 0); ++k)
          if (fluid(x + i, y + j, z + k)) return 2;
    return 0;
  };
}

template <typename D>
struct Setup {
  std::string name;
  Vector<int, DIM> size;
  Vector<bool, DIM> periodic;
  MaterialMap material;
  std::function<void(SuperLattice<T, D>&, SuperGeometry<T, DIM>&)> dynamics;
  int steps = 20;
  T omega = 1.3;
  bool force = false;
  /// Material 5 is a body with a curved surface: record wall distances and the force on it,
  /// and leave its own cells out, whose populations no fluid cell ever reads
  bool body = false;
  bool moving = false;
};

template <typename D>
void run(const std::string& dir, const Setup<D>& s) {
  Golden g(dir, "lockstep/" + s.name);
  Vector<T, DIM> origin(T(0));
  CuboidDecomposition<T, DIM> cuboids(origin, T(1), s.size, 1);
  cuboids.setPeriodicity(s.periodic);
  HeuristicLoadBalancer<T> balancer(cuboids);
  SuperGeometry<T, DIM> geometry(cuboids, balancer, 3);
  auto& block = geometry.getBlockGeometry(0);
  auto at3 = [](LatticeR<DIM> l) { return Loc{l[0], l[1], DIM == 3 ? l[DIM - 1] : 0}; };
  block.forCoreSpatialLocations([&](LatticeR<DIM> l) {
    const Loc p = at3(l);
    block.set(l, s.material(p[0], p[1], p[2]));
  });
  // BlockGeometry::set does not mark the overlap as stale; a no-op rename does
  geometry.rename(9, 9);
  geometry.communicate();
  geometry.updateStatistics(false);

  // dx = 1, dt = 1: lattice and physical units coincide
  UnitConverter<T, D> converter(1., 1., 1., 1., (1. / s.omega - 0.5) / descriptors::invCs2<T, D>(), 1.);
  SuperLattice<T, D> lattice(converter, geometry);
  s.dynamics(lattice, geometry);

  auto& bl = lattice.getBlock(0);
  g.key("dq").i(DIM).i(D::q).end();
  g.key("size").i(s.size[0]).i(s.size[1]).i(DIM == 3 ? s.size[DIM - 1] : 1).end();
  g.key("periodic").i(s.periodic[0]).i(s.periodic[1]).i(DIM == 3 ? s.periodic[DIM - 1] : 0).end();
  g.key("omega").r(s.omega).end();
  g.key("force").i(s.force).end();
  g.key("material");
  block.forCoreSpatialLocations([&](LatticeR<DIM> l) { g.i(block.get(l)); });
  g.end();

  // Position-keyed initial state, defined in the overlap by periodic wrapping
  bl.forSpatialLocations([&](LatticeR<DIM> l) {
    Loc p = at3(l);
    for (int d = 0; d < DIM; ++d) {
      if (s.periodic[d]) p[d] = (p[d] + s.size[d]) % s.size[d];
    }
    T u[3], f[3];
    const T rho = 0.99 + 0.02 * at(p[0], p[1], p[2], 0);
    for (int d = 0; d < 3; ++d) u[d] = -0.05 + 0.1 * at(p[0], p[1], p[2], 1 + d);
    for (int d = 0; d < 3; ++d) f[d] = -1e-4 + 2e-4 * at(p[0], p[1], p[2], 4 + d);
    auto cell = bl.get(l);
    const int m = block.get(l);
    if (m > 1) cell.defineRhoU(rho, u);
    cell.iniEquilibrium(rho, u);
    if (s.force) cell.template setField<descriptors::FORCE>(Vector<T, DIM>(f));
  });
  lattice.template setParameter<descriptors::OMEGA>(s.omega);
  lattice.template setParameter<collision::LES::SMAGORINSKY>(T(0.14));
  lattice.template setParameter<collision::TRT::MAGIC>(T(0.1875));
  lattice.initialize();

  auto dump = [&](int step, bool full) {
    lattice.setProcessingContext(ProcessingContext::Evaluation, false);
    Hash h;
    bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
      if (s.body && block.get(l) == 5) return;
      auto cell = bl.get(l);
      for (int i = 0; i < D::q; ++i) h.add(cell[i]);
    });
    g.key("step").i(step).x(h.h).end();
    if (!full) return;
    bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
      if (s.body && block.get(l) == 5) return;
      auto cell = bl.get(l);
      g.key("f");
      for (int i = 0; i < D::q; ++i) g.r(cell[i]);
      g.end();
    });
  };

  if (s.body) {
    bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
      if (block.get(l) == 5) return;
      auto cell = bl.get(l);
      g.key("q");
      for (int i = 0; i < D::q; ++i) g.r(cell.template getFieldComponent<descriptors::BOUZIDI_DISTANCE>(i));
      g.key("");
      for (int i = 0; i < D::q; ++i) g.r(s.moving ? cell.template getFieldComponent<descriptors::BOUZIDI_VELOCITY>(i) : 0);
      g.end();
    });
  }
  auto force = [&](int step) {
#if ORACLE_DIM == 2
    SuperLatticePhysBoundaryForce2D<T, D> f(lattice, geometry, 5, converter);
#else
    SuperLatticePhysBoundaryForce3D<T, D> f(lattice, geometry, 5, converter);
#endif
    T sum[3] = {0, 0, 0};
    bl.forCoreSpatialLocations([&](LatticeR<DIM> l) {
      T out[3] = {0, 0, 0};
      f.getBlockF(0)(out, l.data());
      for (int d = 0; d < DIM; ++d) sum[d] += out[d];
    });
    g.key("body").i(step).r(sum[0]).r(sum[1]).r(sum[2]).end();
  };
  dump(0, false);
  for (int step = 1; step <= s.steps; ++step) {
    // Out-of-domain overlap is vacuum. OpenLB leaves stale populations there.
    bl.forSpatialLocations([&](LatticeR<DIM> l) {
      if (!bl.isInsideCore(l)) {
        auto cell = bl.get(l);
        for (int i = 0; i < D::q; ++i) cell[i] = 0;
      }
    });
    lattice.collideAndStream();
    dump(step, step == 1 || step == s.steps);
    auto& st = lattice.getStatistics();
    g.key("stat").i(step).r(st.getAverageRho()).r(st.getAverageEnergy()).r(st.getMaxU()).end();
    if (s.body) force(step);
  }
}

template <typename D, template <typename, typename> typename DYN>
auto bulk() {
  return [](SuperLattice<T, D>& l, SuperGeometry<T, DIM>& g) { dynamics::set<DYN<T, D>>(l, g.getMaterialIndicator(1)); };
}

template <typename T_, typename D> using BgkM = BGKdynamics<T_, D>;
template <typename T_, typename D> using ConstM = ConstRhoBGKdynamics<T_, D>;
template <typename T_, typename D> using TrtM = TRTdynamics<T_, D>;
template <typename T_, typename D> using RlbM = RLBdynamics<T_, D>;
template <typename T_, typename D> using SmaM = SmagorinskyBGKdynamics<T_, D>;
template <typename T_, typename D> using ForM = ForcedBGKdynamics<T_, D>;
template <typename T_, typename D> using SmfM = SmagorinskyForcedBGKdynamics<T_, D>;

/// Rigid rotation about the axis of the body.
struct Spin : AnalyticalF<DIM, T, T> {
  Spin() : AnalyticalF<DIM, T, T>(DIM) {}
  bool operator()(T u[], const T r[]) override {
    const T cx = DIM == 2 ? 6.2 : 4.2;
    u[0] = -0.01 * (r[1] - 3.3);
    u[1] = 0.01 * (r[0] - cx);
    if constexpr (DIM == 3) u[2] = 0.005;
    return true;
  }
};

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  const std::string dir = argv[1];
#if ORACLE_DIM == 2
  const std::string p = "d2q9/";
  const Vector<int, 2> n(13, 11);
  const Vector<bool, 2> all(true, true), none(false, false), x(true, false);
  auto channel = rim([](int, int y, int) { return y > 0 && y < 10; });
  auto obstacle = rim([](int x, int y, int) { return y > 0 && y < 10 && !(x > 3 && x < 7 && y > 3 && y < 7); });
  auto box = rim([](int x, int y, int) { return x > 0 && x < 12 && y > 0 && y < 10; });
  // an L-shaped cavity: every corner orientation plus one re-entrant corner
  auto ell = rim([](int x, int y, int) { return x > 0 && x < 12 && y > 0 && y < 10 && !(x > 6 && y > 5); });
  auto ell2 = rim([](int x, int y, int) { return x > 0 && x < 12 && y > 0 && y < 10 && !(x < 6 && y < 5); });
  auto duct = [](int x, int y, int) { return (y == 0 || y == 10) ? 2 : x == 0 ? 3 : x == 12 ? 4 : 1; };
  auto ductY = [](int x, int y, int) { return (x == 0 || x == 12) ? 2 : y == 10 ? 3 : y == 0 ? 4 : 1; };
#else
  const std::string p = "d3q19/";
  const Vector<int, 3> n(9, 8, 7);
  const Vector<bool, 3> all(true, true, true), none(false, false, false), x(true, false, false);
  auto channel = rim([](int, int y, int z) { return y > 0 && y < 7 && z > 0 && z < 6; });
  auto obstacle = rim([](int x, int y, int z) { return y > 0 && y < 7 && z > 0 && z < 6 && !(x == 4 && y > 2 && y < 5 && z == 3); });
  auto box = rim([](int x, int y, int z) { return x > 0 && x < 8 && y > 0 && y < 7 && z > 0 && z < 6; });
  // box with one octant removed: external and internal edges and corners
  auto ell = rim([](int x, int y, int z) { return x > 0 && x < 8 && y > 0 && y < 7 && z > 0 && z < 6 && !(x > 4 && y > 3 && z > 3); });
  auto ell2 = rim([](int x, int y, int z) { return x > 0 && x < 8 && y > 0 && y < 7 && z > 0 && z < 6 && !(x < 4 && y < 4 && z < 3); });
  auto duct = [](int x, int y, int z) { return (y == 0 || y == 7 || z == 0 || z == 6) ? 2 : x == 0 ? 3 : x == 8 ? 4 : 1; };
  auto ductY = [](int x, int y, int z) { return (x == 0 || x == 8 || y == 0 || y == 7) ? 2 : z == 6 ? 3 : z == 0 ? 4 : 1; };
#endif
  auto fluid = [](int, int, int) { return 1; };

  using D = NS;
#ifdef ORACLE_CURVED
  // A round body that touches one wall and leaves a gap of one cell elsewhere, so that the
  // interpolation, both of its branches and all fall-backs to bounce-back occur.
#if ORACLE_DIM == 2
  static const Vector<T, 2> center(6.2, 3.3);
  static const T radius = 2.4;
  static IndicatorCircle2D<T> shape(center, radius);
  auto solid = [](int x, int y, int) { return (x - 6.2) * (x - 6.2) + (y - 3.3) * (y - 3.3) <= 2.4 * 2.4; };
  auto body = [solid](int x, int y, int z) { return solid(x, y, z) ? 5 : (y == 0 || y == 10) ? 2 : 1; };
#else
  static const Vector<T, 3> center(4.2, 3.3, 2.9);
  static const T radius = 2.1;
  static IndicatorSphere3D<T> shape(center, radius);
  auto solid = [](int x, int y, int z) {
    return (x - 4.2) * (x - 4.2) + (y - 3.3) * (y - 3.3) + (z - 2.9) * (z - 2.9) <= 2.1 * 2.1;
  };
  auto body = [solid](int x, int y, int z) { return solid(x, y, z) ? 5 : (y == 0 || y == 7 || z == 0 || z == 6) ? 2 : 1; };
#endif
  auto curved = [](auto dyn, bool moving) {
    return [=](SuperLattice<T, D>& l, SuperGeometry<T, DIM>& g) {
      dynamics::set<typename decltype(dyn)::type>(l, g.getMaterialIndicator(1));
      boundary::set<boundary::BounceBack>(l, g.getMaterialIndicator(2));
      if (moving) {
        setBouzidiBoundary<T, D, BouzidiVelocityPostProcessor>(l, g, 5, shape);
        // rotation about the z axis through the centre
        Spin u;
        setBouzidiVelocity<T, D>(l, g, 5, u);
      } else {
        setBouzidiBoundary<T, D>(l, g, 5, shape);
      }
    };
  };
  meta::id<BGKdynamics<T, D>> bgk;
  meta::id<TRTdynamics<T, D>> trt;
  run<D>(dir, {p + "bouzidi_bgk", n, x, body, curved(bgk, false), 20, 1.3, false, true});
  run<D>(dir, {p + "bouzidi_trt", n, x, body, curved(trt, false), 20, 1.7, false, true});
  run<D>(dir, {p + "bouzidi_velocity_bgk", n, x, body, curved(bgk, true), 20, 1.3, false, true, true});
#else
  run<D>(dir, {p + "periodic_bgk", n, all, fluid, bulk<D, BgkM>()});
  run<D>(dir, {p + "periodic_const_rho_bgk", n, all, fluid, bulk<D, ConstM>()});
  run<D>(dir, {p + "periodic_trt", n, all, fluid, bulk<D, TrtM>()});
  run<D>(dir, {p + "periodic_rlb", n, all, fluid, bulk<D, RlbM>()});
  run<D>(dir, {p + "periodic_smagorinsky_bgk", n, all, fluid, bulk<D, SmaM>()});
  run<D>(dir, {p + "periodic_smagorinsky_forced_bgk", n, all, fluid, bulk<D, SmfM>(), 20, 1.7, true});
  auto bounce = [](SuperLattice<T, D>& l, SuperGeometry<T, DIM>& g) {
    dynamics::set<ForcedBGKdynamics<T, D>>(l, g.getMaterialIndicator(1));
    boundary::set<boundary::BounceBack>(l, g.getMaterialIndicator(2));
  };
  run<D>(dir, {p + "channel_bounce_back_forced", n, x, channel, bounce, 20, 1.3, true});
  run<D>(dir, {p + "obstacle_bounce_back_forced", n, x, obstacle, bounce, 20, 1.3, true});

  auto velocity = [](auto bc, auto dyn) {
    return [=](SuperLattice<T, D>& l, SuperGeometry<T, DIM>& g) {
      dynamics::set<typename decltype(dyn)::type>(l, g.getMaterialIndicator(1));
      boundary::set<typename decltype(bc)::type>(l, g.getMaterialIndicator(2));
    };
  };
  using Bgk = BGKdynamics<T, D>;
  using Con = ConstRhoBGKdynamics<T, D>;
  meta::id<boundary::InterpolatedVelocity<T, D, Bgk>> interp;
  meta::id<boundary::LocalVelocity<T, D, Bgk>> local;
  meta::id<boundary::InterpolatedVelocity<T, D, Con>> interpC;
  meta::id<Bgk> bgk;
  meta::id<Con> con;
  run<D>(dir, {p + "box_interpolated_bgk", n, none, box, velocity(interp, bgk)});
  run<D>(dir, {p + "box_interpolated_const_rho_bgk", n, none, box, velocity(interpC, con)});
  run<D>(dir, {p + "box_local_bgk", n, none, box, velocity(local, bgk)});
  run<D>(dir, {p + "ell_interpolated_bgk", n, none, ell, velocity(interp, bgk)});
  run<D>(dir, {p + "ell_local_bgk", n, none, ell2, velocity(local, bgk)});
  run<D>(dir, {p + "channel_interpolated_bgk", n, x, channel, velocity(interp, bgk)});

  auto open = [](auto bcV, auto bcP) {
    return [=](SuperLattice<T, D>& l, SuperGeometry<T, DIM>& g) {
      dynamics::set<BGKdynamics<T, D>>(l, g.getMaterialIndicator(1));
      boundary::set<typename decltype(bcV)::type>(l, g.getMaterialIndicator(2));
      boundary::set<typename decltype(bcV)::type>(l, g.getMaterialIndicator(3));
      boundary::set<typename decltype(bcP)::type>(l, g.getMaterialIndicator(4));
    };
  };
  meta::id<boundary::InterpolatedPressure<T, D, Bgk>> interpP;
  meta::id<boundary::LocalPressure<T, D, Bgk>> localP;
  run<D>(dir, {p + "duct_x_interpolated", n, none, duct, open(interp, interpP)});
  run<D>(dir, {p + "duct_y_interpolated", n, none, ductY, open(interp, interpP)});
  run<D>(dir, {p + "duct_x_local", n, none, duct, open(local, localP)});
  run<D>(dir, {p + "duct_y_local", n, none, ductY, open(local, localP)});
#if ORACLE_DIM == 3
  run<OTHER>(dir, {"d3q27/periodic_bgk", n, all, fluid, bulk<OTHER, BgkM>(), 5});
  run<OTHER>(dir, {"d3q27/box_local_bgk", n, none, box,
                   [](SuperLattice<T, OTHER>& l, SuperGeometry<T, 3>& g) {
                     using B = BGKdynamics<T, OTHER>;
                     dynamics::set<B>(l, g.getMaterialIndicator(1));
                     boundary::set<boundary::LocalVelocity<T, OTHER, B>>(l, g.getMaterialIndicator(2));
                   }, 10});
#endif
#endif  // ORACLE_CURVED
  return 0;
}
