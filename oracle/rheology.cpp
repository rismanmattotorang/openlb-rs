// SPDX-License-Identifier: GPL-3.0-or-later
// Record-replay of generalised Newtonian collisions. The relaxation frequency of a cell is a
// field: each collision reads the one of the step before and writes its own.
#include "common.h"

using namespace olb;
using namespace oracle;
template <typename D>
using CarreauM = CarreauYasudaBGKdynamics<T, D>;
template <typename D>
using CarreauForcedM = CarreauYasudaForcedBGKdynamics<T, D>;
template <typename D>
using CassonM = CassonBGKdynamics<T, D>;
template <typename D>
using CassonForcedM = CassonForcedBGKdynamics<T, D>;
template <typename D>
using PowerLawM = PowerLawBGKdynamics<T, D>;
template <typename D>
using PowerLawForcedM = PowerLawForcedBGKdynamics<T, D>;
template <typename D>
using HerschelBulkleyM = PowerLawHerschelBulkleyBGKdynamics<T, D>;
template <typename D>
using HerschelBulkleyForcedM = PowerLawHerschelBulkleyForcedBGKdynamics<T, D>;

template <typename D, template <typename> typename DYN, bool FORCED>
void record(const std::string& dir, const std::string& lattice, const std::string& model) {
  using Dyn = DYN<D>;
  Golden g(dir, "rheology/" + lattice + "/" + model);
  constexpr int q = D::q, d = D::d;
  Rng rng{0x72686f6c6f6779ULL};
  g.key("dq").i(d).i(q).end();
  for (int sample = 0; sample < 24; ++sample) {
    ParametersOfDynamicsD<Dyn> params;
    const T omega = rng.range(0.7, 1.9);
    // the order is the one of the fields of each model in olb-dynamics
    T p[5]{};
    auto draw = [&](int k, T lo, T hi) { return p[k] = rng.range(lo, hi); };
    if constexpr (Dyn::parameters::template contains<visco::MU_ZERO>()) {
      params.template set<visco::MU_ZERO>(draw(0, 0.05, 0.3));
      params.template set<visco::MU_INF>(draw(1, 0.005, 0.02));
      params.template set<visco::LAMBDA>(draw(2, 10., 1000.));
      params.template set<visco::N>(draw(3, 0.2, 0.9));
      params.template set<visco::A>(draw(4, 0.6, 2.));
    } else if constexpr (Dyn::parameters::template contains<visco::K_ZERO>()) {
      params.template set<visco::K_ZERO>(draw(0, 0.001, 0.02));
      params.template set<visco::K_ONE>(draw(1, 0.1, 0.4));
    } else {
      params.template set<powerlaw::M>(draw(0, 0.005, 0.05));
      params.template set<powerlaw::N>(draw(1, 0.4, 1.6));
      params.template set<powerlaw::YIELD_STRESS>(draw(2, 1e-5, 1e-3));
      params.template set<powerlaw::SHEAR_RATE_MIN>(draw(3, 1e-6, 1e-2));
      params.template set<powerlaw::OMEGA_MIN>(T(0.4));
      params.template set<powerlaw::OMEGA_MAX>(T(1.95));
    }

    FullCellD<T, D, Dyn> cell;
    const T rho = rng.range(0.95, 1.05);
    T u[3]{};
    for (int k = 0; k < 3; ++k) u[k] = rng.range(-0.08, 0.08);
    const T uSqr = util::normSqr<T, d>(u);
    for (int i = 0; i < q; ++i) {
      const T t = descriptors::t<T, D>(i);
      cell[i] = equilibrium<D>::secondOrder(i, rho, u, uSqr) + t * rng.range(-0.1, 0.1);
    }
    T f3[3]{};
    if constexpr (FORCED) {
      Vector<T, d> force;
      for (int k = 0; k < d; ++k) force[k] = f3[k] = rng.range(-1e-3, 1e-3);
      cell.template setField<descriptors::FORCE>(force);
    }
    cell.template setField<descriptors::OMEGA>(omega);

    g.key("sample").r(omega).r(f3[0]).r(f3[1]).r(f3[2]);
    for (T v : p) g.r(v);
    g.end();
    g.key("in");
    for (int i = 0; i < q; ++i) g.r(cell[i]);
    g.end();
    auto stat = typename Dyn::CollisionO().apply(cell, params);
    g.key("out");
    for (int i = 0; i < q; ++i) g.r(cell[i]);
    g.end();
    g.key("stat").r(stat.rho).r(stat.uSqr).r(cell.template getField<descriptors::OMEGA>()).end();
  }
}

template <typename D, typename F>
void all(const std::string& dir, const std::string& l) {
  record<D, CarreauM, false>(dir, l, "carreau_yasuda");
  record<D, CassonM, false>(dir, l, "casson");
  record<D, PowerLawM, false>(dir, l, "power_law");
  record<D, HerschelBulkleyM, false>(dir, l, "herschel_bulkley");
  record<F, CarreauForcedM, true>(dir, l, "forced_carreau_yasuda");
  record<F, CassonForcedM, true>(dir, l, "forced_casson");
  record<F, PowerLawForcedM, true>(dir, l, "forced_power_law");
  record<F, HerschelBulkleyForcedM, true>(dir, l, "forced_herschel_bulkley");
}

int main(int, char** argv) {
  using namespace descriptors;
  all<D2Q9<OMEGA>, D2Q9<OMEGA, FORCE>>(argv[1], "d2q9");
  all<D3Q19<OMEGA>, D3Q19<OMEGA, FORCE>>(argv[1], "d3q19");
  all<D3Q27<OMEGA>, D3Q27<OMEGA, FORCE>>(argv[1], "d3q27");
  return 0;
}
