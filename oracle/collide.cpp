// SPDX-License-Identifier: GPL-3.0-or-later
// Record-replay of single-cell collision operators. Compiled once per descriptor:
//   -DORACLE_DESCRIPTOR=D3Q19 -DORACLE_NAME='"d3q19"'
#include "common.h"

using namespace olb;
using namespace oracle;
using DESCRIPTOR = descriptors::ORACLE_DESCRIPTOR<descriptors::FORCE>;

template <typename DYN>
void record(const std::string& dir, const char* model) {
  Golden g(dir, std::string("collide/") + ORACLE_NAME + "/" + model);
  constexpr int q = DESCRIPTOR::q, d = DESCRIPTOR::d;
  Rng rng{0x6f70656e6c62ULL};
  g.key("dq").i(d).i(q).end();
  for (int sample = 0; sample < 24; ++sample) {
    const T omega = rng.range(0.55, 1.95);
    const T smago = rng.range(0.05, 0.2);
    const T magic = rng.range(0.05, 0.3);
    const T avrho = rng.range(0.98, 1.02);
    ParametersOfDynamicsD<DYN> params;
    if constexpr (DYN::parameters::template contains<descriptors::OMEGA>())
      params.template set<descriptors::OMEGA>(omega);
    if constexpr (DYN::parameters::template contains<collision::LES::SMAGORINSKY>())
      params.template set<collision::LES::SMAGORINSKY>(smago);
    if constexpr (DYN::parameters::template contains<collision::TRT::MAGIC>())
      params.template set<collision::TRT::MAGIC>(magic);
    if constexpr (DYN::parameters::template contains<statistics::AVERAGE_RHO>())
      params.template set<statistics::AVERAGE_RHO>(avrho);

    FullCellD<T, DESCRIPTOR, DYN> cell;
    // near-equilibrium populations plus noise of 10 %
    const T rho = rng.range(0.95, 1.05);
    T u[3]{};
    for (int k = 0; k < 3; ++k) u[k] = rng.range(-0.08, 0.08);
    const T uSqr = util::normSqr<T, d>(u);
    for (int i = 0; i < q; ++i) {
      const T t = descriptors::t<T, DESCRIPTOR>(i);
      cell[i] = equilibrium<DESCRIPTOR>::secondOrder(i, rho, u, uSqr) + t * rng.range(-0.1, 0.1);
    }
    Vector<T, d> force;
    T f3[3]{};
    for (int k = 0; k < 3; ++k) f3[k] = rng.range(-1e-3, 1e-3);
    for (int k = 0; k < d; ++k) force[k] = f3[k];
    cell.template setField<descriptors::FORCE>(force);

    g.key("sample").r(omega).r(smago).r(magic).r(avrho).r(f3[0]).r(f3[1]).r(f3[2]).end();
    g.key("in");
    for (int i = 0; i < q; ++i) g.r(cell[i]);
    g.end();
    auto stat = typename DYN::CollisionO().apply(cell, params);
    g.key("out");
    for (int i = 0; i < q; ++i) g.r(cell[i]);
    g.end();
    g.key("stat").r(stat.rho).r(stat.uSqr).end();
  }
}

int main(int argc, char** argv) {
  const std::string dir = argv[1];
  record<NoDynamics<T, DESCRIPTOR>>(dir, "none");
  record<BounceBack<T, DESCRIPTOR>>(dir, "bounce_back");
  record<BGKdynamics<T, DESCRIPTOR>>(dir, "bgk");
  record<ConstRhoBGKdynamics<T, DESCRIPTOR>>(dir, "const_rho_bgk");
  record<TRTdynamics<T, DESCRIPTOR>>(dir, "trt");
  record<RLBdynamics<T, DESCRIPTOR>>(dir, "rlb");
  record<SmagorinskyBGKdynamics<T, DESCRIPTOR>>(dir, "smagorinsky_bgk");
  record<ForcedBGKdynamics<T, DESCRIPTOR>>(dir, "forced_bgk");
  record<SmagorinskyForcedBGKdynamics<T, DESCRIPTOR>>(dir, "smagorinsky_forced_bgk");
  record<ForcedTRTdynamics<T, DESCRIPTOR>>(dir, "forced_trt");
  return 0;
}
