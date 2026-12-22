// SPDX-License-Identifier: GPL-3.0-or-later
// Descriptor tables and unit-converter values as OpenLB computes them.
#include "common.h"

using namespace olb;
using namespace oracle;

template <typename D>
void table(const std::string& dir, const char* name) {
  Golden g(dir, std::string("descriptor/") + name);
  g.key("dq").i(D::d).i(D::q).end();
  g.key("invcs2").r(descriptors::invCs2<T, D>()).end();
  for (int i = 0; i < D::q; ++i) {
    g.key("pop").i(i);
    for (int d = 0; d < 3; ++d) g.i(d < D::d ? descriptors::c<D>(i, d) : 0);
    g.i(descriptors::opposite<D>(i)).r(descriptors::t<T, D>(i)).end();
  }
}

template <typename CONV>
void unit(Golden& g, const char* label, const CONV& c) {
  g.key("converter").s(label).end();
  g.key("resolution").i(c.getResolution()).end();
  g.key("dx").r(c.getPhysDeltaX()).end();
  g.key("dt").r(c.getPhysDeltaT()).end();
  g.key("tau").r(c.getLatticeRelaxationTime()).end();
  g.key("omega").r(c.getLatticeRelaxationFrequency()).end();
  g.key("u_lattice").r(c.getCharLatticeVelocity()).end();
  g.key("c_velocity").r(c.getConversionFactorVelocity()).end();
  g.key("c_density").r(c.getConversionFactorDensity()).end();
  g.key("c_mass").r(c.getConversionFactorMass()).end();
  g.key("c_viscosity").r(c.getConversionFactorViscosity()).end();
  g.key("c_force").r(c.getConversionFactorForce()).end();
  g.key("c_pressure").r(c.getConversionFactorPressure()).end();
  g.key("lattice_time_2_5").i(c.getLatticeTime(2.5)).end();
  g.key("rho_from_pressure_0_37").r(c.getLatticeDensityFromPhysPressure(0.37)).end();
  g.key("pressure_from_rho_1_01").r(c.getPhysPressure((1.01 - 1.) / descriptors::invCs2<T, descriptors::D2Q9<>>())).end();
}

int main(int argc, char** argv) {
  const std::string dir = argv[1];
  table<descriptors::D2Q5<>>(dir, "d2q5");
  table<descriptors::D2Q9<>>(dir, "d2q9");
  table<descriptors::D3Q7<>>(dir, "d3q7");
  table<descriptors::D3Q13<>>(dir, "d3q13");
  table<descriptors::D3Q15<>>(dir, "d3q15");
  table<descriptors::D3Q19<>>(dir, "d3q19");
  table<descriptors::D3Q27<>>(dir, "d3q27");
  using D = descriptors::D2Q9<>;
  {
    Golden g(dir, "core/unitconverter");
    unit(g, "resolution_tau", UnitConverterFromResolutionAndRelaxationTime<T, D>(50, 0.8, 1., 1., 0.1, 1.));
    unit(g, "resolution_velocity", UnitConverterFromResolutionAndLatticeVelocity<T, D>(128, 0.1, 1., 1., 0.001, 1.));
    unit(g, "resolution_velocity_dim", UnitConverterFromResolutionAndLatticeVelocity<T, D>(37, 0.03, 0.013, 1.7, 1.5e-5, 1.2));
    unit(g, "direct", UnitConverter<T, D>(0.02, 0.0008, 1., 1., 0.05, 998.2));
  }
  return 0;
}
