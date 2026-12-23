// SPDX-License-Identifier: GPL-3.0-or-later
// Generalised polynomial chaos: samples, weights, coefficients, mean and deviation.
#include "common.h"

#include "uq/uq.h"
#include "uq/uq.hh"

using namespace olb;
using namespace oracle;

T model(const std::vector<T>& x) {
  T y = std::exp(T(0.3) * x[0]);
  if (x.size() > 1) y += x[0] * x[1] + std::sin(x[1]);
  return y;
}

void record(const std::string& dir, const std::string& name, std::size_t order, std::size_t nq,
            const std::vector<uq::Distribution<T>>& inputs) {
  Golden g(dir, "uq/chaos/" + name);
  uq::GeneralizedPolynomialChaos<T> chaos(order, nq, inputs, uq::Quadrature::QuadratureMethod::WilkinsonShiftQR);
  g.key("order").i(order).i(nq).end();
  for (auto& d : inputs) g.key("input").i(d.type == uq::DistributionType::Normal).r(d.param1).r(d.param2).end();
  const auto samples = chaos.getStochasticCollocationSample();
  const auto weights = chaos.getWeightsMultiplied();
  std::vector<T> values;
  for (std::size_t k = 0; k < samples.size(); ++k) {
    g.key("sample").r(weights[k]);
    for (T x : samples[k]) g.r(x);
    g.end();
    values.push_back(model(samples[k]));
  }
  std::vector<T> coefficients;
  chaos.randomToChaos(values, coefficients);
  const auto indices = chaos.getMultiIndices();
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    g.key("coefficient").r(coefficients[i]);
    for (auto n : indices[i]) g.i(n);
    g.end();
  }
  g.key("moments").r(chaos.mean(coefficients)).r(chaos.std(coefficients)).end();
}

int main(int argc, char** argv) {
  initialize(&argc, &argv, false, false);
  using uq::normal, uq::uniform;
  record(argv[1], "uniform", 5, 8, {uniform<T>(-1, 3)});
  record(argv[1], "normal", 4, 7, {normal<T>(0.5, 0.2)});
  record(argv[1], "mixed", 3, 5, {uniform<T>(0.5, 1.5), normal<T>(-1, 0.3)});
  return 0;
}
