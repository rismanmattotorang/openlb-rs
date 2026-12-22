// SPDX-License-Identifier: GPL-3.0-or-later
// openlb-rs numerical oracle: shared helpers for the golden-data recorders.
//
// These programs link against an UNMODIFIED OpenLB checkout. They are built by
// `cargo xtask oracle build` with -DDISABLE_CSE and -ffp-contract=off so that the
// operation order is the one written in the OpenLB headers.
#pragma once
#include <olb.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#ifndef OLB_UPSTREAM_COMMIT
#define OLB_UPSTREAM_COMMIT "unknown"
#endif

namespace oracle {

using T = double;

/// SplitMix64. Reimplemented identically in olb-testkit; no libm is involved.
inline std::uint64_t mix(std::uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    const std::uint64_t r = mix(state);
    state += 0x9e3779b97f4a7c15ULL;
    return r;
  }
  /// Uniform in [0,1) with 53 random bits
  double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double range(double lo, double hi) { return lo + (hi - lo) * unit(); }
};

/// Position-keyed uniform value in [0,1)
inline double at(int x, int y, int z, int k) {
  std::uint64_t h = mix(static_cast<std::uint64_t>(x + 64));
  h = mix(h ^ static_cast<std::uint64_t>(y + 64));
  h = mix(h ^ static_cast<std::uint64_t>(z + 64));
  h = mix(h ^ static_cast<std::uint64_t>(k));
  return static_cast<double>(h >> 11) * 0x1.0p-53;
}

inline std::uint64_t bits(double v) {
  std::uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  return b;
}

/// Word-wise FNV-1a over IEEE-754 bit patterns
struct Hash {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  void add(double v) { h = (h ^ bits(v)) * 0x100000001b3ULL; }
};

/// Writer for the `olb-golden 1` text format (documented in tests/golden/README.md)
class Golden {
  std::FILE* f_;

public:
  Golden(const std::string& dir, const std::string& unit) {
    std::string name = unit;
    for (char& c : name) {
      if (c == '/') c = '-';
    }
    const std::string path = dir + "/" + name + ".golden";
    f_ = std::fopen(path.c_str(), "w");
    if (!f_) {
      std::fprintf(stderr, "cannot write %s\n", path.c_str());
      std::exit(2);
    }
    std::fprintf(f_, "olb-golden 1\nunit %s\nupstream %s\ncompiler gcc-%d.%d\n", unit.c_str(),
                 OLB_UPSTREAM_COMMIT, __GNUC__, __GNUC_MINOR__);
  }
  ~Golden() {
    std::fprintf(f_, "eof\n");
    std::fclose(f_);
  }
  Golden(const Golden&) = delete;
  Golden& key(const char* k) { std::fputs(k, f_); return *this; }
  Golden& i(long long v) { std::fprintf(f_, " %lld", v); return *this; }
  Golden& s(const char* v) { std::fprintf(f_, " %s", v); return *this; }
  Golden& x(std::uint64_t v) { std::fprintf(f_, " %016llx", (unsigned long long)v); return *this; }
  Golden& r(double v) { return x(bits(v)); }
  void end() { std::fputc('\n', f_); }
};

}  // namespace oracle
