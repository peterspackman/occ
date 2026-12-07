#include "detail.h"
#include <occ/desxff/kernels.h>
#include <occ/mults/cartesian_kernels.h>

namespace occ::desxff {

namespace {

// occ::mults' tables for rank <= 4 multipoles in the same hermite_index
// order: (-1)^|n| / n! and 1 / n! per component, and the component of n + m
// (and of n + m + e_x, e_y, e_z) per pair
namespace mk = occ::mults::kernel_detail;
constexpr const auto &kWeights = mk::weights4;
constexpr const auto &kAdd = mk::add_table4;
static_assert(kSetSize <= mk::WeightTable<4>::N);

} // namespace

double contract(const Set &qi, const Set &qj, const double *T) {
  double e = 0.0;
  for (int n = 0; n < kSetSize; ++n) {
    const double a = qi[n] * kWeights.sign_inv_fact[n];
    if (a == 0.0)
      continue;
    double row = 0.0;
    for (int m = 0; m < kSetSize; ++m)
      row += qj[m] * kWeights.inv_fact[m] * T[kAdd.energy[n][m]];
    e += a * row;
  }
  return e;
}

PairDerivatives contract_derivatives(const Set &qi, const Set &qj,
                                     const double *T) {
  PairDerivatives d;
  double b[kSetSize];
  for (int m = 0; m < kSetSize; ++m)
    b[m] = qj[m] * kWeights.inv_fact[m];
  for (int n = 0; n < kSetSize; ++n) {
    const double a = qi[n] * kWeights.sign_inv_fact[n];
    double row = 0.0;
    for (int m = 0; m < kSetSize; ++m) {
      const double Tnm = T[kAdd.energy[n][m]];
      row += b[m] * Tnm;
      if (a != 0.0) {
        d.vj[m] += a * kWeights.inv_fact[m] * Tnm;
        const double ab = a * b[m];
        d.dR.x() += ab * T[kAdd.force_x[n][m]];
        d.dR.y() += ab * T[kAdd.force_y[n][m]];
        d.dR.z() += ab * T[kAdd.force_z[n][m]];
      }
    }
    d.energy += a * row;
    d.vi[n] = kWeights.sign_inv_fact[n] * row;
  }
  return d;
}

} // namespace occ::desxff
