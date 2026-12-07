#pragma once
/// Radial kernels of DES-XFF (Donchev et al., arXiv:2611.41399, SI section
/// III) and the Cartesian interaction tensors built from them.
///
/// Every DES-XFF pair term has the form of SI Eq. 5,
///
///   U_ij = sum_n sum_m [(-1)^|n| q^i_n / n!] [q^j_m / m!] T_{n+m}(R),
///   T_tuv(R) = d^t/dX^t d^u/dY^u d^v/dZ^v F(|R|),   R = r_j - r_i,
///
/// with one radial kernel F per term: diffuse electrostatics (SI Eq. 6),
/// exchange (SI Eq. 7) or damped dispersion (SI III.C). Multipole components
/// are primitive Cartesian moments (no traceless projection, no 1/n! folded
/// in) in occ's hermite_index order, ranks 0-3, 20 of them.
///
/// The tensor recursion (McMurchie-Davidson) needs only D_m = d^m F / ds^m,
/// s = r^2 / 2. A kernel is written once on Jet, a truncated Taylor series in
/// s, which yields every D_m exactly. The arithmetic deliberately follows
/// klasp's radial kernels operation for operation, so that the two codes
/// agree to rounding.
#include <array>
#include <cmath>
#include <occ/core/linear_algebra.h>
#include <occ/ints/rints.h>

namespace occ::desxff {

using occ::ints::hermite_index;
using occ::ints::nhermsum;

/// Components of one atom's set: ranks 0-3.
inline constexpr int kSetSize = 20;
using Set = std::array<double, kSetSize>;

/// Truncated Taylor series c_0..c_{N-1} of a function of s about s0.
template <int N> struct Jet {
  double c[N] = {};

  static Jet constant(double v) {
    Jet j;
    j.c[0] = v;
    return j;
  }
  /// The variable s itself, at s0.
  static Jet variable(double s0) {
    Jet j;
    j.c[0] = s0;
    if (N > 1)
      j.c[1] = 1;
    return j;
  }
  /// d^m f / ds^m at s0.
  double derivative(int m) const {
    double f = 1;
    for (int k = 2; k <= m; ++k)
      f *= k;
    return c[m] * f;
  }
};

template <int N> Jet<N> operator+(Jet<N> a, const Jet<N> &b) {
  for (int k = 0; k < N; ++k)
    a.c[k] += b.c[k];
  return a;
}
template <int N> Jet<N> operator-(Jet<N> a, const Jet<N> &b) {
  for (int k = 0; k < N; ++k)
    a.c[k] -= b.c[k];
  return a;
}
template <int N> Jet<N> operator-(Jet<N> a) {
  for (int k = 0; k < N; ++k)
    a.c[k] = -a.c[k];
  return a;
}
template <int N> Jet<N> operator*(double s, Jet<N> a) {
  for (int k = 0; k < N; ++k)
    a.c[k] *= s;
  return a;
}
template <int N> Jet<N> operator+(double s, Jet<N> a) {
  a.c[0] += s;
  return a;
}
template <int N> Jet<N> operator-(double s, const Jet<N> &a) {
  return s + (-a);
}
template <int N> Jet<N> operator*(const Jet<N> &a, const Jet<N> &b) {
  Jet<N> r;
  for (int i = 0; i < N; ++i)
    for (int j = 0; i + j < N; ++j)
      r.c[i + j] += a.c[i] * b.c[j];
  return r;
}
template <int N> Jet<N> inverse(const Jet<N> &a) {
  Jet<N> r;
  const double inv0 = 1.0 / a.c[0];
  r.c[0] = inv0;
  for (int k = 1; k < N; ++k) {
    double v = 0;
    for (int j = 1; j <= k; ++j)
      v += a.c[j] * r.c[k - j];
    r.c[k] = -v * inv0;
  }
  return r;
}
template <int N> Jet<N> operator/(const Jet<N> &a, const Jet<N> &b) {
  return a * inverse(b);
}
template <int N> Jet<N> exp(const Jet<N> &a) {
  // r' = a' r, coefficient by coefficient
  Jet<N> r;
  r.c[0] = std::exp(a.c[0]);
  for (int k = 1; k < N; ++k) {
    double v = 0;
    for (int j = 1; j <= k; ++j)
      v += j * a.c[j] * r.c[k - j];
    r.c[k] = v * (1.0 / k);
  }
  return r;
}
template <int N> Jet<N> sqrt(const Jet<N> &a) {
  // r^2 = a
  Jet<N> r;
  r.c[0] = std::sqrt(a.c[0]);
  const double half_inv = 0.5 / r.c[0];
  for (int k = 1; k < N; ++k) {
    double v = a.c[k];
    for (int j = 1; j < k; ++j)
      v -= r.c[j] * r.c[k - j];
    r.c[k] = v * half_inv;
  }
  return r;
}
template <int N> Jet<N> pow_int(const Jet<N> &a, int p) {
  if (p <= 0)
    return Jet<N>::constant(1.0);
  Jet<N> r = a;
  for (int i = 1; i < p; ++i)
    r = r * a;
  return r;
}

namespace kernels {

/// Relative width difference below which two widths are treated as equal:
/// the unequal forms lose accuracy to cancellation as the widths meet. klasp
/// uses the same switch, and the mean width in the equal form; that is an
/// O(delta^2) ~ 1e-8 relative approximation the paper does not make.
inline constexpr double kEqualWidth = 1e-4;

/// Electrostatics between two exponential charge clouds of widths wi, wj
/// (SI Eq. 6); a width <= 0 is a point charge.
template <int N> Jet<N> electrostatic(const Jet<N> &r, double wi, double wj) {
  const Jet<N> inv_r = inverse(r);
  if (wi <= 0 && wj <= 0)
    return inv_r;
  if (wi <= 0 || wj <= 0) {
    const double w = wi > 0 ? wi : wj;
    return inv_r * (1.0 - (1.0 + (0.5 / w) * r) * exp((-1.0 / w) * r));
  }
  if (std::abs(wi - wj) <= kEqualWidth * (wi + wj)) {
    const double w = 0.5 * (wi + wj);
    const Jet<N> x = (1.0 / w) * r;
    const Jet<N> poly = 1.0 + (11.0 / 16.0) * x + (3.0 / 16.0) * (x * x) +
                        (1.0 / 48.0) * (x * x * x);
    return inv_r * (1.0 - poly * exp(-x));
  }
  auto f = [&](double u, double v) {
    const double d = v * v - u * u;
    return (u * u * u * u * (3 * v * v - u * u) / (d * d * d)) +
           (u * u * u / (2 * d * d)) * r;
  };
  return inv_r * (1.0 - f(wi, wj) * exp((-1.0 / wi) * r) -
                  f(wj, wi) * exp((-1.0 / wj) * r));
}

/// Exchange-repulsion (SI Eq. 7).
template <int N> Jet<N> exchange(const Jet<N> &r, double wi, double wj) {
  if (std::abs(wi - wj) <= kEqualWidth * (wi + wj))
    return exp((-2.0 / (wi + wj)) * r);
  return (exp((-1.0 / wj) * r) - exp((-1.0 / wi) * r)) /
         ((1.0 / wi - 1.0 / wj) * r);
}

/// Damped dispersion (SI section III.C), x = r / w, w = (wi + wj) / 2:
/// -[1 / (x^6 + a6^6) + 1 / (x^8 + a8^8)].
template <int N>
Jet<N> dispersion(const Jet<N> &r, double wi, double wj, double a6 = 1.0,
                  double a8 = 1.0) {
  const Jet<N> x2 = pow_int((2.0 / (wi + wj)) * r, 2);
  const Jet<N> x6 = x2 * x2 * x2;
  return -(inverse(x6 + Jet<N>::constant(a6 * a6 * a6 * a6 * a6 * a6)) +
           inverse(x6 * x2 +
                   Jet<N>::constant(a8 * a8 * a8 * a8 * a8 * a8 * a8 * a8)));
}

} // namespace kernels

/// D_0..D_{N-1} of `kernel` (a callable Jet<N>(const Jet<N>& r)) at r.
template <int N, typename Kernel>
std::array<double, N> kernel_derivatives(double r, Kernel kernel) {
  const Jet<N> s = Jet<N>::variable(0.5 * r * r);
  const Jet<N> f = kernel(sqrt(2.0 * s));
  std::array<double, N> D{};
  for (int m = 0; m < N; ++m)
    D[m] = f.derivative(m);
  return D;
}

/// D_m of 1/r: (-1)^m (2m - 1)!! / r^(2m + 1).
template <int N> std::array<double, N> coulomb_derivatives(double r) {
  std::array<double, N> D{};
  const double inv_r2 = 1.0 / (r * r);
  double c = 1.0 / r;
  for (int m = 0; m < N; ++m) {
    D[m] = c;
    c *= -(2 * m + 1) * inv_r2;
  }
  return D;
}

/// T_tuv, t + u + v <= MaxOrder, in hermite_index order, from the radial
/// derivatives D_0..D_MaxOrder (occ::mults::compute_interaction_tensor is the
/// same recursion with 1/r's D_m built in; every DES-XFF kernel needs its
/// own): the McMurchie-Davidson recursion
///   R^(m)_000 = D_m,  R^(m)_{t+1,u,v} = t R^(m+1)_{t-1,u,v} + X R^(m+1)_{tuv}
/// (likewise u with Y, v with Z), T = R^(0).
template <int MaxOrder>
void kernel_tensor(double Rx, double Ry, double Rz, const double *D,
                   double *T) {
  constexpr int nsz = nhermsum(MaxOrder);
  constexpr int num_aux = MaxOrder + 1;
  double R[num_aux * nsz];
  for (int m = 0; m < num_aux; ++m)
    R[m * nsz + hermite_index(0, 0, 0)] = D[m];
  for (int t = 0; t < MaxOrder; ++t)
    for (int m = 0; m < MaxOrder - t; ++m) {
      double v = Rx * R[(m + 1) * nsz + hermite_index(t, 0, 0)];
      if (t > 0)
        v += t * R[(m + 1) * nsz + hermite_index(t - 1, 0, 0)];
      R[m * nsz + hermite_index(t + 1, 0, 0)] = v;
    }
  for (int t = 0; t <= MaxOrder; ++t)
    for (int u = 0; u < MaxOrder - t; ++u)
      for (int m = 0; m < MaxOrder - t - u; ++m) {
        double v = Ry * R[(m + 1) * nsz + hermite_index(t, u, 0)];
        if (u > 0)
          v += u * R[(m + 1) * nsz + hermite_index(t, u - 1, 0)];
        R[m * nsz + hermite_index(t, u + 1, 0)] = v;
      }
  for (int t = 0; t <= MaxOrder; ++t)
    for (int u = 0; u <= MaxOrder - t; ++u)
      for (int v = 0; v < MaxOrder - t - u; ++v)
        for (int m = 0; m < MaxOrder - t - u - v; ++m) {
          double w = Rz * R[(m + 1) * nsz + hermite_index(t, u, v)];
          if (v > 0)
            w += v * R[(m + 1) * nsz + hermite_index(t, u, v - 1)];
          R[m * nsz + hermite_index(t, u, v + 1)] = w;
        }
  for (int i = 0; i < nsz; ++i)
    T[i] = R[i];
}

/// Order of the tensor two rank-3 sets need for an energy (6) and its
/// gradient (one more).
inline constexpr int kPairOrder = 7;
inline constexpr int kPairTensorSize = nhermsum(kPairOrder);

/// SI Eq. 5 for two lab-frame sets, given T at R = r_j - r_i. (Not
/// occ::mults::contract_ranked: that takes rank-4 CartesianMultipole and
/// InteractionTensor<Order> layouts, and copying each pair's sets into them
/// would cost more than the contraction; its index tables are shared.)
double contract(const Set &qi, const Set &qj, const double *T);

using PairTensor = std::array<double, kPairTensorSize>;

/// T at R from a kernel's D_0..D_kPairOrder.
inline PairTensor pair_tensor(const Vec3 &R,
                              const std::array<double, kPairOrder + 1> &D) {
  PairTensor T;
  kernel_tensor<kPairOrder>(R.x(), R.y(), R.z(), D.data(), T.data());
  return T;
}

/// T of `kernel` at R.
template <typename Kernel>
PairTensor pair_tensor(const Vec3 &R, Kernel kernel) {
  return pair_tensor(R, kernel_derivatives<kPairOrder + 1>(R.norm(), kernel));
}

/// SI Eq. 5 for two sets through `kernel` at R = r_j - r_i.
template <typename Kernel>
double pair_energy(const Set &qi, const Set &qj, const Vec3 &R, Kernel kernel) {
  return contract(qi, qj, pair_tensor(R, kernel).data());
}

/// The set with every component above `rank` zeroed.
inline Set truncated(Set s, int rank) {
  for (int k = nhermsum(rank); k < kSetSize; ++k)
    s[k] = 0.0;
  return s;
}

} // namespace occ::desxff
