#include "ewald.h"
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <occ/core/parallel.h>

namespace occ::desxff {

namespace {
constexpr int kN = kPairOrder + 1;
constexpr double kPi = std::numbers::pi;
const double kSqrtPi = std::sqrt(kPi);

} // namespace

std::array<double, kN> erfc_derivatives(double r, double kappa) {
  // B_0 = erfc(kappa r)/r, B_n = -(1/r) dB_{n-1}/dr
  //     = [(2n - 1) B_{n-1} + (2 kappa^2)^n exp(-kappa^2 r^2)/(kappa sqrt(pi))]
  //       / r^2,
  // and D_m = (-1)^m B_m
  std::array<double, kN> D;
  const double inv_r2 = 1.0 / (r * r);
  const double g = std::exp(-kappa * kappa * r * r) / (kappa * kSqrtPi);
  double b = std::erfc(kappa * r) / r, p = 1.0;
  D[0] = b;
  for (int n = 1; n < kN; ++n) {
    p *= 2.0 * kappa * kappa;
    b = ((2 * n - 1) * b + p * g) * inv_r2;
    D[n] = (n % 2 ? -b : b);
  }
  return D;
}

std::array<double, kN> erf_derivatives(double r, double kappa) {
  std::array<double, kN> D;
  if (kappa * r >= 1.0) {
    // 1/r - erfc(kappa r)/r: no cancellation to speak of out here
    const auto C = coulomb_derivatives<kN>(r);
    const auto E = erfc_derivatives(r, kappa);
    for (int m = 0; m < kN; ++m)
      D[m] = C[m] - E[m];
    return D;
  }
  // erf(kappa r)/r = (2 kappa / sqrt(pi)) sum_k (-2 kappa^2 s)^k / (k! (2k+1))
  const double s = 0.5 * r * r, a = -2.0 * kappa * kappa;
  for (int m = 0; m < kN; ++m) {
    double am = 1.0;
    for (int k = 0; k < m; ++k)
      am *= a;
    double sum = 0.0, term = am; // a^k s^(k-m) / (k-m)!
    for (int k = m; k < m + 40; ++k) {
      sum += term / (2 * k + 1);
      term *= a * s / (k - m + 1);
    }
    D[m] = 2.0 * kappa / kSqrtPi * sum;
  }
  return D;
}

std::vector<Vec3> lattice_translations(const Mat3 &lattice, double rmax) {
  const Mat3 inv = lattice.inverse();
  int n[3];
  for (int a = 0; a < 3; ++a)
    n[a] = static_cast<int>(std::ceil(rmax * inv.row(a).norm()));
  std::vector<Vec3> out{Vec3::Zero()};
  for (int x = -n[0]; x <= n[0]; ++x)
    for (int y = -n[1]; y <= n[1]; ++y)
      for (int z = -n[2]; z <= n[2]; ++z) {
        if (x == 0 && y == 0 && z == 0)
          continue;
        const Vec3 t = lattice * Vec3(x, y, z);
        if (t.norm() < rmax)
          out.push_back(t);
      }
  return out;
}

Ewald::Ewald(const Mat3 &lattice, int num_atoms, double precision)
    : m_lattice(lattice), m_volume(std::abs(lattice.determinant())),
      m_precision(precision) {
  set_kappa(
      std::pow(std::max(num_atoms, 1) * kPi * kPi * kPi / (m_volume * m_volume),
               1.0 / 6.0));
}

void Ewald::set_kappa(double kappa) {
  m_kappa = kappa;
  const double s = std::sqrt(-std::log(m_precision));
  m_real_cutoff = s / kappa;
  const double gmax = 2.0 * kappa * s;
  // reciprocal vectors 2 pi L^-T m, one of each +-k pair
  const Mat3 B = 2.0 * kPi * m_lattice.inverse().transpose();
  m_k.clear();
  m_prefactor.clear();
  int n[3];
  for (int a = 0; a < 3; ++a)
    n[a] = static_cast<int>(
        std::ceil(gmax * m_lattice.col(a).norm() / (2.0 * kPi)));
  for (int x = 0; x <= n[0]; ++x)
    for (int y = -n[1]; y <= n[1]; ++y)
      for (int z = -n[2]; z <= n[2]; ++z) {
        if (x == 0 && (y < 0 || (y == 0 && z <= 0)))
          continue;
        const Vec3 k = B * Vec3(x, y, z);
        const double k2 = k.squaredNorm();
        if (k2 >= gmax * gmax)
          continue;
        m_k.push_back(k);
        m_prefactor.push_back(2.0 * 4.0 * kPi / m_volume *
                              std::exp(-k2 / (4.0 * kappa * kappa)) / k2);
      }
}

namespace {

/// (i k)^n / n! for every component n of a set.
std::array<std::complex<double>, kSetSize> set_basis(const Vec3 &k) {
  constexpr double inv_fact[] = {1.0, 1.0, 0.5, 1.0 / 6.0};
  constexpr std::complex<double> i_pow[] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
  double p[3][4];
  for (int x = 0; x < 3; ++x) {
    p[x][0] = 1.0;
    for (int e = 1; e < 4; ++e)
      p[x][e] = p[x][e - 1] * k[x];
  }
  std::array<std::complex<double>, kSetSize> b;
  for (int l = 0; l <= 3; ++l)
    for (int t = l; t >= 0; --t)
      for (int u = l - t; u >= 0; --u) {
        const int v = l - t - u;
        b[hermite_index(t, u, v)] = i_pow[l] * p[0][t] * p[1][u] * p[2][v] *
                                    inv_fact[t] * inv_fact[u] * inv_fact[v];
      }
  return b;
}

/// sum_n q_n (i k)^n / n! of one set.
std::complex<double> set_factor(const Set &q, const Vec3 &k) {
  const auto b = set_basis(k);
  std::complex<double> f = 0.0;
  for (int n = 0; n < kSetSize; ++n)
    f += q[n] * b[n];
  return f;
}

std::complex<double> structure_factor(const std::vector<Vec3> &r,
                                      const std::vector<Set> &q,
                                      const Vec3 &k) {
  std::complex<double> S = 0.0;
  for (size_t a = 0; a < r.size(); ++a)
    S += set_factor(q[a], k) * std::polar(1.0, k.dot(r[a]));
  return S;
}

} // namespace

double Ewald::reciprocal_energy(const std::vector<Vec3> &r,
                                const std::vector<Set> &q) const {
  // m_prefactor holds each +-k pair's 2 (4 pi / V) f(k): E = sum 1/2 pref |S|^2
  return occ::parallel::parallel_reduce(
      size_t{0}, m_k.size(), 0.0,
      [&](size_t i, double e) {
        return e +
               0.5 * m_prefactor[i] * std::norm(structure_factor(r, q, m_k[i]));
      },
      std::plus<double>());
}

double Ewald::add_reciprocal_derivatives(const std::vector<Vec3> &r,
                                         const std::vector<Set> &q,
                                         double scale, Mat3N &g,
                                         std::vector<Set> &v, Mat3 &W) const {
  // E = sum_k pref |S|^2 / 2, so dE = pref Re(conj(S) dS), with
  // dS/dr_a = i k F_a(k) e_a and dS/dq_a,n = (i k)^n / n! e_a
  const int n = static_cast<int>(r.size());
  double e = 0.0;
  for (size_t i = 0; i < m_k.size(); ++i) {
    const Vec3 &k = m_k[i];
    const auto basis = set_basis(k);
    std::vector<std::complex<double>> phase(n), factor(n);
    std::complex<double> S = 0.0;
    for (int a = 0; a < n; ++a) {
      phase[a] = std::polar(1.0, k.dot(r[a]));
      factor[a] = 0.0;
      for (int c = 0; c < kSetSize; ++c)
        factor[a] += q[a][c] * basis[c];
      S += factor[a] * phase[a];
    }
    const double pref = scale * m_prefactor[i];
    e += 0.5 * pref * std::norm(S);
    const std::complex<double> cS = std::conj(S);
    // F: k -> F^-T k keeps k.r, scales V by det F, and turns the sets'
    // factors: dk = -dF^T k, so d|k|^2 = -2 k^T dF k and
    // dF_a / dF_dc = -k_d dF_a/dk_c, dF_a/dk_c = i sum_n q_n basis(n - e_c)
    const double k2 = k.squaredNorm();
    W += 0.5 * pref * std::norm(S) *
         (-Mat3::Identity() +
          2.0 * (0.25 / (m_kappa * m_kappa) + 1.0 / k2) * k * k.transpose());
    Eigen::Vector3cd dk = Eigen::Vector3cd::Zero();
    for (int l = 1; l <= 3; ++l)
      for (int t = l; t >= 0; --t)
        for (int u = l - t; u >= 0; --u) {
          const int w3 = l - t - u, nidx = hermite_index(t, u, w3);
          std::complex<double> qe = 0.0;
          for (int a = 0; a < n; ++a)
            qe += q[a][nidx] * phase[a];
          if (t > 0)
            dk(0) += qe * basis[hermite_index(t - 1, u, w3)];
          if (u > 0)
            dk(1) += qe * basis[hermite_index(t, u - 1, w3)];
          if (w3 > 0)
            dk(2) += qe * basis[hermite_index(t, u, w3 - 1)];
        }
    dk *= std::complex<double>(0, 1);
    W -= pref * k * (cS * dk).real().transpose();
    for (int a = 0; a < n; ++a) {
      const std::complex<double> w = cS * phase[a];
      g.col(a) +=
          pref * std::real(w * std::complex<double>(0, 1) * factor[a]) * k;
      for (int c = 0; c < kSetSize; ++c)
        v[a][c] += pref * std::real(w * basis[c]);
    }
  }
  return e;
}

void Ewald::add_reciprocal_induction(const std::vector<Vec3> &r,
                                     const std::vector<Set> &q,
                                     const std::vector<int> &sites, Vec &g,
                                     Mat &A) const {
  // dS/dd_a = i k exp(i k.r_a), so per k pair
  //   g_a += pref Re(conj(S) i k exp(i k.r_a)),
  //   A_ab += pref k k^T cos(k.(r_b - r_a)) = (U U^T + V V^T)_ab,
  // with U_a = sqrt(pref) k cos(k.r_a) and V_a = sqrt(pref) k sin(k.r_a)
  const int ns = static_cast<int>(sites.size());
  const int nk = static_cast<int>(m_k.size());
  Mat U(3 * ns, nk), V(3 * ns, nk);
  for (int i = 0; i < nk; ++i) {
    const Vec3 &k = m_k[i];
    const auto S = structure_factor(r, q, k);
    const double w = std::sqrt(m_prefactor[i]);
    for (int x = 0; x < ns; ++x) {
      const auto e = std::polar(1.0, k.dot(r[sites[x]]));
      g.segment<3>(3 * x) +=
          m_prefactor[i] *
          std::real(std::conj(S) * std::complex<double>(0, 1) * e) * k;
      U.block<3, 1>(3 * x, i) = w * e.real() * k;
      V.block<3, 1>(3 * x, i) = w * e.imag() * k;
    }
  }
  A.noalias() += U * U.transpose();
  A.noalias() += V * V.transpose();
}

PairTensor Ewald::real_tensor(const Vec3 &R) const {
  return pair_tensor(R, erfc_derivatives(R.norm(), m_kappa));
}

PairTensor Ewald::erf_tensor(const Vec3 &R) const {
  return pair_tensor(R, erf_derivatives(R.norm(), m_kappa));
}

} // namespace occ::desxff
