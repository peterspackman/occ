#include <occ/dma/spherical_atom.h>
#include <occ/core/element.h>
#include <occ/slater/slaterbasis.h>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace occ::dma {

namespace {

// Log-spaced grid used for free atoms. The density spans many orders of
// magnitude near the nucleus and decays exponentially outside.
constexpr double THAKKAR_R_MIN = 1.0e-6;
constexpr double THAKKAR_R_MAX = 40.0;
constexpr int THAKKAR_N_RADIAL = 6000;

Vec geomspace(double lo, double hi, int n) {
  Vec r(n);
  const double lg = std::log(lo), hg = std::log(hi);
  for (int i = 0; i < n; i++)
    r(i) = std::exp(lg + (hg - lg) * i / (n - 1));
  return r;
}

// Cumulative trapezoid: out(0) = 0, out(i) = int_{r0}^{ri} f dt.
Vec cumulative_trapezoid(const Vec &f, const Vec &r) {
  Vec out(f.size());
  out(0) = 0.0;
  for (Eigen::Index i = 1; i < f.size(); i++)
    out(i) = out(i - 1) + 0.5 * (f(i) + f(i - 1)) * (r(i) - r(i - 1));
  return out;
}

} // namespace

SphericalAtom::SphericalAtom(double nuclear_charge, const Vec &radii,
                             const Vec &rho)
    : m_z(nuclear_charge) {
  build(radii, rho);
}

void SphericalAtom::build(const Vec &radii, const Vec &rho_in) {
  if (radii.size() != rho_in.size() || radii.size() < 4)
    throw std::runtime_error("SphericalAtom: bad radial grid");

  m_r = radii;
  m_rho = rho_in.cwiseMax(0.0);
  m_r_min = m_r(0);
  m_r_max = m_r(m_r.size() - 1);

  // Detect a geometric grid so locate() can skip the binary search. Checked
  // rather than assumed: the constructor takes arbitrary radii.
  m_geometric = m_r(0) > 0.0;
  if (m_geometric) {
    m_log_r0 = std::log(m_r(0));
    const double dlog =
        (std::log(m_r(m_r.size() - 1)) - m_log_r0) / (m_r.size() - 1);
    m_inv_dlog = dlog > 0.0 ? 1.0 / dlog : 0.0;
    if (m_inv_dlog == 0.0) {
      m_geometric = false;
    } else {
      for (Eigen::Index i = 1; i < m_r.size(); i++) {
        const double predicted = std::exp(m_log_r0 + i * dlog);
        if (std::abs(predicted - m_r(i)) > 1e-9 * m_r(i)) {
          m_geometric = false;
          break;
        }
      }
    }
  }

  constexpr double four_pi = 4.0 * std::numbers::pi_v<double>;

  // N(r) = int_0^r 4 pi t^2 rho dt
  Vec integrand = four_pi * m_r.array().square() * m_rho.array();
  m_n = cumulative_trapezoid(integrand, m_r);
  m_n_total = m_n(m_n.size() - 1);

  // W(r) = 4 pi int_r^inf t rho dt : potential from the electrons outside r
  Vec outer = four_pi * m_r.array() * m_rho.array();
  Vec w_cum = cumulative_trapezoid(outer, m_r);
  Vec w = Vec::Constant(m_r.size(), w_cum(w_cum.size() - 1)) - w_cum;

  // V(r) = (Z - N(r))/r - W(r): nucleus + enclosed electrons as a point charge
  // at the origin (Newton's theorem) + the shell outside r.
  m_v = (m_z - m_n.array()) / m_r.array() - w.array();

  // G(r) = int_0^r t V(t) dt. The integrand t V(t) = (Z - N(t)) - t W(t) is
  // finite at the origin (-> Z), so this is a benign quadrature.
  Vec tv = (m_z - m_n.array()) - m_r.array() * w.array();
  m_g = cumulative_trapezoid(tv, m_r);
  m_g_max = m_g(m_g.size() - 1);
}

void SphericalAtom::renormalize_electrons(double n_target) {
  if (m_rho.size() == 0 || m_n_total <= 1e-300 || n_target <= 0.0)
    return;
  build(m_r, (n_target / m_n_total) * m_rho);
}

SphericalAtom SphericalAtom::thakkar(int atomic_number) {
  auto basis_map = occ::slater::load_slaterbasis("thakkar");
  std::string sym = occ::core::Element(atomic_number).symbol();
  // Match slaterbasis_for_atoms (and therefore occ::xdm free-atom volumes):
  // neutral hydrogen uses the "H_normal" entry.
  if (sym == "H")
    sym = "H_normal";
  if (!basis_map.contains(sym))
    throw std::runtime_error("no thakkar basis for " + sym);
  auto basis = basis_map[sym];

  Vec r = geomspace(THAKKAR_R_MIN, THAKKAR_R_MAX, THAKKAR_N_RADIAL);
  return SphericalAtom(atomic_number, r, basis.rho(r));
}

std::pair<Eigen::Index, double> SphericalAtom::locate(double r) const {
  const Eigen::Index n = m_r.size();
  Eigen::Index j;
  if (m_geometric) {
    const double g = (std::log(r) - m_log_r0) * m_inv_dlog;
    j = static_cast<Eigen::Index>(g);
    if (j < 0)
      j = 0;
    if (j > n - 2)
      j = n - 2;
    // Rounding in the log can put j one cell off; fix it exactly. Each loop
    // runs at most once, so this stays O(1) and bit-matches upper_bound.
    while (j + 1 < n - 1 && m_r(j + 1) < r)
      ++j;
    while (j > 0 && m_r(j) > r)
      --j;
  } else {
    auto it = std::upper_bound(m_r.data(), m_r.data() + n, r);
    j = (it - m_r.data()) - 1;
    if (j < 0)
      j = 0;
    if (j > n - 2)
      j = n - 2;
  }
  return {j, (r - m_r(j)) / (m_r(j + 1) - m_r(j))};
}

SphericalAtom::RadialSample SphericalAtom::sample(double r) const {
  RadialSample s;
  // Outside the grid every quantity is analytic, so no lookup is needed at all.
  // This is the common case for the far pairs of a lattice sum.
  if (r > m_r_max) {
    s.rho = 0.0;
    s.n_enclosed = m_n_total;
    s.v = net_charge() / r;
    return s;
  }
  if (r < m_r_min) {
    s.rho = m_rho(0);
    s.n_enclosed = m_n(0);
    s.v = m_z / std::max(r, 1e-30); // nuclear cusp dominates
    return s;
  }
  const auto [j, t] = locate(r);
  s.rho = m_rho(j) + t * (m_rho(j + 1) - m_rho(j));
  s.n_enclosed = m_n(j) + t * (m_n(j + 1) - m_n(j));
  s.v = m_v(j) + t * (m_v(j + 1) - m_v(j));
  return s;
}

// The scalar accessors go through the same locate(), so the fast bracket
// benefits spherical_pair_energy()'s quadrature and the Python bindings too.
double SphericalAtom::rho(double r) const {
  if (r > m_r_max)
    return 0.0;
  if (r < m_r_min)
    return m_rho(0);
  const auto [j, t] = locate(r);
  return m_rho(j) + t * (m_rho(j + 1) - m_rho(j));
}

double SphericalAtom::enclosed_electrons(double r) const {
  if (r > m_r_max)
    return m_n_total;
  if (r < m_r_min)
    return m_n(0);
  const auto [j, t] = locate(r);
  return m_n(j) + t * (m_n(j + 1) - m_n(j));
}

double SphericalAtom::potential(double r) const {
  if (r < m_r_min)
    return m_z / std::max(r, 1e-30); // nuclear cusp dominates
  if (r > m_r_max)
    return net_charge() / r; // zero for a free atom, not for a Hirshfeld atom
  const auto [j, t] = locate(r);
  return m_v(j) + t * (m_v(j + 1) - m_v(j));
}

double SphericalAtom::potential_gradient(double r) const {
  const double s = std::max(r, 1e-30);
  return -effective_charge(r) / (s * s);
}

double SphericalAtom::potential_hessian(double r) const {
  constexpr double four_pi = 4.0 * std::numbers::pi_v<double>;
  const double s = std::max(r, 1e-30);
  return four_pi * rho(r) + 2.0 * effective_charge(r) / (s * s * s);
}

double SphericalAtom::g_kernel(double r) const {
  if (r > m_r_max)
    // t V(t) -> q_net outside the grid, so G grows linearly rather than
    // saturating. Treating it as constant would break the q_a q_b / R limit.
    return m_g_max + net_charge() * (r - m_r_max);
  if (r < m_r_min)
    return m_g(0);
  const auto [j, t] = locate(r);
  return m_g(j) + t * (m_g(j + 1) - m_g(j));
}

double spherical_pair_energy(const SphericalAtom &a, const SphericalAtom &b,
                             double R) {
  if (R < 1e-10)
    throw std::runtime_error("spherical_pair_energy requires R > 0");

  const Vec &r = a.radii();
  const Vec &rho = a.density();

  // (2 pi / R) int r rho_a(r) [G_b(r+R) - G_b(|r-R|)] dr, by trapezoid on the
  // atom's own (log-spaced) radial grid.
  double integral = 0.0;
  double prev = r(0) * rho(0) *
                (b.g_kernel(r(0) + R) - b.g_kernel(std::abs(r(0) - R)));
  for (Eigen::Index i = 1; i < r.size(); i++) {
    const double cur =
        r(i) * rho(i) * (b.g_kernel(r(i) + R) - b.g_kernel(std::abs(r(i) - R)));
    integral += 0.5 * (cur + prev) * (r(i) - r(i - 1));
    prev = cur;
  }

  constexpr double two_pi = 2.0 * std::numbers::pi_v<double>;
  return a.nuclear_charge() * b.potential(R) - (two_pi / R) * integral;
}

namespace {
// The overlap quadrature. Evaluating it straight off SphericalAtom::rho()
// costs a log-grid search at every quadrature point, so each density is
// sampled onto a uniform grid once (O(1) lookup).
constexpr double kOverlapDr = 0.04;   // uniform density-sample step (bohr)
constexpr double kOverlapRmax = 14.0; // density sampled out to here
constexpr double kOverlapH = 0.10;    // 2-D cylindrical quadrature step (bohr)
constexpr double kOverlapSmax = 6.5;  // radial (cylinder) extent
constexpr double kOverlapZpad = 6.5;  // axial padding beyond each atom
const int kOverlapNk = static_cast<int>(kOverlapRmax / kOverlapDr) + 2;

Vec uniform_density(const SphericalAtom &a) {
  Vec d(kOverlapNk);
  for (int k = 0; k < kOverlapNk; ++k)
    d(k) = a.rho(k * kOverlapDr);
  return d;
}

inline double dlookup(const Vec &d, double r) {
  const double x = r / kOverlapDr;
  const int k = static_cast<int>(x);
  if (k + 1 >= kOverlapNk)
    return 0.0;
  const double f = x - k;
  return d(k) * (1.0 - f) + d(k + 1) * f;
}
} // namespace

double density_overlap(const SphericalAtom &a, const SphericalAtom &b,
                       double R) {
  const Vec da = uniform_density(a), db = uniform_density(b);
  double E = 0.0;
  const double zhi = R + kOverlapZpad;
  for (double s = 0.5 * kOverlapH; s < kOverlapSmax; s += kOverlapH) {
    const double s2 = s * s;
    double col = 0.0;
    for (double z = -kOverlapZpad + 0.5 * kOverlapH; z < zhi; z += kOverlapH) {
      const double va = dlookup(da, std::sqrt(s2 + z * z));
      if (va <= 0.0)
        continue;
      const double zb = z - R;
      const double vb = dlookup(db, std::sqrt(s2 + zb * zb));
      if (vb <= 0.0)
        continue;
      col += va * vb;
    }
    E += s * col;
  }
  return 2.0 * std::numbers::pi_v<double> * kOverlapH * kOverlapH * E;
}

} // namespace occ::dma
