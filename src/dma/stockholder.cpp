#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <occ/dma/stockholder.h>
#include <occ/gto/density.h>
#include <occ/core/log.h>
#include <occ/core/element.h>
#include <occ/core/parallel.h>
#include <occ/dma/solid_harmonics.h>
#include <occ/numint/lebedev.h>
#include <occ/numint/grid_utils.h>
#include <occ/numint/molecular_grid.h>
#include <occ/slater/slaterbasis.h>
#include <algorithm>
#include <bit>
#include <numeric>
#include <optional>
#include <chrono>
#include <memory>
#include <cmath>
#include <numbers>

namespace occ::dma {

namespace {

Vec geomspace(double lo, double hi, int n) {
  Vec r(n);
  const double lg = std::log(lo), hg = std::log(hi);
  for (int i = 0; i < n; i++)
    r(i) = std::exp(lg + (hg - lg) * i / (n - 1));
  return r;
}

/**
 * Interpolate a sampled radial density onto a finer grid.
 *
 * Splines log(rho) against log(r): atomic densities are near-exponential, so
 * the log-log representation is smooth and interpolates far more accurately
 * than rho itself -- which matters, because electrons lost in the subsequent
 * radial integration show up as a spurious net charge on the monomer.
 */
Vec resample_log(const Vec &r_sample, const Vec &rho_sample, const Vec &r_fine) {
  constexpr double floor = 1e-300;
  std::vector<double> lx, ly;
  lx.reserve(r_sample.size());
  ly.reserve(r_sample.size());
  for (Eigen::Index i = 0; i < r_sample.size(); i++) {
    if (rho_sample(i) > floor * 10) {
      lx.push_back(std::log(r_sample(i)));
      ly.push_back(std::log(rho_sample(i)));
    }
  }
  Vec out = Vec::Zero(r_fine.size());
  if (lx.size() < 4)
    return out;

  const double lo = lx.front(), hi = lx.back();
  for (Eigen::Index i = 0; i < r_fine.size(); i++) {
    const double x = std::log(r_fine(i));
    if (x > hi)
      continue; // density has died: leave zero
    if (x <= lo) {
      out(i) = std::exp(ly.front());
      continue;
    }
    auto it = std::upper_bound(lx.begin(), lx.end(), x);
    const size_t j = (it - lx.begin()) - 1;
    const double t = (x - lx[j]) / (lx[j + 1] - lx[j]);
    out(i) = std::exp(ly[j] + t * (ly[j + 1] - ly[j]));
  }
  return out;
}

// Angular channels of each atom's partitioned density, through l = 4.
//
// Was 9 (l <= 2), which was all the multiplicative-anisotropy experiment
// needed. The electrostatics now expands the aspherical remainder in these
// channels and integrates the partner's spherical potential against them
// exactly, so the truncation here is the truncation of E_ES. Lebedev-74 is
// order 13, so l <= 4 is exact on the grid the monomer is already built on and
// costs one wider reduction over a density that has been evaluated anyway.
constexpr int N_SHAPE = kNumShapeChannels; // 25, l <= 4

/// Trapezoid dr for each sample point. Shared by the population integral and
/// the multipole quadrature so the two rules cannot drift apart.
Vec radial_weights(const Vec &r) {
  const Eigen::Index n = r.size();
  Vec dr(n);
  for (Eigen::Index i = 0; i < n; i++) {
    if (i == 0)
      dr(i) = 0.5 * (r(1) - r(0));
    else if (i == n - 1)
      dr(i) = 0.5 * (r(i) - r(i - 1));
    else
      dr(i) = 0.5 * (r(i + 1) - r(i - 1));
  }
  return dr;
}

/// ln x for positive normal x, written so that it vectorises: the
/// exponent from the bits, and ln of the mantissa folded into
/// [1/sqrt 2, sqrt 2) by the atanh series, to ~1e-16 relative. Branch-free
/// with integer selects only: under GCC's default -ftrapping-math a
/// floating-point compare or a select of computed values keeps a loop
/// scalar.
inline double fast_ln(double x) {
  const auto bits = std::bit_cast<uint64_t>(x);
  const uint64_t mantissa =
      (bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
  const bool fold = mantissa > 0x3ff6a09e667f3bcdull; // the bits of sqrt 2
  const double m = std::bit_cast<double>(mantissa) * (fold ? 0.5 : 1.0);
  const double e =
      static_cast<double>(static_cast<int64_t>(bits >> 52) - 1023) +
      (fold ? 1.0 : 0.0);
  // ln m = 2 atanh(s) = 2 sum_k s^(2k+1) / (2k+1), |s| < 0.172
  const double s = (m - 1.0) / (m + 1.0), s2 = s * s;
  const double p =
      1.0 +
      s2 * (1.0 / 3 +
            s2 * (1.0 / 5 +
                  s2 * (1.0 / 7 +
                        s2 * (1.0 / 9 +
                              s2 * (1.0 / 11 +
                                    s2 * (1.0 / 13 +
                                          s2 * (1.0 / 15 + s2 / 17)))))));
  return e * std::numbers::ln2 + 2.0 * s * p;
}

/// Cubic B-splines for the ISA pro-atoms, uniform in
///
///     t(r) = ln(1 + r / r_core) / step,
///
/// so knots are `step` apart in ln r well beyond r_core and r_core * step
/// apart well inside it: the shape of an LMG radial grid, whose shells sit
/// at uniform ln(1 + r / c) (TCA 106, 178 (2001)). Matching the two lets
/// the knots follow the grid's shells at a fixed multiple of their spacing,
/// so the pro-atoms can never vary faster than the grid resolves.
///
/// Uniform B-splines are four fixed cubics of the fraction of t, so
/// evaluation needs one logarithm and no knot search. They are nonnegative
/// and sum to 1: nonnegative coefficients give a nonnegative pro-atom. All
/// vanish beyond r_max.
class RadialBSplines {
public:
  RadialBSplines(double r_core, double step, double r_hi)
      : m_core(r_core), m_inv_core(1.0 / r_core), m_step(step),
        m_inv_step(1.0 / step) {
    m_spans = static_cast<int>(std::ceil(t_of(r_hi)));
    // int B_k 4 pi r^2 dr, by 5-point Gauss-Legendre in t on each span (the
    // integrand is a cubic times a smooth exponential there)
    constexpr int n_gauss = 5;
    constexpr double gx[n_gauss] = {-0.9061798459386640, -0.5384693101056831,
                                    0.0, 0.5384693101056831,
                                    0.9061798459386640};
    constexpr double gw[n_gauss] = {0.2369268850561891, 0.4786286704993665,
                                    0.5688888888888889, 0.4786286704993665,
                                    0.2369268850561891};
    m_integrals = Vec::Zero(size());
    for (int s = 0; s < m_spans; s++)
      for (int q = 0; q < n_gauss; q++) {
        const double t = s + 0.5 * (1.0 + gx[q]);
        const double r = r_of(t), dr_dt = m_step * (r + m_core);
        double b[4];
        weights(t - s, b);
        for (int i = 0; i < 4; i++)
          m_integrals(s + i) += 0.5 * gw[q] * 4.0 * std::numbers::pi * r *
                                r * dr_dt * b[i];
      }
  }

  int size() const { return m_spans + 3; }
  double r_max() const { return r_of(m_spans); }
  /// int B_k dV
  const Vec &integrals() const { return m_integrals; }
  /// Where each B-spline peaks: the middle of its support in t.
  double greville(int k) const { return r_of(std::max(0.0, k - 1.0)); }

  /// The four B-splines nonzero at r, B_k..B_k+3, into b; returns k, or -1
  /// beyond r_max where all vanish.
  int eval(double r, double b[4]) const {
    const double t = fast_ln(1.0 + r * m_inv_core) * m_inv_step;
    if (!(t < m_spans))
      return -1;
    const double s = std::floor(t);
    weights(t - s, b);
    return static_cast<int>(s);
  }

  /// eval for n radii at once: k[i] and b[q * stride + i]. Branch-free,
  /// over i only, with restrict and members in locals, so it vectorises
  /// (see fast_ln).
  void eval(const double *__restrict r, int n, int *__restrict k,
            double *__restrict b, int stride) const {
    const double inv_core = m_inv_core, inv_step = m_inv_step;
    const int spans = m_spans;
    double *__restrict b1 = b + stride, *__restrict b2 = b + 2 * stride,
                       *__restrict b3 = b + 3 * stride;
    for (int i = 0; i < n; i++) {
      const double t = fast_ln(1.0 + r[i] * inv_core) * inv_step;
      const int s = static_cast<int>(t); // t >= 0: truncation is floor
      const double f = t - s, f2 = f * f, f3 = f2 * f, g = 1.0 - f;
      k[i] = s < spans ? s : -1;
      b[i] = g * g * g * (1.0 / 6);
      b1[i] = 0.5 * f3 - f2 + 2.0 / 3;
      b2[i] = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6);
      b3[i] = f3 * (1.0 / 6);
    }
  }

private:
  double t_of(double r) const { return std::log1p(r * m_inv_core) * m_inv_step; }
  double r_of(double t) const { return m_core * std::expm1(t * m_step); }

  /// The uniform cubic B-splines at fraction f of a span.
  static void weights(double f, double b[4]) {
    const double f2 = f * f, f3 = f2 * f, g = 1.0 - f;
    b[0] = g * g * g / 6.0;
    b[1] = 0.5 * f3 - f2 + 2.0 / 3.0;
    b[2] = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
    b[3] = f3 / 6.0;
  }

  double m_core, m_inv_core, m_step, m_inv_step;
  int m_spans{0};
  Vec m_integrals;
};

/// ISA pro-atoms: rho_a(r) = sum_k c_ak B_k(r), c >= 0.
class ProAtoms {
public:
  ProAtoms(const RadialBSplines &basis, size_t n_atoms)
      : m_basis(basis), m_c(basis.size(), n_atoms) {}
  size_t size() const { return m_c.cols(); }
  const RadialBSplines &basis() const { return m_basis; }
  Mat &coefficients() { return m_c; }
  const Mat &coefficients() const { return m_c; }
  double at(size_t a, double r) const {
    double b[4];
    const int k = m_basis.eval(r, b);
    if (k < 0)
      return 0.0;
    return b[0] * m_c(k, a) + b[1] * m_c(k + 1, a) + b[2] * m_c(k + 2, a) +
           b[3] * m_c(k + 3, a);
  }
  /// Electrons in each pro-atom.
  Vec populations() const {
    return m_c.transpose() * m_basis.integrals();
  }

private:
  const RadialBSplines &m_basis;
  Mat m_c; ///< (basis, atoms)
};

/// The pro-atoms' knots sit this many of the integration grid's (coarsest)
/// radial shells apart. Finer knots let the fit chase the quadrature rather
/// than the density: on acetic acid, 0.6 shells per knot moves a charge by
/// 2e-3 e and 0.5 by 6e-2 e, at any radial precision; 0.75 fails to
/// converge on a 302-point angular grid. At 1 the charges are within ~1e-4
/// e across radial (1e-12..1e-20) and angular (302..974) settings.
constexpr double isa_shells_per_knot = 1.0;

/// Inside this radius (bohr) every atom's own density dominates whatever
/// its pro-atom's shape, so the knots there need not follow the grid's
/// shells down to the nucleus.
constexpr double isa_knot_r_core = 0.1;

/// Unit directions and weights (summing to 1) of a Lebedev rule.
std::pair<Mat3N, Vec> lebedev_sphere(int n_points) {
  const auto leb = occ::numint::grid::lebedev(n_points);
  Mat3N dirs = leb.leftCols(3).transpose();
  return {dirs, leb.col(3)};
}

/// The molecular density at `pts`, threaded over blocks of 2048 points. The
/// blocks bound the (nbf x npts) buffer evaluate_basis materialises to a few
/// MB per thread whatever the molecule; the size was measured (cache, not
/// per-call overhead, binds).
Vec density_at(const occ::qm::Wavefunction &wfn, const Mat3N &pts,
               const Vec &shell_extents) {
  constexpr Eigen::Index block = 2048;
  const Eigen::Index n = pts.cols(), n_blocks = (n + block - 1) / block;
  Vec rho(n);
  occ::parallel::parallel_for(Eigen::Index(0), n_blocks, [&](Eigen::Index b) {
    const Eigen::Index lo = b * block, m = std::min(block, n - lo);
    rho.segment(lo, m) = occ::density::evaluate_density_on_grid_screened(
                             wfn, Mat3N(pts.middleCols(lo, m)), shell_extents)
                             .col(0);
  });
  return rho;
}

/// The density on Lebedev spheres of the given radii about each atom: entry
/// i * n_dirs + k of atom a's vector is at radius i, direction k.
std::vector<Vec> density_on_spheres(const occ::qm::Wavefunction &wfn,
                                    const Mat3N &centres, const Vec &radii,
                                    const Mat3N &dirs,
                                    const Vec &shell_extents) {
  const Eigen::Index per_atom = radii.size() * dirs.cols();
  Mat3N pts(3, per_atom * centres.cols());
  for (Eigen::Index a = 0; a < centres.cols(); a++)
    for (Eigen::Index i = 0; i < radii.size(); i++)
      pts.middleCols(a * per_atom + i * dirs.cols(), dirs.cols()) =
          (radii(i) * dirs).colwise() + centres.col(a);
  const Vec rho = density_at(wfn, pts, shell_extents);
  std::vector<Vec> out(centres.cols());
  for (Eigen::Index a = 0; a < centres.cols(); a++)
    out[a] = rho.segment(a * per_atom, per_atom);
  return out;
}

/// int c(r) r^(l + 2) dr for channels 1.. of shape_channels, on its radii.
Vec channel_moments(const Vec &r, const Mat &chan) {
  const Eigen::Index nr = r.size();
  Vec mom = Vec::Zero(kNumShapeChannels);
  for (Eigen::Index i = 0; i < nr; i++) {
    // numpy.gradient's spacing, as the moments were first fitted with
    const double g = i == 0        ? r(1) - r(0)
                     : i == nr - 1 ? r(nr - 1) - r(nr - 2)
                                   : 0.5 * (r(i + 1) - r(i - 1));
    for (int l = 1, c = 1; l <= 4; l++)
      for (; c < (l + 1) * (l + 1); c++)
        mom(c) += chan(c, i) * std::pow(r(i), l + 2) * g;
  }
  return mom;
}

/// Geometry of the atom-centred sampling grids, precomputed once.
///
/// Distances are not stored. A point on atom a's grid sits at radius r in
/// Lebedev direction k, so |p - R_j|^2 = |R_aj|^2 + r^2 + 2 r (R_aj . d_k):
/// one multiply-add and a sqrt from two small tables, instead of an
/// n_atoms x n_points distance matrix per iteration.
struct StockholderGrid {
  Vec r_sample;
  Vec w_ang;
  Eigen::Index n_ang{0};
  Mat r2_ij;               ///< (n, n) |R_i - R_j|^2
  std::vector<Mat> dot_ij; ///< dot_ij[i](k, j) = (R_i - R_j) . dir_k

  /// Distances from atom j of every direction of shell `r` of atom a.
  Eigen::ArrayXd distances(size_t a, size_t j, double r) const {
    return ((r2_ij(a, j) + r * r) + (2.0 * r) * dot_ij[a].col(j).array())
        .max(0.0)
        .sqrt();
  }
};

StockholderGrid make_stockholder_grid(const Vec &r_sample, const Vec &w_ang,
                                      const Mat3N &dirs, const Mat3N &pos) {
  const Eigen::Index n_ang = dirs.cols(), n = pos.cols();
  StockholderGrid g;
  g.r_sample = r_sample;
  g.w_ang = w_ang;
  g.n_ang = n_ang;
  g.r2_ij = Mat::Zero(n, n);
  g.dot_ij.reserve(n);
  for (Eigen::Index i = 0; i < n; i++) {
    Mat d(n_ang, n);
    for (Eigen::Index j = 0; j < n; j++) {
      const Vec3 v = pos.col(i) - pos.col(j);
      g.r2_ij(i, j) = v.squaredNorm();
      d.col(j) = dirs.transpose() * v;
    }
    g.dot_ij.push_back(std::move(d));
  }
  return g;
}

/// Largest radius of `r` at which each pro-atom is still above `tol`, or 0.
template <typename ProDensity>
Vec proatom_cutoffs(const Vec &r, size_t n_atoms, const ProDensity &pro,
                    double tol) {
  Vec cut = Vec::Zero(n_atoms);
  for (size_t j = 0; j < n_atoms; j++)
    for (Eigen::Index i = r.size() - 1; i >= 0; i--)
      if (pro(j, r(i)) >= tol) {
        cut(j) = r(i);
        break;
      }
  return cut;
}

/// Atoms whose pro-atom can reach radial shell `r` of atom a.
///
/// The pass is O(nr * n_ang * n_atoms), so an ISA iteration is quadratic in
/// atom count, and most lookups evaluate a pro-atom that is ~1e-15 at that
/// distance and contributes nothing to a weight that is a ratio. Every point of
/// the shell lies at distance r from atom a, so the closest any of them comes
/// to atom j is | |R_aj| - r |: one test per (shell, atom) fixes the candidates
/// for all directions. Atom a is kept unconditionally: it is the numerator.
void shell_candidates(size_t a, double r, const StockholderGrid &g,
                      const Vec *cutoffs, std::vector<size_t> &out) {
  out.clear();
  for (Eigen::Index j = 0; j < g.r2_ij.cols(); j++)
    if (!cutoffs || static_cast<size_t>(j) == a ||
        std::abs(std::sqrt(g.r2_ij(a, j)) - r) < (*cutoffs)(j))
      out.push_back(j);
}

/// One stockholder pass over atom a: the spherical average of its share of the
/// molecular density, given pro-atom densities `pro(j, r)`.
///
/// With fixed free-atom pro-densities this *is* the classic Hirshfeld partition;
/// iterating it to a fixed point is ISA. Optionally returns the weights, which
/// the aspherical remainder needs.
template <typename ProDensity>
Vec stockholder_pass(size_t a, const StockholderGrid &g, size_t n_atoms,
                     const Vec &rho_mol_a, const ProDensity &pro,
                     Vec *weights_out = nullptr, const Vec *cutoffs = nullptr) {
  const Eigen::Index nr = g.r_sample.size();
  const Mat &dots = g.dot_ij[a];
  Vec rho_sph = Vec::Zero(nr);
  if (weights_out)
    *weights_out = Vec::Zero(nr * g.n_ang);

  std::vector<size_t> candidates;
  candidates.reserve(n_atoms);
  for (Eigen::Index i = 0; i < nr; i++) {
    const double r = g.r_sample(i), r2 = r * r;
    shell_candidates(a, r, g, cutoffs, candidates);
    double acc = 0.0;
    for (Eigen::Index k = 0; k < g.n_ang; k++) {
      double total = 0.0, own = 0.0;
      for (size_t j : candidates) {
        const double d2 = g.r2_ij(a, j) + r2 + 2.0 * r * dots(k, j);
        const double v = pro(j, std::sqrt(std::max(d2, 0.0)));
        total += v;
        if (j == a)
          own = v;
      }
      const double w = total > 1e-300 ? own / total : 0.0;
      const Eigen::Index pt = i * g.n_ang + k;
      if (weights_out)
        (*weights_out)(pt) = w;
      acc += w * rho_mol_a(pt) * g.w_ang(k);
    }
    rho_sph(i) = acc;
  }
  return rho_sph;
}

/// Densities below this (e / bohr^3) are numerically absent.
constexpr double negligible_density = 1e-14;

/// Points, weights and density of a molecular integration grid, coordinates
/// stored by component so the inner loops run over contiguous arrays.
struct MolecularPoints {
  Vec x, y, z, weights, rho;
  /// the coarsest LMG radial grid among the atoms: its step h in
  /// ln(1 + r / c), and that c
  double shell_step{0.0}, shell_core{0.0};
  Eigen::Index size() const { return weights.size(); }
};

/// The order of the points along a Z-order (Morton) curve through cubes of
/// side z_order_cell.
std::vector<Eigen::Index> z_order(const Mat3N &pts) {
  constexpr double z_order_cell = 0.5; // bohr
  constexpr int bits = 10;             // per axis
  const Vec3 lo = pts.rowwise().minCoeff();
  auto spread = [](uint64_t x) { // the bits of x, two zeros between each
    uint64_t out = 0;
    for (int i = 0; i < bits; i++)
      out |= ((x >> i) & 1u) << (3 * i);
    return out;
  };
  std::vector<uint64_t> key(pts.cols());
  for (Eigen::Index i = 0; i < pts.cols(); i++) {
    uint64_t k = 0;
    for (int d = 0; d < 3; d++) {
      const auto cell = static_cast<uint64_t>(std::min(
          (pts(d, i) - lo(d)) / z_order_cell, double((1 << bits) - 1)));
      k |= spread(cell) << d;
    }
    key[i] = k;
  }
  std::vector<Eigen::Index> order(pts.cols());
  std::iota(order.begin(), order.end(), Eigen::Index(0));
  std::stable_sort(order.begin(), order.end(),
                   [&](auto x, auto y) { return key[x] < key[y]; });
  return order;
}

/// The LMG parameters of an atom grid, r_i = c (exp((i + 1) h) - 1), read
/// back from its shells.
std::pair<double, double> lmg_step_and_core(const Mat3N &pts) {
  std::vector<double> r(pts.cols());
  for (Eigen::Index i = 0; i < pts.cols(); i++)
    r[i] = pts.col(i).norm();
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end(),
                      [](double a, double b) { return b - a < 1e-10 * b; }),
          r.end());
  const size_t n = r.size();
  double c = 0.0, h = 0.0;
  for (int pass = 0; pass < 3; pass++) {
    h = std::log((r[n - 1] + c) / (r[n - 2] + c));
    c = r[0] / std::expm1(h);
  }
  return {h, c};
}

/// Stratmann-Scuseria cells with Treutler-Ahlrichs radii: the weights
/// occ::numint::calculate_atomic_grid_weights gives, P_a / sum_b P_b with
/// P_b = prod_c s(nu_bc), but for one atom's points and visiting only the
/// atoms whose cells reach each point. P_b is exactly zero when b's cell
/// excludes the point against the owner alone, and each product stops at
/// its first zero factor; the dense form costs (points x atoms^2), which is
/// most of a 72-atom grid.
class SsfCells {
public:
  SsfCells(const Mat3N &centres, const Vec &radii)
      : m_centres(centres), m_n(centres.cols()), m_inv_r(m_n, m_n),
        m_adj(Mat::Zero(m_n, m_n)) {
    for (Eigen::Index i = 0; i < m_n; i++)
      for (Eigen::Index j = 0; j < i; j++) {
        m_inv_r(i, j) = 1.0 / (centres.col(i) - centres.col(j)).norm();
        if (std::fabs(radii(i) - radii(j)) > 1e-14) {
          const double xi = std::sqrt(radii(i) / radii(j));
          const double u = (xi - 1) / (xi + 1);
          m_adj(i, j) = std::clamp(u / (u * u - 1.0), -0.5, 0.5);
        }
      }
  }

  /// Atom `own`'s cell weight at each of pts.
  Vec weights(const Mat3N &pts, Eigen::Index own) const {
    Vec out(pts.cols()), r(m_n);
    for (Eigen::Index p = 0; p < pts.cols(); p++) {
      for (Eigen::Index b = 0; b < m_n; b++)
        r(b) = (pts.col(p) - m_centres.col(b)).norm();
      const double mine = cell(own, r);
      double sum = mine;
      if (mine > 0.0)
        for (Eigen::Index b = 0; b < m_n; b++)
          if (b != own && s(b, own, r) > 0.0)
            sum += cell(b, r);
      out(p) = mine > 0.0 ? mine / sum : 0.0;
    }
    return out;
  }

private:
  /// s(nu_bc), from the ordered pair (i > j) as the dense form has it
  double s(Eigen::Index b, Eigen::Index c, const Vec &r) const {
    const Eigen::Index i = std::max(b, c), j = std::min(b, c);
    double nu = (r(i) - r(j)) * m_inv_r(i, j);
    nu += m_adj(i, j) * (1.0 - nu * nu);
    constexpr double a = 0.64;
    const double ma = nu / a, ma2 = ma * ma;
    const double g =
        ma <= -1.0  ? -1.0
        : ma >= 1.0 ? 1.0
                    : ma / 16 * (35 + ma2 * (-35 + ma2 * (21 - 5 * ma2)));
    if (b == i)
      return std::fabs(1.0 - g) < 1e-14 ? 0.0 : 0.5 * (1.0 - g);
    return 0.5 * (1.0 + g);
  }

  double cell(Eigen::Index b, const Vec &r) const {
    double prod = 1.0;
    for (Eigen::Index c = 0; c < m_n && prod > 0.0; c++)
      if (c != b)
        prod *= s(b, c, r);
    return prod;
  }

  const Mat3N &m_centres;
  Eigen::Index m_n;
  Mat m_inv_r, m_adj;
};

/// The molecular grid ISA is solved and integrated on: every atom's DFT grid
/// (LMG radii, Lebedev spheres pruned near the nucleus by the NWChem scheme),
/// Stratmann-Scuseria weights, Z-ordered, with the density on it. The
/// pruned spheres include the 74-point Lebedev rule, which has negative
/// weights: points are dropped only where the weight is exactly zero.
MolecularPoints isa_grid(const occ::qm::Wavefunction &wfn, const Mat3N &centres,
                         const StockholderSettings &settings,
                         const Vec &shell_extents) {
  occ::numint::GridSettings gs;
  gs.radial_precision = settings.isa_grid_radial_precision;
  gs.max_angular_points = settings.isa_grid_angular;
  gs.min_angular_points = settings.isa_grid_angular;
  gs.pruning_scheme = occ::numint::PruningScheme::NWChem;
  gs.reduced_first_row_element_grid = false;
  const occ::numint::MolecularGrid mgrid(wfn.basis, gs);
  const Eigen::Index n_atoms = centres.cols();
  const SsfCells cells(centres, mgrid.atomic_radii());
  // Every atom's angular grid turned off the axes by a fixed generic
  // rotation. Molecules from crystal structures often lie along x, y, z,
  // and then their bonds meet the Lebedev grids' own symmetry axes, whose
  // errors add up rather than cancel: hexamine as given in X23 is off by
  // 2.8e-3 electrons on 302-point grids aligned, 6e-5 turned.
  const Mat3 tilt =
      Eigen::AngleAxisd(0.7, Vec3(1.0, 2.0, 3.0).normalized()).toRotationMatrix();
  std::vector<Mat3N> pts(n_atoms);
  std::vector<Vec> weights(n_atoms);
  Vec step(n_atoms), core(n_atoms);
  occ::parallel::parallel_for(Eigen::Index(0), n_atoms, [&](Eigen::Index a) {
    const auto g = mgrid.get_atom_grid(wfn.atoms[a].atomic_number);
    std::tie(step(a), core(a)) = lmg_step_and_core(g.points);
    const Mat3N p = (tilt * g.points).colwise() + centres.col(a);
    const Vec w = g.weights.cwiseProduct(cells.weights(p, a));
    std::vector<Eigen::Index> keep;
    for (Eigen::Index i = 0; i < w.size(); i++)
      if (w(i) != 0.0)
        keep.push_back(i);
    pts[a] = p(Eigen::all, keep);
    weights[a] = w(keep);
  });
  Eigen::Index n = 0;
  for (const auto &w : weights)
    n += w.size();
  Mat3N all_pts(3, n);
  Vec all_w(n);
  for (Eigen::Index a = 0, i = 0; a < n_atoms; a++) {
    all_pts.middleCols(i, weights[a].size()) = pts[a];
    all_w.segment(i, weights[a].size()) = weights[a];
    i += weights[a].size();
  }
  pts.clear();
  weights.clear();
  // Z-order the points so that consecutive ones are close in space: blocks
  // of them then touch few atoms
  const auto order = z_order(all_pts);
  all_pts = all_pts(Eigen::all, order).eval();
  all_w = all_w(order).eval();
  const Vec rho = density_at(wfn, all_pts, shell_extents);
  std::vector<Eigen::Index> keep;
  for (Eigen::Index i = 0; i < n; i++)
    if (rho(i) > negligible_density)
      keep.push_back(i);
  MolecularPoints out;
  out.x = all_pts.row(0)(keep).transpose();
  out.y = all_pts.row(1)(keep).transpose();
  out.z = all_pts.row(2)(keep).transpose();
  out.weights = all_w(keep);
  out.rho = rho(keep);
  out.shell_step = step.maxCoeff();
  out.shell_core = core.maxCoeff();
  return out;
}

/// Integrals over each stockholder atom on a molecular grid: of f_a = w_a rho
/// (the atom) and of p_a = pro_a (its pro-atom), so that the remainder
/// f_a - scale p_a can be formed afterwards for any scale.
struct AtomIntegrals {
  Vec n_f, n_p;              ///< electrons
  Mat q_f, q_p;              ///< (nlm, n) Stone solid-harmonic moments
  std::vector<Mat3> quad_f, quad_p;
  Vec m2_f, m2_p;            ///< int r^2
  Mat shape;                 ///< (25, n) int f_a Y_c r^l, row 0 zero

  AtomIntegrals() = default;
  AtomIntegrals(Eigen::Index n_atoms, int nlm)
      : n_f(Vec::Zero(n_atoms)), n_p(Vec::Zero(n_atoms)),
        q_f(Mat::Zero(nlm, n_atoms)), q_p(Mat::Zero(nlm, n_atoms)),
        quad_f(n_atoms, Mat3::Zero()), quad_p(n_atoms, Mat3::Zero()),
        m2_f(Vec::Zero(n_atoms)), m2_p(Vec::Zero(n_atoms)),
        shape(Mat::Zero(kNumShapeChannels, n_atoms)) {}
  AtomIntegrals &operator+=(const AtomIntegrals &o) {
    n_f += o.n_f;
    n_p += o.n_p;
    q_f += o.q_f;
    q_p += o.q_p;
    for (size_t a = 0; a < quad_f.size(); a++) {
      quad_f[a] += o.quad_f[a];
      quad_p[a] += o.quad_p[a];
    }
    m2_f += o.m2_f;
    m2_p += o.m2_p;
    shape += o.shape;
    return *this;
  }
};

/// ISA as a convex minimisation on the molecular grid (the global
/// variational ISA of Heidar-Zadeh et al. and horton-part's GLISA):
///
///     F(c) = int rho ln(rho / rho0) + sum_a int rho_a,   rho0 = sum_a rho_a,
///
/// with rho_a = sum_k c_ak B_k(|r - R_a|), c >= 0. Its minimiser is the ISA
/// fixed point: at c_ak > 0, dF/dc_ak = int B_k (1 - rho / rho0) = 0, which
/// summed against c_a says int rho_a = int w_a rho -- each pro-atom carries
/// exactly its stockholder atom's electrons. F, its gradient and Hessian are
/// integrated on the same grid as the charges, so the line search, the
/// Newton step and the result all see one consistent problem.
// The per-point kernels of an ISA sweep, kept out of line and branch-free
// so that GCC vectorises them: inlined into the sweep, jump threading
// turns their selects back into branches and the loops stay scalar.

/// 1 / rho0 where healthy (else 0) into inv, the projection weights
/// w rho / rho0 into f; returns this block's int rho ln(rho / rho0).
[[gnu::noinline]] double density_weights(int m, const double *__restrict rho0,
                                         const double *__restrict rho,
                                         const double *__restrict wr,
                                         double *__restrict inv,
                                         double *__restrict term,
                                         double *__restrict f) {
  for (int p = 0; p < m; p++) {
    const double mask = rho0[p] > negligible_density ? 1.0 : 0.0;
    const double i0 = 1.0 / std::max(rho0[p], negligible_density);
    inv[p] = mask * i0;
    term[p] = mask * wr[p] * fast_ln(rho[p] * i0);
    f[p] = wr[p] * inv[p];
  }
  double sum = 0.0;
  for (int p = 0; p < m; p++)
    sum += term[p];
  return sum;
}

/// u_q = B_(k+q) s_(k+q) at each point (0 where no B-spline is nonzero), with
/// stride `block`; big flags points where this pro-atom's share v / rho0 is
/// at least `share`.
template <int block>
[[gnu::noinline]] void scaled_splines(int m, const int *__restrict k,
                                      const double *__restrict b,
                                      const double *__restrict s,
                                      const double *__restrict v,
                                      const double *__restrict rho0,
                                      double share, double *__restrict u,
                                      char *__restrict big) {
  for (int p = 0; p < m; p++) {
    const bool in = k[p] >= 0;
    const int kp = in ? k[p] : 0;
    const double mask = in ? 1.0 : 0.0;
    u[p] = mask * b[p] * s[kp];
    u[block + p] = mask * b[block + p] * s[kp + 1];
    u[2 * block + p] = mask * b[2 * block + p] * s[kp + 2];
    u[3 * block + p] = mask * b[3 * block + p] * s[kp + 3];
    big[p] = in & (v[p] >= share * rho0[p]);
  }
}

class IsaModel {
public:
  /// What one sweep over the grid gives at coefficients c.
  struct State {
    Vec rho0;    ///< the promolecule at every point
    double F{0}; ///< the objective
    Mat proj;    ///< int B_ak rho / rho0: the gradient is volume() - this
    /// how far each stockholder atom w_a rho moved from the previous state,
    /// int rho |w_a - w_a'| in electrons
    Vec moved;
    Eigen::SparseMatrix<double> hessian; ///< S H S, when asked for
  };

  /// Nothing is stored per point beyond the grid itself: the B-spline values
  /// are recomputed in each sweep over a block of (Z-ordered, so nearby)
  /// points, for the atoms that matter anywhere in it. `free(a, r)`, the
  /// free-atom densities, decides which do: an atom whose free share of the
  /// free promolecule is below `share_floor` at every point of the block
  /// is left out there. Its share stays of that order (near another
  /// nucleus, mostly), so it loses ~1e-6 of a few core electrons: hexamine's
  /// charges move by 6e-6 e, for a third fewer (point, atom) pairs.
  template <typename Free>
  IsaModel(const MolecularPoints &grid, const Mat3N &centres,
           const RadialBSplines &basis, const Free &free)
      : m_grid(grid), m_centres(centres), m_basis(basis),
        m_na(centres.cols()), m_nb(basis.size()) {
    const Eigen::Index n = grid.size();
    for (Eigen::Index lo = 0; lo < n; lo += block)
      m_blocks.push_back({lo, static_cast<int>(std::min(block, n - lo)), {}});
    occ::parallel::parallel_for(size_t(0), m_blocks.size(), [&](size_t i) {
      Block &blk = m_blocks[i];
      std::vector<bool> near(m_na, false);
      Vec f(m_na);
      for (Eigen::Index p = blk.lo; p < blk.lo + blk.m; p++) {
        const Vec3 x(grid.x(p), grid.y(p), grid.z(p));
        for (Eigen::Index a = 0; a < m_na; a++)
          f(a) = free(a, (x - centres.col(a)).norm());
        const double cut = share_floor * f.sum();
        for (Eigen::Index a = 0; a < m_na; a++)
          near[a] = near[a] || f(a) >= cut;
      }
      for (Eigen::Index a = 0; a < m_na; a++)
        if (near[a])
          blk.atoms.push_back(static_cast<int>(a));
    });
    size_t widest = 0;
    for (const auto &blk : m_blocks)
      widest = std::max(widest, blk.atoms.size());
    m_work.resize(n_chunks());
    for (auto &w : m_work)
      w.resize(widest, m_nb, m_na);
    // int B_ak on the grid
    m_volume = Mat::Zero(m_nb, m_na);
    occ::parallel::parallel_for(size_t(0), m_work.size(), [&](size_t chunk) {
      Work &w = m_work[chunk];
      w.proj.setZero();
      for (size_t i = chunk; i < m_blocks.size(); i += m_work.size()) {
        const Block &blk = m_blocks[i];
        splines(blk, w);
        for (size_t j = 0; j < blk.atoms.size(); j++)
          for (int p = 0; p < blk.m; p++)
            add_projection(w, j, p, blk.atoms[j], grid.weights(blk.lo + p));
      }
    });
    for (const auto &w : m_work)
      m_volume += w.proj;
  }

  /// int B_ak on the grid: the integrals F needs to be consistent with the
  /// rest of it. A B-spline the grid does not resolve then has no say.
  const Mat &volume() const { return m_volume; }

  /// S of the Newton step: diag(sqrt(c / int B)), the KL metric.
  Vec scale(const Mat &c) const {
    const Mat s = c.cwiseQuotient(m_volume.cwiseMax(1e-300)).cwiseSqrt();
    return Eigen::Map<const Vec>(s.data(), s.size());
  }

  /// Points where rho0 is negligible carry no information, and the log would
  /// be undefined there; they are left out of F and its derivatives
  /// (horton-part's "sick" points).
  static bool healthy(double rho0) { return rho0 > negligible_density; }

  /// One sweep at coefficients c: rho0, F and the gradient's projection;
  /// `moved` against `previous` (at c_previous) if given; and the scaled
  /// Hessian if asked. Each block's B-splines are evaluated once into a
  /// per-thread buffer and every quantity is summed from there.
  ///
  /// In the Hessian, every pro-atom's own 4 x 4 block enters at each point,
  /// but pairs of pro-atoms only where both hold at least `hessian_share` of
  /// rho0: the cross terms are most of the cost (all pairs of the ~15 atoms
  /// near a point) and the rest are as small as the shares. The Hessian
  /// stays positive definite, and the line search on F checks its steps.
  State evaluate(const Mat &c, bool hessian, const State *previous = nullptr,
                 const Mat *c_previous = nullptr) const {
    State out;
    out.rho0.resize(m_grid.size());
    const Vec s = hessian ? scale(c) : Vec();
    occ::parallel::parallel_for(size_t(0), m_work.size(), [&](size_t chunk) {
      Work &w = m_work[chunk];
      w.proj.setZero();
      w.moved.setZero();
      w.F = 0.0;
      if (hessian) {
        w.pairs.clear();
        w.band.setZero();
      }
      for (size_t i = chunk; i < m_blocks.size(); i += m_work.size()) {
        const Block &blk = m_blocks[i];
        const int m = blk.m, na = static_cast<int>(blk.atoms.size());
        splines(blk, w);
        const double *__restrict grho = m_grid.rho.data() + blk.lo;
        double *__restrict wr = w.wr.data(), *__restrict inv = w.inv.data(),
                           *__restrict term = w.term.data(),
                           *__restrict f = w.f.data();
        for (int p = 0; p < m; p++)
          wr[p] = m_grid.weights(blk.lo + p) * grho[p];
        // rho0, and each atom's pro-atom value (into w.v)
        double *__restrict rho0 = out.rho0.data() + blk.lo;
        std::fill(rho0, rho0 + m, 0.0);
        for (int j = 0; j < na; j++) {
          const double *__restrict v = w.v.data() + j * block;
          values(w, j, m, c.col(blk.atoms[j]).data(), w.v.data() + j * block);
          for (int p = 0; p < m; p++)
            rho0[p] += v[p];
        }
        w.F += density_weights(m, rho0, grho, wr, inv, term, f);
        for (int j = 0; j < na; j++)
          for (int p = 0; p < m; p++)
            add_projection(w, j, p, blk.atoms[j], w.f[p]);
        if (previous) {
          const double *__restrict rho_prev = previous->rho0.data() + blk.lo;
          double *__restrict inv_prev = w.inv_prev.data();
          for (int p = 0; p < m; p++) {
            const bool ok = healthy(rho_prev[p]);
            const double i0 = 1.0 / (ok ? rho_prev[p] : 1.0);
            inv_prev[p] = ok ? i0 : 0.0;
          }
          for (int j = 0; j < na; j++) {
            const double *__restrict v = w.v.data() + j * block;
            const double *__restrict v_prev = w.v_prev.data();
            values(w, j, m, c_previous->col(blk.atoms[j]).data(),
                   w.v_prev.data());
            for (int p = 0; p < m; p++) {
              const bool ok = inv[p] > 0.0 && inv_prev[p] > 0.0;
              const double d =
                  wr[p] * std::abs(v[p] * inv[p] - v_prev[p] * inv_prev[p]);
              term[p] = ok ? d : 0.0;
            }
            double sum = 0.0;
            for (int p = 0; p < m; p++)
              sum += term[p];
            w.moved(blk.atoms[j]) += sum;
          }
        }
        if (hessian)
          add_hessian(blk, w, rho0, s);
      }
    });
    out.F = c.cwiseProduct(m_volume).sum();
    out.proj = Mat::Zero(m_nb, m_na);
    out.moved = Vec::Zero(m_na);
    for (const auto &w : m_work) {
      out.F += w.F;
      out.proj += w.proj;
      out.moved += w.moved;
    }
    if (hessian)
      out.hessian = assemble_hessian();
    return out;
  }

  /// Charges' and multipoles' integrals at the converged pro-atoms, over
  /// each atom's blocks only.
  AtomIntegrals integrate(const ProAtoms &pro, const Vec &rho0,
                          int max_rank) const {
    const int nlm = (max_rank + 1) * (max_rank + 1);
    std::vector<AtomIntegrals> part(m_work.size(), AtomIntegrals(m_na, nlm));
    occ::parallel::parallel_for(size_t(0), m_work.size(), [&](size_t chunk) {
      Work &w = m_work[chunk];
      AtomIntegrals &out = part[chunk];
      // solid_harmonics() is 1-based: one element beyond (max_rank + 1)^2
      Vec rlm(nlm + 1);
      double y[kNumShapeChannels];
      for (size_t i = chunk; i < m_blocks.size(); i += m_work.size()) {
        const Block &blk = m_blocks[i];
        splines(blk, w);
        for (size_t j = 0; j < blk.atoms.size(); j++) {
          const int b = blk.atoms[j];
          values(w, j, blk.m, pro.coefficients().col(b).data(), w.v.data());
          for (int p = 0; p < blk.m; p++) {
            const Eigen::Index q = blk.lo + p;
            const double pro_b = w.v[p];
            if (pro_b <= 0.0 || !healthy(rho0(q)))
              continue;
            const Vec3 rel = Vec3(m_grid.x(q), m_grid.y(q), m_grid.z(q)) -
                             m_centres.col(b);
            const double d = rel.norm();
            const double wp = m_grid.weights(q) * pro_b;
            const double wf = wp * m_grid.rho(q) / rho0(q);
            out.n_f(b) += wf;
            out.n_p(b) += wp;
            occ::dma::solid_harmonics(rel, max_rank, rlm);
            out.q_f.col(b) += wf * rlm.segment(1, nlm);
            out.q_p.col(b) += wp * rlm.segment(1, nlm);
            const Mat3 t =
                1.5 * rel * rel.transpose() - 0.5 * d * d * Mat3::Identity();
            out.quad_f[b] += wf * t;
            out.quad_p[b] += wp * t;
            out.m2_f(b) += wf * d * d;
            out.m2_p(b) += wp * d * d;
            if (d > 0.0) {
              real_spherical_harmonics(Vec3(rel / d), y);
              double rl = 1.0;
              for (int l = 1, ch = 1; l <= 4; l++) {
                rl *= d;
                for (; ch < (l + 1) * (l + 1); ch++)
                  out.shape(ch, b) += wf * rl * y[ch];
              }
            }
          }
        }
      }
    });
    for (size_t i = 1; i < part.size(); i++)
      part[0] += part[i];
    return part[0];
  }

private:
  static constexpr Eigen::Index block = 256;
  static constexpr double share_floor = 1e-6;
  static constexpr double hessian_share = 1e-3;

  struct Block {
    Eigen::Index lo{0};
    int m{0};
    std::vector<int> atoms; ///< those that matter anywhere in it
  };

  /// A Hessian kept as dense (basis x basis) blocks per touched atom pair.
  struct PairBlocks {
    int na{0}, nb{0};
    std::vector<int> slot; ///< (a, b) -> index into blocks, or -1
    std::vector<Mat> blocks;
    std::vector<std::pair<int, int>> pairs;
    size_t used{0};
    Mat &at(int a, int b) {
      int &s = slot[a * na + b];
      if (s < 0) {
        if (used == blocks.size())
          blocks.emplace_back(nb, nb);
        s = static_cast<int>(used++);
        blocks[s].setZero();
        pairs.emplace_back(a, b);
      }
      return blocks[s];
    }
    void clear() {
      for (const auto &[a, b] : pairs)
        slot[a * na + b] = -1;
      pairs.clear();
      used = 0;
    }
  };

  /// Per-thread buffers, allocated once and reused by every sweep.
  struct Work {
    Vec r;                 ///< (atom slot * block + point) distances
    std::vector<int> k;    ///< first B-spline index, or -1
    Vec b;                 ///< (atom slot * 4 + q) * block + point
    Vec v, v_prev, f;      ///< pro-atom values; per-point weights
    Vec band;              ///< (atom, k, d) own-atom Hessian band
    Vec wr, inv, inv_prev, term; ///< w rho, 1 / rho0 (0 if not healthy)
    Vec u;                 ///< (atom slot * 4 + q) * block + point, scaled
    std::vector<char> big; ///< atom slot * block + point: holds a share
    std::vector<int> sharing; ///< the slots holding a share anywhere
    Mat proj;
    Vec moved;
    double F{0.0};
    PairBlocks pairs;
    void resize(size_t atoms, int nb, Eigen::Index na) {
      r.resize(atoms * block);
      k.resize(atoms * block);
      b.resize(atoms * 4 * block);
      v.resize(atoms * block);
      v_prev.resize(block);
      f.resize(block);
      band = Vec::Zero(na * nb * 4);
      u.resize(atoms * 4 * block);
      wr.resize(block);
      inv.resize(block);
      inv_prev.resize(block);
      term.resize(block);
      big.resize(atoms * block);
      sharing.resize(atoms);
      proj = Mat::Zero(nb, na);
      moved = Vec::Zero(na);
      pairs.na = static_cast<int>(na);
      pairs.nb = nb;
      pairs.slot.assign(na * na, -1);
    }
  };

  size_t n_chunks() const {
    return std::min<size_t>(m_blocks.size(),
                            std::max(1, occ::parallel::get_num_threads()));
  }

  /// Every block atom's B-splines at every block point, into w.
  void splines(const Block &blk, Work &w) const {
    const double *x = m_grid.x.data() + blk.lo, *y = m_grid.y.data() + blk.lo,
                 *z = m_grid.z.data() + blk.lo;
    for (size_t j = 0; j < blk.atoms.size(); j++) {
      const Vec3 c = m_centres.col(blk.atoms[j]);
      double *r = w.r.data() + j * block;
      for (int p = 0; p < blk.m; p++) {
        const double dx = x[p] - c(0), dy = y[p] - c(1), dz = z[p] - c(2);
        r[p] = std::sqrt(dx * dx + dy * dy + dz * dz);
      }
      m_basis.eval(r, blk.m, w.k.data() + j * block,
                   w.b.data() + j * 4 * block, block);
    }
  }

  /// One atom's pro-atom values sum_q b_q c_(k+q) at the block's points.
  void values(const Work &w, size_t j, int m, const double *__restrict c,
              double *__restrict v) const {
    const int *__restrict k = w.k.data() + j * block;
    const double *__restrict b = w.b.data() + j * 4 * block;
    for (int p = 0; p < m; p++) {
      const bool in = k[p] >= 0;
      const int kk = in ? k[p] : 0;
      const double val = b[p] * c[kk] + b[block + p] * c[kk + 1] +
                         b[2 * block + p] * c[kk + 2] +
                         b[3 * block + p] * c[kk + 3];
      v[p] = in ? val : 0.0;
    }
  }

  void add_projection(Work &w, size_t j, int p, int atom, double f) const {
    const int k = w.k[j * block + p];
    if (k < 0 || f == 0.0)
      return;
    const double *b = w.b.data() + j * 4 * block + p;
    double *out = w.proj.col(atom).data() + k;
    for (int q = 0; q < 4; q++)
      out[q] += f * b[q * block];
  }

  /// The Hessian terms of one block, sum_p f_p u_p u_p^T with u the scaled
  /// B-splines. A pro-atom's own terms go into its band (B-splines k and
  /// k + d, d <= 3, are the only ones sharing a point); the terms between
  /// two pro-atoms enter, as the a < b block, only at points where both
  /// hold a share of at least hessian_share.
  void add_hessian(const Block &blk, Work &w, const double *rho0,
                   const Vec &s) const {
    const int na = static_cast<int>(blk.atoms.size()), m = blk.m;
    for (int p = 0; p < m; p++) // w.f was rho w / rho0, inv 1 / rho0 or 0
      w.f[p] *= w.inv[p];
    for (int j = 0; j < na; j++) {
      const int a = blk.atoms[j];
      const int *__restrict k = w.k.data() + j * block;
      const double *__restrict b = w.b.data() + j * 4 * block;
      const double *__restrict v = w.v.data() + j * block;
      const double *__restrict sa = s.data() + a * m_nb;
      double *__restrict u = w.u.data() + j * 4 * block;
      char *__restrict big = w.big.data() + j * block;
      scaled_splines<block>(m, k, b, sa, v, rho0, hessian_share, u, big);
      // row k + x of the band holds (k + x, k + x + d), d = 0..3: with u
      // padded by zeros each row is one 4-wide update
      double *__restrict band = w.band.data() + a * m_nb * 4;
      const double *__restrict f = w.f.data();
      for (int p = 0; p < m; p++) {
        if (k[p] < 0)
          continue;
        const double uu[8] = {u[p], u[block + p], u[2 * block + p],
                              u[3 * block + p], 0.0, 0.0, 0.0, 0.0};
        double *__restrict bk = band + 4 * k[p];
        for (int x = 0; x < 4; x++) {
          const double fx = f[p] * uu[x];
          for (int d = 0; d < 4; d++)
            bk[4 * x + d] += fx * uu[x + d];
        }
      }
    }
    // the cross terms, between the atoms holding a share somewhere here
    int n_sharing = 0;
    for (int j = 0; j < na; j++) {
      const char *big = w.big.data() + j * block;
      if (std::any_of(big, big + m, [](char c) { return c != 0; }))
        w.sharing[n_sharing++] = j;
    }
    for (int ia = 0; ia < n_sharing; ia++)
      for (int ib = ia + 1; ib < n_sharing; ib++) {
        const int ja = w.sharing[ia], jb = w.sharing[ib];
        const char *big_a = w.big.data() + ja * block,
                   *big_b = w.big.data() + jb * block;
        const int *ka = w.k.data() + ja * block, *kb = w.k.data() + jb * block;
        const double *ua = w.u.data() + ja * 4 * block,
                     *ub = w.u.data() + jb * 4 * block;
        const double *__restrict f = w.f.data();
        double *__restrict h = nullptr;
        for (int p = 0; p < m; p++) {
          if (!(big_a[p] && big_b[p]))
            continue;
          if (!h)
            h = w.pairs.at(blk.atoms[ja], blk.atoms[jb]).data();
          const double a4[4] = {ua[p], ua[block + p], ua[2 * block + p],
                                ua[3 * block + p]};
          double *__restrict col = h + kb[p] * m_nb + ka[p];
          for (int y = 0; y < 4; y++, col += m_nb) {
            const double fy = f[p] * ub[y * block + p];
            for (int x = 0; x < 4; x++)
              col[x] += fy * a4[x];
          }
        }
      }
  }

  /// The threads' bands and pair blocks summed into one sparse matrix.
  Eigen::SparseMatrix<double> assemble_hessian() const {
    PairBlocks &sum = m_work[0].pairs;
    Vec &band = m_work[0].band;
    for (size_t t = 1; t < m_work.size(); t++) {
      const PairBlocks &o = m_work[t].pairs;
      for (size_t i = 0; i < o.pairs.size(); i++) {
        const auto [a, b] = o.pairs[i];
        sum.at(a, b) += o.blocks[o.slot[a * o.na + b]];
      }
      band += m_work[t].band;
    }
    std::vector<Eigen::Triplet<double>> triplets;
    for (Eigen::Index a = 0; a < m_na; a++)
      for (int k = 0; k < m_nb; k++)
        for (int d = 0; d < 4 && k + d < m_nb; d++) {
          const double h = band((a * m_nb + k) * 4 + d);
          if (h == 0.0)
            continue;
          triplets.emplace_back(a * m_nb + k, a * m_nb + k + d, h);
          if (d > 0)
            triplets.emplace_back(a * m_nb + k + d, a * m_nb + k, h);
        }
    for (size_t i = 0; i < sum.pairs.size(); i++) {
      const auto [a, b] = sum.pairs[i];
      const Mat &h = sum.blocks[sum.slot[a * sum.na + b]];
      for (int y = 0; y < m_nb; y++)
        for (int x = 0; x < m_nb; x++)
          if (h(x, y) != 0.0) {
            triplets.emplace_back(a * m_nb + x, b * m_nb + y, h(x, y));
            triplets.emplace_back(b * m_nb + y, a * m_nb + x, h(x, y));
          }
    }
    const Eigen::Index n = m_nb * m_na;
    Eigen::SparseMatrix<double> h(n, n);
    h.setFromTriplets(triplets.begin(), triplets.end());
    return h;
  }

  const MolecularPoints &m_grid;
  const Mat3N &m_centres;
  const RadialBSplines &m_basis;
  Eigen::Index m_na;
  int m_nb;
  std::vector<Block> m_blocks;
  mutable std::vector<Work> m_work;
  Mat m_volume;
};

struct IsaResult {
  bool converged{false};
  int iterations{0};
  double change{0.0};
  Vec rho0; ///< the converged promolecule on the grid
};

/// Solves K y = rhs, K symmetric positive definite, by conjugate gradients
/// from the y given, preconditioned by K's diagonal blocks of size nb (one
/// pro-atom's B-splines), to a residual of tol |rhs|. Memory stays that of
/// K, where a sparse factorisation fills in (3x slower on a 72-atom
/// trimer). False if K proves not to be positive definite.
bool block_jacobi_cg(const Eigen::SparseMatrix<double> &K, const Vec &rhs,
                     Eigen::Index nb, double tol, Vec &y, int &iterations) {
  constexpr int max_iterations = 1000;
  const Eigen::Index n = K.rows(), n_blocks = n / nb;
  std::vector<Eigen::LLT<Mat>> blocks(n_blocks);
  for (Eigen::Index a = 0; a < n_blocks; a++) {
    blocks[a].compute(Mat(K.block(a * nb, a * nb, nb, nb)));
    if (blocks[a].info() != Eigen::Success)
      return false;
  }
  auto precondition = [&](const Vec &r) {
    Vec z(n);
    for (Eigen::Index a = 0; a < n_blocks; a++)
      z.segment(a * nb, nb) = blocks[a].solve(r.segment(a * nb, nb));
    return z;
  };
  Vec r = rhs - K * y, z = precondition(r), p = z;
  double rz = r.dot(z);
  const double target = tol * rhs.norm();
  for (int it = 0; it < max_iterations && r.norm() > target; it++) {
    const Vec Kp = K * p;
    const double pKp = p.dot(Kp);
    if (!(pKp > 0.0))
      return false;
    const double alpha = rz / pKp;
    y += alpha * p;
    r -= alpha * Kp;
    z = precondition(r);
    const double rz_next = r.dot(z);
    p = z + (rz_next / rz) * p;
    rz = rz_next;
    iterations++;
  }
  return true;
}

/// Minimise F from the free atoms: a few EM (plain ISA) steps, which are
/// cheap and robust far from the solution, then Levenberg-Marquardt damped
/// Newton.
///
/// The Newton step is taken in the KL metric diag(c / int B): with
/// S = diag(sqrt(c / int B)) it solves (S H S + mu I) y = -S g, dc = S y, so
/// that mu interpolates between Newton (mu -> 0) and the EM step scaled by
/// 1 / mu, and coefficients heading for zero (emptied tails) are damped
/// rather than overshot. Each coefficient keeps at least 1% of its value: a
/// coefficient whose optimum is zero (its bound) approaches it geometrically,
/// where its effect on everything vanishes, and the rest take the Newton
/// step given that (projected Newton). Steps are accepted by Armijo on F.
/// The Newton equations are solved inexactly, by block-Jacobi CG.
///
/// Every trial point is one sweep of the grid that also gives the gradient
/// and Hessian there, so an accepted trial is already the next step's start.
///
/// Converged when a full near-Newton step (mu <= 1e-3) changes no pro-atom's
/// population, nor moves any stockholder atom w_a rho (L1, in electrons), by
/// more than isa_charge_tolerance / 10.
IsaResult run_isa(const StockholderSettings &settings, const IsaModel &model,
                  ProAtoms &pro) {
  constexpr int n_em = 2;
  constexpr double floor_fraction = 0.01;
  constexpr double armijo = 1e-4;
  constexpr int max_attempts = 6; // mu x 10 each
  constexpr double newton_mu = 1e-3;
  // Damping never drops below this: undamped, the step runs far along the
  // directions the grid barely sees, fails Armijo, and costs a few
  // line-search sweeps before the damping comes back.
  constexpr double min_mu = 1e-6;
  constexpr double safety = 10.0;
  constexpr int max_active_rounds = 4;
  // Newton steps solved to this relative residual: as many Newton steps as
  // exact solves (X23, the 72-atom trimer), for a third of the CG work
  constexpr double newton_forcing = 1e-4;
  const double tol = settings.isa_charge_tolerance / safety;

  Mat &c = pro.coefficients();
  const Mat &vol_all = model.volume();
  const Eigen::Index n = c.size();

  using clock = std::chrono::steady_clock;
  auto seconds = [](clock::time_point t) {
    return std::chrono::duration<double>(clock::now() - t).count();
  };
  double t_sweep = 0.0, t_solve = 0.0;
  int n_sweeps = 0, n_cg = 0;
  auto sweep = [&](const Mat &x, const IsaModel::State *prev,
                   const Mat *c_prev, bool hessian = true) {
    const auto t0 = clock::now();
    auto s = model.evaluate(x, hessian, prev, c_prev);
    t_sweep += seconds(t0);
    n_sweeps++;
    return s;
  };

  auto em_step = [&](const Mat &c0, const Mat &projection) -> Mat {
    // a B-spline the grid does not resolve keeps its value
    return (vol_all.array() > 0.0)
        .select(c0.cwiseProduct(projection)
                    .cwiseQuotient(vol_all.cwiseMax(1e-300)),
                c0);
  };
  IsaModel::State state = model.evaluate(c, false);
  for (int k = 0; k < n_em; k++) {
    c = em_step(c, state.proj);
    state = k + 1 < n_em ? model.evaluate(c, false) : sweep(c, nullptr, nullptr);
  }

  Eigen::SparseMatrix<double> id(n, n);
  id.setIdentity();
  double mu = newton_mu, change = HUGE_VAL;
  int iter = 0;
  bool converged = false;
  for (; iter < settings.isa_max_iterations; ++iter) {
    const Mat g = vol_all - state.proj;
    const Vec scale = model.scale(c);
    const Vec gs = scale.cwiseProduct(Eigen::Map<const Vec>(g.data(), n));
    const Eigen::SparseMatrix<double> &A = state.hessian;

    // The Newton step from (S H S + mu) y = -S g, dc = S y, as a projected
    // Newton step: coefficients the step would take below `floor_fraction`
    // of their value are headed for zero (their bound), so they drop to
    // that floor and the rest solve with them held there. Truncating them
    // instead would leave the others' step answering a move they never make.
    auto newton_step = [&](double mu) -> std::optional<Vec> {
      const Eigen::SparseMatrix<double> M = A + mu * id;
      std::vector<bool> at_floor(n, false);
      Vec y = Vec::Zero(n);
      for (int round = 0; round < max_active_rounds; round++) {
        Vec y_fixed = Vec::Zero(n), keep = Vec::Ones(n);
        for (Eigen::Index i = 0; i < n; i++)
          if (at_floor[i]) {
            y_fixed(i) = (floor_fraction - 1.0) * c.data()[i] / scale(i);
            keep(i) = 0.0;
          }
        const Vec rhs = keep.cwiseProduct(-gs - M * y_fixed) + y_fixed;
        const Eigen::SparseMatrix<double> reduced =
            keep.asDiagonal() * M * keep.asDiagonal() +
            Eigen::SparseMatrix<double>((Vec::Ones(n) - keep).asDiagonal());
        // from the last round's step
        y = keep.cwiseProduct(y) + y_fixed;
        if (!block_jacobi_cg(reduced, rhs, c.rows(), newton_forcing, y,
                             n_cg))
          return std::nullopt;
        // held coefficients the model would rather raise go free; those
        // the step takes below the floor are held
        const Vec dc = scale.cwiseProduct(y);
        const Vec slope = M * y + gs;
        bool changed = false;
        for (Eigen::Index i = 0; i < n; i++) {
          const bool hold =
              at_floor[i] ? slope(i) >= 0.0
                          : c.data()[i] + dc(i) <
                                floor_fraction * c.data()[i];
          changed = changed || hold != at_floor[i];
          at_floor[i] = hold;
        }
        if (!changed)
          break;
      }
      return Vec(scale.cwiseProduct(y));
    };

    Mat trial = c;
    IsaModel::State next;
    double t = 1.0;
    bool accepted = false;
    for (int attempt = 0; attempt < max_attempts && !accepted; attempt++) {
      const auto t0 = clock::now();
      const auto dc = newton_step(mu);
      t_solve += seconds(t0);
      if (dc) {
        // a step cut back further than this is a poor model: damp instead
        for (t = 1.0; t >= 0.25; t *= 0.5) {
          for (Eigen::Index i = 0; i < n; i++)
            trial.data()[i] = std::max(c.data()[i] + t * (*dc)(i),
                                       floor_fraction * c.data()[i]);
          next = sweep(trial, &state, &c);
          if (next.F <= state.F + armijo * g.cwiseProduct(trial - c).sum()) {
            accepted = true;
            break;
          }
        }
      }
      if (!accepted)
        mu *= 10.0;
    }
    const bool full_step = accepted && t == 1.0 && mu <= newton_mu;
    if (!accepted) {
      // no usable Newton step: an EM step, which never increases F
      trial = em_step(c, state.proj);
      next = sweep(trial, &state, &c);
      mu = newton_mu;
    } else if (t == 1.0) {
      mu = std::max(0.1 * mu, min_mu);
    }

    change = (trial - c).cwiseProduct(vol_all).colwise().sum().cwiseAbs()
                 .maxCoeff();
    const double moved = next.moved.maxCoeff();
    c = std::move(trial);
    state = std::move(next);
    occ::log::debug("stockholder: ISA Newton step {}: t = {}, mu = {:.0e}, max |dN| "
                    "= {:.2e}, max stockholder move = {:.2e}, F = {:.10f}",
                    iter + 1, accepted ? t : 0.0, mu, change, moved, state.F);
    if (full_step && change < tol && moved < tol) {
      converged = true;
      break;
    }
  }
  occ::log::debug("stockholder: ISA time: {:.3f} s in {} sweeps, {:.3f} s in {} CG "
                  "iterations ({} unknowns, {} Hessian nonzeros)",
                  t_sweep, n_sweeps, t_solve, n_cg, n,
                  state.hessian.nonZeros());
  if (!converged)
    occ::log::warn("stockholder: ISA did not converge in {} Newton steps (max |dq| = "
                   "{:.2e} e vs target {:.1e})",
                   settings.isa_max_iterations, change,
                   settings.isa_charge_tolerance);
  return {converged, std::min(iter + 1, settings.isa_max_iterations), change,
          std::move(state.rho0)};
}

} // namespace

StockholderAtoms build_stockholder_atoms(const occ::qm::Wavefunction &wfn,
                                     const StockholderSettings &settings) {
  StockholderAtoms result;
  const auto &atoms = wfn.atoms;
  const size_t n_atoms = atoms.size();

  result.atomic_numbers = IVec(n_atoms);
  result.positions = Mat3N(3, n_atoms);
  for (size_t i = 0; i < n_atoms; i++) {
    result.atomic_numbers(i) = atoms[i].atomic_number;
    result.positions.col(i) = atoms[i].position();
  }

  // Effective nuclear charges: with an ECP the wavefunction carries only
  // valence electrons, so the bare atomic number would make q_net = Z - N come
  // out as the core electron count (e.g. +28 on iodine with def2-ECP) and
  // poison the charges, the CT activator and the long-range q_a q_b / R limit.
  // nuclear_charges() already subtracts basis.ecp_electrons() per atom.
  const Vec z_eff = wfn.nuclear_charges();

  // Free-atom densities for the stockholder weights use the *true* atomic
  // number: the weights are a partition of space and the Thakkar set is
  // all-electron. Only the nuclear charge is screened by the ECP.
  std::vector<SphericalAtom> free_atoms;
  free_atoms.reserve(n_atoms);
  for (size_t i = 0; i < n_atoms; i++)
    free_atoms.push_back(SphericalAtom::thakkar(result.atomic_numbers(i)));

  const auto [dirs, w_ang] = lebedev_sphere(settings.lebedev_points);
  const Eigen::Index n_ang = dirs.cols();

  const Vec r_sample =
      geomspace(settings.r_min, settings.r_max, settings.num_radial_sample);
  const Vec r_fine =
      geomspace(settings.r_min, settings.r_max_fine, settings.num_radial_fine);

  result.atoms.mutable_ref().resize(n_atoms);
  result.multipoles.assign(n_atoms, occ::dma::Mult(settings.max_rank));
  result.charges = Vec::Zero(n_atoms);
  result.nuclear_charges = z_eff;
  result.quadrupoles.assign(n_atoms, Mat3::Zero());
  result.dipoles.assign(n_atoms, Vec3::Zero());
  result.second_moments = Vec::Zero(n_atoms);
  result.rotation = Mat3::Identity();
  result.channel_radii = r_sample;
  result.shape_channels.assign(n_atoms, Mat::Zero(N_SHAPE, r_sample.size()));
  result.shape_shift = Mat::Zero(kNumShapeChannels, n_atoms);
  result.shape_moments = Mat::Zero(kNumShapeChannels, n_atoms);

  if (settings.max_rank > 2) {
    // Only the multipole-multipole term benefits. The other aspherical term --
    // the remainder's moments in the spherical atoms' *penetrating* Gauss field
    // -- is fixed at dipole + quadrupole + trace in a spherical-atom
    // electrostatics, because each rank needs its own Gauss-law expression. That term is the
    // larger of the two (0.89 vs 0.52 kJ/mol over 10 test systems), so rank 2 is
    // balanced while rank 4 is hexadecapoles in the small term and quadrupoles
    // in the big one.
    occ::log::warn("stockholder: max_rank = {} raises only the multipole-multipole "
                   "term; the larger aspherical-in-Gauss-field term stays at "
                   "dipole+quadrupole, so the aspherical treatment is no longer "
                   "self-consistent. max_rank = 2 is the balanced choice.",
                   settings.max_rank);
  }

  const int nlm = (settings.max_rank + 1) * (settings.max_rank + 1);
  const Vec dr_sample = radial_weights(r_sample);

  auto t_last = std::chrono::steady_clock::now();
  auto lap = [&t_last] {
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - t_last).count();
    t_last = now;
    return dt;
  };
  // --- phase 1: the molecular density on every atom's spheres --------------
  // Most of the build, and independent of the partition, which only re-weights
  // these values. Shell screening at 1e-12 on |phi| is numerically invisible
  // and removes the memory traffic that binds collocation far from a nucleus.
  const Vec shell_extents =
      settings.screening_threshold > 0.0
          ? occ::gto::evaluate_decay_cutoff(wfn.basis,
                                            settings.screening_threshold)
          : Vec();
  const std::vector<Vec> rho_mol_all = density_on_spheres(
      wfn, result.positions, r_sample, dirs, shell_extents);

  const StockholderGrid grid =
      make_stockholder_grid(r_sample, w_ang, dirs, result.positions);

  // Harmonics of the quadrature directions: they depend only on k, so evaluate
  // them once rather than once per (atom, radius, direction).
  Mat y_ang(kNumShapeChannels, n_ang);
  for (Eigen::Index k = 0; k < n_ang; k++)
    real_spherical_harmonics(dirs.col(k), y_ang.col(k).data());

  // --- phase 2: the pro-atoms, i.e. the partition's weight functions --------
  // Hirshfeld's are the Thakkar free atoms, looked up at full resolution so
  // that path stays bit-identical to the pre-ISA implementation. ISA's start
  // there and are optimised on the molecular grid the results are integrated
  // on.
  const bool isa = settings.partition == StockholderPartition::ISA;
  std::unique_ptr<RadialBSplines> basis;
  std::unique_ptr<ProAtoms> pro;
  AtomIntegrals ints;
  const double t_spheres = lap();
  if (isa) {
    const MolecularPoints mol_grid =
        isa_grid(wfn, result.positions, settings, shell_extents);
    const double t_grid = lap();
    // knots isa_shells_per_knot of the coarsest atom grid's shells apart
    basis = std::make_unique<RadialBSplines>(
        std::max(isa_knot_r_core, mol_grid.shell_core),
        isa_shells_per_knot * mol_grid.shell_step, settings.r_max);
    pro = std::make_unique<ProAtoms>(*basis, n_atoms);
    for (size_t a = 0; a < n_atoms; a++)
      for (int k = 0; k < basis->size(); k++)
        pro->coefficients()(k, a) = free_atoms[a].rho(basis->greville(k));
    const IsaModel model(mol_grid, result.positions, *basis,
                         [&](size_t a, double r) {
                           return free_atoms[a].rho(r);
                         });
    const double t_model = lap();
    const IsaResult r = run_isa(settings, model, *pro);
    const double t_optimise = lap();
    result.isa_converged = r.converged;
    result.isa_iterations = r.iterations;
    result.isa_change = r.change;
    ints = model.integrate(*pro, r.rho0, settings.max_rank);
    const double t_integrate = lap();
    occ::log::debug("stockholder: ISA: {} points, {} B-splines per atom, {} Newton "
                    "steps; {:.3f} s: spheres {:.3f}, grid {:.3f}, model "
                    "{:.3f}, optimise {:.3f}, integrate {:.3f}",
                    mol_grid.size(), basis->size(), r.iterations,
                    t_spheres + t_grid + t_model + t_optimise + t_integrate,
                    t_spheres, t_grid, t_model, t_optimise, t_integrate);
    occ::log::debug("stockholder: ISA grid holds {:.8f} electrons; pro-atoms off "
                    "their atoms by at most {:.2e} e",
                    ints.n_f.sum(),
                    (ints.n_f - pro->populations()).cwiseAbs().maxCoeff());
  }
  auto pro_density = [&](size_t j, double d) {
    return isa ? pro->at(j, d) : free_atoms[j].rho(d);
  };

  // Keep the converged pro-atoms: they are the partition, and occ::xdm needs
  // them to weight the dispersion the same way. For Hirshfeld these are the
  // Thakkar free atoms, so handing them to XDM reproduces what it already does.
  {
    auto pro_out = std::make_shared<std::vector<Vec>>(n_atoms);
    for (size_t j = 0; j < n_atoms; j++)
      (*pro_out)[j] = r_sample.unaryExpr(
          [&](double r) { return pro_density(j, r); });
    result.proatom_radii = r_sample;
    result.proatom_densities = std::move(pro_out);
  }

  const Vec pro_cut = proatom_cutoffs(r_sample, n_atoms, pro_density,
                                      settings.proatom_screening_threshold);
  const Vec *pro_cut_ptr =
      settings.proatom_screening_threshold > 0.0 ? &pro_cut : nullptr;

  // --- phase 3: spherical atoms and the aspherical remainder ----------------
  // Threaded over atoms; every write is indexed by `a`. mutable_ref() detaches
  // the copy-on-write buffer, so it is hoisted out of the threads.
  auto &atoms_out = result.atoms.mutable_ref();
  occ::parallel::parallel_for(size_t(0), n_atoms, [&](size_t a) {
    const Vec &rho_mol = rho_mol_all[a];
    // One final pass so the weights and the spherical average are mutually
    // consistent: d' = w_a rho_mol - rho_a^sph has to carry ~zero monopole.
    Vec w_a;
    const Vec rho_sph =
        stockholder_pass(a, grid, n_atoms, rho_mol, pro_density, &w_a,
                         pro_cut_ptr);

    // Angular channels of the same partitioned density, on the same quadrature.
    // int f dOmega = 4 pi sum_k w_ang(k) f(Omega_k), since the Lebedev weights
    // sum to 1. Channel 0 is sqrt(4 pi) <rho>, so c = chan/chan(0) normalises out.
    {
      Mat chan = Mat::Zero(N_SHAPE, r_sample.size());
      for (Eigen::Index i = 0; i < r_sample.size(); i++) {
        for (Eigen::Index k = 0; k < n_ang; k++) {
          const double f = 4.0 * std::numbers::pi_v<double> *
                           w_a(i * n_ang + k) * rho_mol(i * n_ang + k) * w_ang(k);
          chan.col(i) += f * y_ang.col(k).head(N_SHAPE);
        }
      }
      result.shape_channels[a] = std::move(chan);
    }

    // Anisotropic wall shift: the radius of this atom's own isodensity surface
    // as a function of direction, expanded through l = 4. See
    // StockholderAtoms::shape_shift for what the repulsion does with it.
    {
      constexpr double pi = std::numbers::pi_v<double>;
      const Eigen::Index nr = r_sample.size();
      const double rho_ref = settings.shape_isovalue;
      Vec sigma(n_ang);
      for (Eigen::Index k = 0; k < n_ang; k++) {
        // Scan *inward* for the first crossing, i.e. take the outermost one. A
        // ray can re-cross the isovalue further in (this atom's density is not
        // monotonic once a bonded neighbour pulls on it), and the surface that
        // faces the other monomer is the outer one.
        Eigen::Index i = nr - 1;
        double rho_in = 0.0;
        for (; i >= 0; --i) {
          rho_in = w_a(i * n_ang + k) * rho_mol(i * n_ang + k);
          if (rho_in >= rho_ref)
            break;
        }
        if (i < 0) {
          // Never reaches the isovalue anywhere along this ray. Physically this
          // does not happen (the nuclear cusp is orders of magnitude above it);
          // fall back to the innermost radius so the mean stays finite.
          sigma(k) = r_sample(0);
          continue;
        }
        if (i >= nr - 1) {
          sigma(k) = r_sample(nr - 1);
          continue;
        }
        const double rho_out =
            w_a((i + 1) * n_ang + k) * rho_mol((i + 1) * n_ang + k);
        // Interpolate in log rho: the density is exponential out here, so a
        // linear interpolant would bias the surface inward.
        double t = 0.0;
        if (rho_out > 0.0 && rho_in > rho_out)
          t = (std::log(rho_in) - std::log(rho_ref)) /
              (std::log(rho_in) - std::log(rho_out));
        sigma(k) = r_sample(i) + t * (r_sample(i + 1) - r_sample(i));
      }
      // Lebedev weights sum to 1, so this is the angular mean. Subtracting it
      // makes the l = 0 coefficient exactly zero, leaving the spherically
      // averaged wall as whatever the pair table already says it is.
      const double sigma_bar = sigma.dot(w_ang);
      Vec c = Vec::Zero(kNumShapeChannels);
      for (Eigen::Index k = 0; k < n_ang; k++)
        c += (4.0 * pi * w_ang(k) * (sigma_bar - sigma(k))) * y_ang.col(k);
      result.shape_shift.col(a) = c;

      // How much of the surface does l <= 4 actually capture? The Lebedev grid
      // is exact through l = 13, so the residual here is truncation and not
      // quadrature -- it is the honest answer to "would more ranks help", and
      // it is worth having before paying for them: the channels share the same
      // constant and are ~5x the cost of this.
      {
        // Unweighted over the grid directions: this Lebedev rule (order 13,
        // 74 points) carries NEGATIVE weights, so a weighted sum of squares is
        // not a norm and reports nonsense like "103% of variance captured".
        double ss_res = 0.0, ss_tot = 0.0, worst = 0.0;
        for (Eigen::Index k = 0; k < n_ang; k++) {
          const double truth = sigma_bar - sigma(k);
          const double d = truth - c.dot(y_ang.col(k));
          ss_res += d * d;
          ss_tot += truth * truth;
          worst = std::max(worst, std::abs(d));
        }
        const double rms_res = std::sqrt(ss_res / n_ang);
        const double rms_sig = std::sqrt(ss_tot / n_ang);
        occ::log::debug(
            "shape_shift atom {} ({}): signal rms {:.4f} bohr, residual rms "
            "{:.4f} ({:.0f}% of signal), max residual {:.4f} bohr",
            a, core::Element(result.atomic_numbers(a)).symbol(), rms_sig,
            rms_res, rms_sig > 0 ? 100.0 * rms_res / rms_sig : 0.0, worst);
      }
    }

    // z_eff, not Z: for an ECP basis the core electrons are gone from the
    // density and must be gone from the nuclear charge too, or the atom carries
    // a spurious net charge of exactly the ECP core size.
    if (isa) {
      // At the fixed point the pro-atom is the atom's spherical average; it
      // carries the atom's electrons as integrated on the molecular grid, off
      // by only the pro-atom discretisation (logged above), which the scale
      // takes up so that the remainder has no monopole.
      atoms_out[a] = SphericalAtom(
          z_eff(a), r_fine,
          r_fine.unaryExpr([&](double r) { return pro->at(a, r); }));
      atoms_out[a].renormalize_electrons(ints.n_f(a));
      result.charges(a) = z_eff(a) - ints.n_f(a);
      const double scale = ints.n_f(a) / ints.n_p(a);
      // charge convention: electrons negative
      result.multipoles[a].q.head(nlm) = scale * ints.q_p.col(a) - ints.q_f.col(a);
      result.quadrupoles[a] = scale * ints.quad_p[a] - ints.quad_f[a];
      result.second_moments(a) = scale * ints.m2_p(a) - ints.m2_f(a);
      const Vec &q = result.multipoles[a].q;
      result.dipoles[a] = Vec3(q(2), q(3), q(1));
      result.shape_moments.col(a) = ints.shape.col(a);
      return;
    }
    atoms_out[a] = SphericalAtom(
        z_eff(a), r_fine, resample_log(r_sample, rho_sph, r_fine));
    result.charges(a) = atoms_out[a].net_charge();
    result.shape_moments.col(a) =
        channel_moments(r_sample, result.shape_channels[a]);

    // Multipoles of the aspherical remainder d' = w_a rho_mol - rho_a^sph, in
    // the charge convention (electrons negative). The spherical part takes the
    // whole monopole, so Q00 comes out ~0 by construction; it is computed
    // rather than forced so it can serve as a consistency check.
    //
    // Integrated on the same radial x angular quadrature: d' is localised on
    // atom a and its moments are smooth integrands there.
    // solid_harmonics() uses 1-based locations (kq at index k^2 + 1 ...), so the
    // buffer needs one extra element beyond (max_rank+1)^2 -- its own bounds
    // check does not catch this and rank 2 writes past the end otherwise.
    Vec q = Vec::Zero(nlm);
    Vec rlm = Vec::Zero(nlm + 1);
    Mat3 quad = Mat3::Zero();
    double m2 = 0.0;
    for (Eigen::Index i = 0; i < r_sample.size(); i++) {
      const double ri = r_sample(i);
      const double vol =
          4.0 * std::numbers::pi_v<double> * ri * ri * dr_sample(i);

      for (Eigen::Index k = 0; k < n_ang; k++) {
        const Eigen::Index p = i * n_ang + k;
        const double d_charge =
            -(w_a(p) * rho_mol(p) - atoms_out[a].rho(ri));
        if (d_charge == 0.0)
          continue;
        const Vec3 rel = ri * dirs.col(k);
        // Cartesian traceless quadrupole + second moment, on the same quadrature
        const double dv = d_charge * vol * w_ang(k);
        const double r2 = rel.squaredNorm();
        quad += dv * (1.5 * rel * rel.transpose() - 0.5 * r2 * Mat3::Identity());
        m2 += dv * r2;

        occ::dma::solid_harmonics(rel, settings.max_rank, rlm);
        // 4 pi r^2 dr * w_ang already accounts for the full solid angle;
        // rlm(1..nlm) maps onto Mult::q(0..nlm-1) (same Stone ordering).
        q += (d_charge * vol * w_ang(k)) * rlm.segment(1, nlm);
      }
    }
    result.multipoles[a].q.head(nlm) = q;
    result.quadrupoles[a] = quad;
    result.second_moments(a) = m2;
    // Cartesian dipole from the Stone components: (Q11c, Q11s, Q10) = (x, y, z).
    result.dipoles[a] = Vec3(q(2), q(3), q(1));
  });

  return result;
}

void StockholderAtoms::renormalize_charges(const Vec &target_charges) {
  for (size_t a = 0; a < atoms.size(); a++) {
    // electrons N = Z_eff - q; rescale the spherical density to hit it exactly.
    atoms.mutable_ref()[a].renormalize_electrons(nuclear_charges(a) -
                                                 target_charges(a));
    charges(a) = atoms[a].net_charge();
    // The spherical part now carries the whole (exact) monopole, so drop any
    // residual monopole from the aspherical remainder to avoid double counting.
    if (multipoles[a].q.size() > 0)
      multipoles[a].q(0) = 0.0;
  }
}

void StockholderAtoms::renormalize_total_charge(double total_charge) {
  const Eigen::Index n = charges.size();
  if (n == 0)
    return;
  const double leak = (charges.sum() - total_charge) / static_cast<double>(n);
  renormalize_charges((charges.array() - leak).matrix());
}

double wall_shift(const StockholderAtoms &atoms, size_t a, const Vec3 &u_lab) {
  if (atoms.shape_shift.cols() <= static_cast<Eigen::Index>(a))
    return 0.0;
  double y[kNumShapeChannels];
  // `rotation` is body -> lab, so its transpose takes the interatomic direction
  // into the frame the coefficients live in.
  real_spherical_harmonics(Vec3(atoms.rotation.transpose() * u_lab), y);
  return Eigen::Map<const Vec>(y, kNumShapeChannels).dot(atoms.shape_shift.col(a));
}

StockholderAtoms StockholderAtoms::transformed(const Mat3 &rotation,
                                           const Vec3 &translation) const {
  StockholderAtoms out;
  // Rotation-invariant per-atom scalars and the spherically-averaged atoms
  // themselves carry through unchanged.
  out.atomic_numbers = atomic_numbers;
  out.nuclear_charges = nuclear_charges;
  out.atoms = atoms;
  out.charges = charges;
  out.second_moments = second_moments;

  // p -> R p + t (bohr), matching Wavefunction::apply_transformation.
  out.positions = (rotation * positions).colwise() + translation;

  // The Stone multipoles stay in the body frame; the T-tensor engine applies
  // this composed body->lab rotation via the Cartesian rotation kernel.
  out.multipoles = multipoles;
  // Body-frame like the Stone multipoles: carried, not rotated. Consumers take
  // the interatomic direction into the body frame with `rotation` instead.
  out.channel_radii = channel_radii;
  out.shape_channels = shape_channels;
  out.shape_shift = shape_shift;
  out.shape_moments = shape_moments;
  out.proatom_radii = proatom_radii;
  out.proatom_densities = proatom_densities; // shared, not copied
  out.rotation = rotation * this->rotation;

  // The Cartesian dipole and quadrupole feed the direct Gauss-field terms, so
  // they are carried in the lab frame: d -> R d, Q -> R Q R^T.
  out.dipoles.reserve(dipoles.size());
  for (const auto &d : dipoles)
    out.dipoles.push_back(rotation * d);
  out.quadrupoles.reserve(quadrupoles.size());
  for (const auto &q : quadrupoles)
    out.quadrupoles.push_back(rotation * q * rotation.transpose());

  return out;
}

} // namespace occ::dma
