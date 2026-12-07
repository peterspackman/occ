#include "detail.h"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <fmt/core.h>
#include <numbers>
#include <numeric>
#include <occ/dma/stockholder.h>
#include <occ/core/eeq.h>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/core/units.h>
#include <occ/desxff/derive.h>
#include <occ/sht/quadrature.h>
#include <occ/xdm/xdm.h>
#include <stdexcept>

namespace occ::desxff {

namespace {

constexpr double kPi = std::numbers::pi;

// The cloud's fit (es_params): the atom's potential sampled on a log grid
// (Bohr), and the widths tried, a log grid over every ES width seen in
// organic crystals; residuals relative, below kMinPenetration absolute.
constexpr double kPotentialGridLow = 0.02, kPotentialGridHigh = 14.0;
constexpr int kPotentialGridPoints = 160;
constexpr double kWidthLow = 0.15, kWidthHigh = 2.0;
constexpr int kWidthPoints = 200;
constexpr double kMinPenetration = 1e-6;
// The exchange monopole's fit (ex_params): S_aa on a linear grid in R
// (Bohr); at least kMinWindowPoints in the overlap window, or else the
// kNearestPoints nearest it in log S.
constexpr double kOverlapGridLow = 1.0, kOverlapGridHigh = 12.0;
constexpr int kOverlapGridPoints = 111;
constexpr int kMinWindowPoints = 3, kNearestPoints = 5;
// Angular quadrature of the ES moments (Gauss-Legendre in cos theta x
// uniform phi): exact for the products of degree <= 6 it integrates.
constexpr int kThetaPoints = 24, kPhiPoints = 48;
// Directions the exchange set's anisotropic wall is fitted on.
constexpr int kWallDirections = 302;
// sp atoms: C with an EEQ coordination number below 2.5, N below 1.5
// (UFF's C_1 and N_1).
constexpr double kSpCarbonCN = 2.5, kSpNitrogenCN = 1.5;
// Bonds: d < kBondFactor (r_i + r_j).
constexpr double kBondFactor = 1.2;
// Two equal diffuse dipoles of width w polarise without bound once
// alpha > 48 w^3 (the induction's dipole-dipole tensor at contact).
constexpr double kDipoleCatastrophe = 48.0;

/// The bond increments must reproduce the ISA charges to rounding: they are
/// an exact solution whenever each fragment's charge is shared out first.
constexpr double kBondChargeTolerance = 1e-8;

/// numpy.geomspace(a, b, n)
std::vector<double> geomspace(double a, double b, int n) {
  std::vector<double> out(n);
  const double la = std::log(a), lb = std::log(b);
  for (int i = 0; i < n; ++i)
    out[i] = std::exp(la + (lb - la) * i / (n - 1));
  out.front() = a;
  out.back() = b;
  return out;
}

/// numpy.linspace(a, b, n)
std::vector<double> linspace(double a, double b, int n) {
  std::vector<double> out(n);
  for (int i = 0; i < n; ++i)
    out[i] = a + (b - a) * i / (n - 1);
  out.back() = b;
  return out;
}

/// Minimum-norm least squares, as numpy.linalg.lstsq(rcond=None): singular
/// values below eps max(m, n) times the largest are dropped. The exchange
/// sets' design matrix is rank deficient by construction (a rank-2 trace is a
/// monopole on a sphere), so the minimum-norm choice matters.
Vec lstsq(const Mat &A, const Vec &b) {
  Eigen::JacobiSVD<Mat> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  svd.setThreshold(std::numeric_limits<double>::epsilon() *
                   std::max(A.rows(), A.cols()));
  return svd.solve(b);
}

/// n directions on a Fibonacci (golden-angle) sphere.
Mat3N fibonacci_sphere(int n) {
  Mat3N p(3, n);
  for (int k = 0; k < n; ++k) {
    const double i = k + 0.5;
    const double z = 1.0 - 2.0 * i / n;
    const double phi = kPi * (1.0 + std::sqrt(5.0)) * i;
    const double s = std::sqrt(1.0 - z * z);
    p.col(k) = Vec3(s * std::cos(phi), s * std::sin(phi), z);
  }
  return p;
}

/// A point charge with a unit exponential cloud of width w (SI Eq. 6 with one
/// point), as a function of r.
double point_cloud(double r, double w) {
  return (1.0 - (1.0 + 0.5 * r / w) * std::exp(-r / w)) / r;
}

/// (q_c, w): the cloud whose potential, with q - q_c on the nucleus, best
/// matches the atom's own over [lo, hi]:
/// relative least squares in the penetration V - q/r, linear in q_c at each w
/// of a log grid.
std::pair<double, double> es_params(const dma::SphericalAtom &atom, double lo,
                                    double hi) {
  const auto rg =
      geomspace(kPotentialGridLow, kPotentialGridHigh, kPotentialGridPoints);
  const double q = atom.net_charge();
  std::vector<double> r, pen, wt;
  for (double x : rg) {
    if (x < lo || x > hi)
      continue;
    const double p = atom.potential(x) - q / x;
    r.push_back(x);
    pen.push_back(p);
    wt.push_back(1.0 / std::max(std::abs(p), kMinPenetration));
  }
  double best_e = std::numeric_limits<double>::infinity(), best_q = 0,
         best_w = 0;
  for (double w : geomspace(kWidthLow, kWidthHigh, kWidthPoints)) {
    double gg = 0, gp = 0;
    std::vector<double> g(r.size());
    for (size_t k = 0; k < r.size(); ++k) {
      g[k] = point_cloud(r[k], w) - 1.0 / r[k];
      gg += (wt[k] * g[k]) * (wt[k] * g[k]);
      gp += (wt[k] * g[k]) * (wt[k] * pen[k]);
    }
    const double qc = gp / gg;
    double e = 0;
    for (size_t k = 0; k < r.size(); ++k) {
      const double d = wt[k] * (qc * g[k] - pen[k]);
      e += d * d;
    }
    if (e < best_e) {
      best_e = e;
      best_q = qc;
      best_w = w;
    }
  }
  return {best_q, best_w};
}

/// (q_x, w_x): log S_aa^p = 2 log q_x - R / w_x over the overlap window
/// (a straight-line fit in R).
std::pair<double, double> ex_params(const dma::SphericalAtom &atom, double p,
                                    double lo, double hi) {
  const auto rs =
      linspace(kOverlapGridLow, kOverlapGridHigh, kOverlapGridPoints);
  const int n = static_cast<int>(rs.size());
  std::vector<double> saa(n);
  for (int i = 0; i < n; ++i)
    saa[i] = std::max(
        0.0, dma::density_overlap(atom, atom, rs[i]));
  std::vector<int> sel;
  for (int i = 0; i < n; ++i)
    if (saa[i] >= lo && saa[i] <= hi)
      sel.push_back(i);
  if (static_cast<int>(sel.size()) < kMinWindowPoints) {
    // too steep to have three points in the window: the five nearest it
    const double mid = std::log(std::sqrt(lo * hi));
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    auto dist = [&](int i) {
      return std::abs(std::log(std::max(saa[i], 1e-300)) - mid);
    };
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b) { return dist(a) < dist(b); });
    sel.assign(idx.begin(), idx.begin() + kNearestPoints);
  }
  // straight line through (R, log S^p)
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  const double m = static_cast<double>(sel.size());
  for (int i : sel) {
    const double x = rs[i], y = p * std::log(saa[i]);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const double slope = (m * sxy - sx * sy) / (m * sxx - sx * sx);
  const double icpt = (sy - slope * sx) / m;
  return {std::exp(0.5 * icpt), -1.0 / slope};
}

/// The charge multipoles q(k), |k| = l <= 3, in the lab frame, of an ISA
/// atom's aspherical density remainder, from its real spherical harmonic
/// channels: q(k) = -sum_m mom_lm int Y_lm(R^T n) n^k dOmega, with mom_lm the
/// channel moments int rho_a Y_lm r^l dV. Only the l = |k| part is known.
Set es_moments(const dma::StockholderAtoms &h, int a) {
  double mom[dma::kNumShapeChannels];
  for (int c = 0; c < dma::kNumShapeChannels; ++c)
    mom[c] = h.shape_moments(c, a);
  // angular integrals by Gauss-Legendre x uniform phi, exact for these degrees
  const auto [x, wx] = occ::sht::gauss_legendre_quadrature(kThetaPoints);
  constexpr int nphi = kPhiPoints;
  Set q{};
  for (int it = 0; it < x.size(); ++it)
    for (int ip = 0; ip < nphi; ++ip) {
      const double ct = x(it), st = std::sqrt(1.0 - ct * ct);
      const double ph = 2.0 * kPi * ip / nphi;
      const Vec3 n(st * std::cos(ph), st * std::sin(ph), ct);
      const double wq = wx(it) * (2.0 * kPi / nphi);
      double y[dma::kNumShapeChannels];
      dma::real_spherical_harmonics(Vec3(h.rotation.transpose() * n), y);
      for (int l = 1; l <= 3; ++l) {
        double s = 0;
        for (int c = l * l; c < (l + 1) * (l + 1); ++c)
          s += y[c] * mom[c];
        for (int t = l; t >= 0; --t)
          for (int u = l - t; u >= 0; --u) {
            const int v = l - t - u;
            q[hermite_index(t, u, v)] -= wq * s * std::pow(n.x(), t) *
                                         std::pow(n.y(), u) *
                                         std::pow(n.z(), v);
          }
      }
    }
  return q;
}

/// The atom's rank <= 3 exchange set reproducing its anisotropic wall: on a
/// sphere of directions n, a unit exchange monopole of the same width at R0 n
/// sees q_x exp(-(R0 + delta(n)) / w), delta the ISA density's wall shift
/// (a least-squares fit over the directions).
Set ex_moments(const dma::StockholderAtoms &h, int a, double qx, double w,
               double s_mid) {
  const Mat3N pts = fibonacci_sphere(kWallDirections);
  const double R0 = w * std::log(qx * qx / s_mid);
  constexpr int order = 3;
  constexpr int nt = nhermsum(order);
  const int npt = static_cast<int>(pts.cols());
  Mat A(npt, kSetSize);
  Vec b(npt);
  constexpr double fact[] = {1, 1, 2, 6};
  for (int k = 0; k < npt; ++k) {
    const Vec3 body = pts.col(k);
    const Vec3 n = h.rotation * body;
    double y[dma::kNumShapeChannels];
    dma::real_spherical_harmonics(body, y);
    double delta = 0;
    for (int c = 1; c < dma::kNumShapeChannels; ++c)
      delta += y[c] * h.shape_shift(c, a);
    b(k) = qx * std::exp(-(R0 + delta) / w);
    // SI Eq. 5 of the set (first) with a unit monopole at R = R0 n
    const auto D = kernel_derivatives<order + 1>(
        R0, [&](const auto &x) { return kernels::exchange(x, w, w); });
    double T[nt];
    kernel_tensor<order>(R0 * n.x(), R0 * n.y(), R0 * n.z(), D.data(), T);
    for (int l = 0; l <= order; ++l)
      for (int t = l; t >= 0; --t)
        for (int u = l - t; u >= 0; --u) {
          const int v = l - t - u;
          const int i = hermite_index(t, u, v);
          A(k, i) = (l % 2 ? -1.0 : 1.0) * T[i] / (fact[t] * fact[u] * fact[v]);
        }
  }
  const Vec sol = lstsq(A, b);
  Set q{};
  for (int i = 0; i < kSetSize; ++i)
    q[i] = sol(i);
  return q;
}

/// The static charges of SI Eq. 8: bond increments q_b with
/// sum_b M_ab q_b + f_a = q_a, of minimum norm. Bond increments move charge
/// within a fragment (a connected part of the bond graph) but never change
/// its total, so each fragment's net charge is shared evenly between its
/// atoms as f_a; f is left empty for one neutral fragment, the paper's case.
struct StaticCharges {
  std::vector<double> bonds, atoms;
};

StaticCharges static_charges(int n,
                             const std::vector<std::array<int, 2>> &bonds,
                             const Vec &q, int charge) {
  // fragments by union-find over the bonds
  std::vector<int> root(n);
  std::iota(root.begin(), root.end(), 0);
  auto find = [&](int a) {
    while (root[a] != a)
      a = root[a] = root[root[a]];
    return a;
  };
  for (const auto &[i, j] : bonds)
    root[find(i)] = find(j);
  Vec share = Vec::Zero(n), count = Vec::Zero(n);
  for (int a = 0; a < n; ++a) {
    share(find(a)) += q(a);
    count(find(a)) += 1.0;
  }
  int fragments = 0;
  for (int a = 0; a < n; ++a)
    fragments += find(a) == a;
  StaticCharges out;
  Vec f = Vec::Zero(n);
  if (fragments > 1 || charge != 0) {
    for (int a = 0; a < n; ++a)
      f(a) = share(find(a)) / count(find(a));
    out.atoms.assign(f.data(), f.data() + n);
  }
  if (bonds.empty())
    return out;
  Mat M = Mat::Zero(n, bonds.size());
  for (size_t b = 0; b < bonds.size(); ++b) {
    M(bonds[b][0], b) = 1.0;
    M(bonds[b][1], b) = -1.0;
  }
  const Vec qb = lstsq(M, q - f);
  if ((M * qb + f - q).cwiseAbs().maxCoeff() > kBondChargeTolerance)
    throw std::runtime_error(
        "DES-XFF model0: the bond charges cannot reproduce the atomic charges");
  out.bonds.assign(qb.data(), qb.data() + qb.size());
  return out;
}

} // namespace

std::vector<std::array<int, 2>> model0_bonds(const std::vector<int> &Z,
                                             const Mat3N &positions) {
  // covalent radii (Angstrom) of the elements the constants were fitted on,
  // as the reference derivation has them
  auto radius = [](int z) {
    switch (z) {
    case 1:
      return 0.31;
    case 6:
      return 0.76;
    case 7:
      return 0.71;
    case 8:
      return 0.66;
    case 16:
      return 1.05;
    default:
      return static_cast<double>(occ::core::Element(z).covalent_radius());
    }
  };
  std::vector<std::array<int, 2>> bonds;
  const int n = static_cast<int>(Z.size());
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      const double d = (positions.col(i) - positions.col(j)).norm() *
                       occ::units::BOHR_TO_ANGSTROM;
      if (d < kBondFactor * (radius(Z[i]) + radius(Z[j])) && d > 0)
        bonds.push_back({i, j});
    }
  return bonds;
}

void require_closed_shell(const occ::core::Molecule &mol) {
  const int ne = mol.num_electrons();
  if (ne % 2 != 0 || mol.multiplicity() != 1)
    throw std::invalid_argument(fmt::format(
        "DES-XFF model0 needs a closed-shell monomer: {} electrons at charge "
        "{} and multiplicity {}",
        ne, mol.charge(), mol.multiplicity()));
}

MoleculeTemplate derive_model0(const qm::Wavefunction &wfn,
                               const Model0Settings &settings,
                               Model0Atoms *intermediates) {
  const auto &C = settings.constants;
  const int n = static_cast<int>(wfn.atoms.size());
  const int charge = wfn.charge();
  if (wfn.multiplicity() != 1 || !wfn.is_restricted())
    throw std::invalid_argument(fmt::format(
        "DES-XFF model0 needs a closed-shell (restricted) wavefunction; this "
        "one has multiplicity {}",
        wfn.multiplicity()));

  // the monomer's ISA atoms
  dma::StockholderSettings hs;
  hs.partition = dma::StockholderPartition::ISA;
  hs.lebedev_points = settings.lebedev_points;
  hs.num_radial_sample = settings.num_radial_sample;
  hs.isa_charge_tolerance = settings.isa_charge_tolerance;
  auto h = dma::build_stockholder_atoms(wfn, hs);
  occ::log::info("ISA: {} Newton steps, last charge change {:.2e}",
                 h.isa_iterations, h.isa_change);
  if (!h.isa_converged)
    throw std::runtime_error(fmt::format(
        "ISA did not converge in {} Newton steps (last charge change {:.2e})",
        h.isa_iterations, h.isa_change));
  // The ISA charges are integrated on a molecular grid, so they sum to the
  // molecule's charge to that grid's accuracy; more means a broken grid.
  constexpr double max_charge_leak = 1e-4;
  if (const double leak = h.charges.sum() - charge;
      std::abs(leak) > max_charge_leak)
    throw std::runtime_error(fmt::format(
        "ISA charges sum to {:+.2e} e off the molecular charge", leak));
  // the bond charges need the sum exact: share out what remains
  h.renormalize_total_charge(charge);

  // XDM with its classic Hirshfeld weights
  // only moments and polarisabilities enter, not XDM's damping
  xdm::XDM xdm(wfn.basis, charge);
  xdm.energy(wfn.mo);
  const Vec pol = xdm.polarizabilities();
  const Mat &moments = xdm.moments(); // M1, M2, M3 rows

  Model0Atoms d;
  d.q = Vec(n);
  d.q_cloud = Vec(n);
  d.w_es = Vec(n);
  d.q_ex = Vec(n);
  d.w_ex = Vec(n);
  d.q_ds = Vec(n);
  d.w_ds = Vec(n);
  d.polarizability = pol;
  d.ex_scale = Vec(n);
  d.es.resize(n);
  d.ex.resize(n);

  std::vector<int> Z(n);
  Mat3N pos(3, n);
  for (int a = 0; a < n; ++a) {
    Z[a] = wfn.atoms[a].atomic_number;
    pos.col(a) = Vec3(wfn.atoms[a].x, wfn.atoms[a].y, wfn.atoms[a].z);
  }

  // sp atoms (UFF C_1 / N_1 by EEQ coordination number)
  const Vec cn = occ::core::charges::eeq_coordination_numbers(
      Eigen::Map<const IVec>(Z.data(), n), pos * occ::units::BOHR_TO_ANGSTROM);
  d.sp.resize(n);
  for (int a = 0; a < n; ++a)
    d.sp[a] = (Z[a] == 6 && cn(a) < kSpCarbonCN) ||
              (Z[a] == 7 && cn(a) < kSpNitrogenCN);

  const double s_mid =
      std::pow(std::sqrt(C.overlap_window_low * C.overlap_window_high), C.p);
  const double amplitude = std::sqrt(C.exchange_scale);
  for (int a = 0; a < n; ++a) {
    const auto &atom = h.atoms[a];
    d.q(a) = atom.net_charge();
    std::tie(d.q_cloud(a), d.w_es(a)) =
        es_params(atom, C.es_fit_low, C.es_fit_high);
    std::tie(d.q_ex(a), d.w_ex(a)) =
        ex_params(atom, C.p, C.overlap_window_low, C.overlap_window_high);
    // XDM's self C6 and C8: C6 = alpha M1 / 2, C8 = 3/2 alpha M2
    const double m1 = moments(0, a), m2 = moments(1, a);
    const double c6 = 0.5 * pol(a) * m1, c8 = 1.5 * pol(a) * m2;
    if (!(c6 > 0) || !(c8 > 0))
      throw std::runtime_error(
          fmt::format("DES-XFF model0: atom {} has no XDM C6/C8", a));
    d.w_ds(a) = std::sqrt(c8 / c6);
    d.q_ds(a) = std::sqrt(c6) / std::pow(d.w_ds(a), 3);
    d.es[a] = es_moments(h, a);
    d.es[a][0] = d.q(a);
    d.ex[a] = ex_moments(h, a, d.q_ex(a), d.w_ex(a), s_mid);
    d.ex_scale(a) = (1.0 + C.kappa_sp * (d.sp[a] ? 1.0 : 0.0)) * amplitude;
  }

  MoleculeTemplate m;
  for (int a = 0; a < n; ++a)
    m.elements.push_back(occ::core::Element(Z[a]).symbol());
  m.bonds = model0_bonds(Z, pos);
  m.reference = pos;
  m.assign_frames();
  const auto R = m.axes(pos);

  Induction ind;
  ind.isotropic = true;
  auto charges = static_charges(n, m.bonds, d.q, charge);
  ind.bond_charges = std::move(charges.bonds);
  ind.atom_charges = std::move(charges.atoms);
  for (int a = 0; a < n; ++a) {
    const Mat3 Rt = R[a].transpose(); // reference axes -> local frame
    m.es.push_back(rotate_set(truncated(d.es[a], settings.es_rank), Rt));
    Set ex = d.ex[a];
    for (auto &v : ex)
      v *= d.ex_scale(a);
    m.ex.push_back(rotate_set(truncated(ex, settings.ex_rank), Rt));
    m.ds.push_back(Set{d.q_ds(a)});
    m.es_cloud.push_back(d.q_cloud(a));
    m.es_width.push_back(d.w_es(a));
    m.ex_width.push_back(d.w_ex(a));
    m.ds_width.push_back(d.w_ds(a));

    Set st = truncated(d.es[a], std::min(settings.es_rank, 2));
    st[0] = d.q_cloud(a);
    ind.static_set.push_back(rotate_set(st, Rt));
    ind.static_width.push_back(d.w_es(a));
    const double alpha = pol(a);
    ind.alpha.push_back({alpha, alpha, alpha, 0, 0, 0});
    const double floor =
        C.dipole_width_margin > 0
            ? std::cbrt(std::max(alpha, 0.0) /
                        (kDipoleCatastrophe * C.dipole_width_margin))
            : 0.0;
    ind.dipole_width.push_back(std::max(d.w_es(a), floor));
  }
  m.induction = std::move(ind);
  // linear molecules' (and atoms') sets are axial (spherical) but for the
  // noise of the ISA grid and of the exchange fit's directions: make them
  // exactly so, or the energy would follow the lab orientation
  const double asym = symmetrise_free_frames(m);
  if (asym > 0.0)
    occ::log::debug(
        "symmetrised axis-only frames' sets (largest change {:.1e})", asym);
  if (settings.datm) {
    Datm datm;
    for (int a = 0; a < n; ++a) {
      const double c6 = d.q_ds(a) * d.q_ds(a) * std::pow(d.w_ds(a), 6);
      datm.alpha.push_back(pol(a));
      // London: C6 = 3/4 alpha^2 omega for the atom with itself
      datm.omega.push_back(4.0 * c6 / (3.0 * pol(a) * pol(a)));
      datm.width.push_back(d.w_ds(a) * C.datm_width_scale);
    }
    m.datm = std::move(datm);
  }
  if (intermediates)
    *intermediates = std::move(d);
  return m;
}

Model model0(const std::vector<qm::Wavefunction> &wfns,
             const Model0Settings &settings,
             std::vector<Model0Atoms> *intermediates) {
  Model model;
  model.a6 = settings.constants.a6;
  model.a8 = settings.constants.a8;
  if (settings.datm)
    model.datm_cutoff = settings.constants.datm_cutoff;
  for (size_t i = 0; i < wfns.size(); ++i) {
    Model0Atoms d;
    model.molecules.push_back(derive_model0(wfns[i], settings, &d));
    model.molecules.back().name = fmt::format("molecule{}", i);
    if (intermediates)
      intermediates->push_back(std::move(d));
  }
  return model;
}

} // namespace occ::desxff
