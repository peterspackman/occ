#include "detail.h"
#include "ewald.h"
#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <fmt/core.h>
#include <numbers>
#include <occ/core/log.h>
#include <occ/core/parallel.h>
#include <occ/desxff/evaluator.h>
#include <occ/desxff/frames.h>
#include <occ/mults/cutoff_spline.h>
#include <occ/sht/quadrature.h>
#include <stdexcept>

namespace occ::desxff {

double taper(double r, double on, double off) {
  return occ::mults::evaluate_cutoff_spline(r, on, off, 3).value;
}

double taper_start(double cutoff, double width) {
  return width > 0 ? std::max(0.5 * cutoff, cutoff - width) : cutoff;
}

namespace {

constexpr int kN = kPairOrder + 1; // jet length for an energy tensor

// The induction's damped Newton (Levenberg-Marquardt on SI Eq. 16's energy):
// lambda grows by 4 from 1e-6 while a step fails, shrinks by 4 after one
// succeeds, and is abandoned past 1e12 (no step lowers the energy).
constexpr double kMinDamping = 1e-6, kMaxDamping = 1e12;
constexpr double kDampingIncrease = 4.0, kDampingDecrease = 0.25;
/// Within this factor of the gradient tolerance, a full Newton step that does
/// not lower the energy is rounding: the minimum is reached.
constexpr double kInductionStallFactor = 100.0;

// klasp's ranges: the clouds' penetration reaches 28 times the widest ES
// width (plus the taper), the induction's diffuse parts 30 times the widest
// induction width (exp(-30) of their short-range part: nothing).
constexpr double kDiffuseRange = 28.0, kInductionRange = 30.0;
// Core distances when the model gives none, Bohr (klasp's): H, other.
constexpr double kCoreDistanceH = 2.0, kCoreDistance = 3.0;
// A polarisability tensor with |det| below this (Bohr^9) is no polarisable
// site; a cell whose net charge exceeds kNeutralCell (e) is refused.
constexpr double kMinAlphaDeterminant = 1e-12;
constexpr double kNeutralCell = 1e-6;
// Gauss-Legendre points of the dispersion tail's radial integrals.
constexpr int kTailQuadraturePoints = 64;

using Tensor = PairTensor;

Tensor coulomb_tensor(const Vec3 &R) {
  return pair_tensor(R, coulomb_derivatives<kN>(R.norm()));
}

/// (F_es(r; wa, wb) - 1/r): what diffuseness adds to the point interaction.
Tensor penetration_tensor(const Vec3 &R, double wa, double wb) {
  if (wa <= 0 && wb <= 0)
    return Tensor{};
  return pair_tensor(R, [&](const Jet<kN> &x) {
    return kernels::electrostatic(x, wa, wb) - inverse(x);
  });
}

Set monopole(double q) {
  Set s{};
  s[0] = q;
  return s;
}

/// The rank-1 set of a unit vector along axis k.
Set unit_dipole(int k) {
  Set s{};
  s[1 + k] = 1.0;
  return s;
}

/// The 3x3 block M with d_i^T M d_j = contract(d_i, d_j, T).
Mat3 dipole_block(const Tensor &T) {
  Mat3 M;
  for (int k = 0; k < 3; ++k)
    for (int l = 0; l < 3; ++l)
      M(k, l) = contract(unit_dipole(k), unit_dipole(l), T.data());
  return M;
}

/// dE/dd_i of contract(d_i, q_j, T), which is linear in d_i.
Vec3 dipole_gradient(const Set &qj, const Tensor &T) {
  Vec3 g;
  for (int k = 0; k < 3; ++k)
    g(k) = contract(unit_dipole(k), qj, T.data());
  return g;
}

/// d taper / dr.
double taper_derivative(double r, double on, double off) {
  return occ::mults::evaluate_cutoff_spline(r, on, off, 3).first_derivative;
}

/// T(-R) from T(R): (-1)^|p|.
Tensor reversed(Tensor T) {
  for (int l = 1; l <= kPairOrder; l += 2)
    for (int k = nhermsum(l - 1); k < nhermsum(l); ++k)
      T[k] = -T[k];
  return T;
}

} // namespace

/// dE/d of every atom's lab-frame quantities, as the terms accumulate them.
struct TermDerivatives {
  explicit TermDerivatives(int n)
      : position(Mat3N::Zero(3, n)), es(n), ex(n), ds(n), static_point(n),
        alpha_inverse(n, Mat3::Zero()) {}
  Mat3N position; ///< at fixed lab-frame sets
  /// dE/dF of r -> F r for every atom and image at fixed lab-frame sets
  Mat3 virial{Mat3::Zero()};
  std::vector<Set> es, ex, ds, static_point;
  std::vector<Mat3> alpha_inverse;

  TermDerivatives &operator+=(const TermDerivatives &o) {
    position += o.position;
    virial += o.virial;
    for (size_t a = 0; a < es.size(); ++a) {
      for (int k = 0; k < kSetSize; ++k) {
        es[a][k] += o.es[a][k];
        ex[a][k] += o.ex[a][k];
        ds[a][k] += o.ds[a][k];
        static_point[a][k] += o.static_point[a][k];
      }
      alpha_inverse[a] += o.alpha_inverse[a];
    }
    return *this;
  }
};

namespace {

/// The share of a term one block of a parallel sum accumulates: its energy
/// and, for a gradient, its derivatives.
struct Partial {
  double energy{0};
  std::optional<TermDerivatives> d;
  Partial(int n, bool derivatives) {
    if (derivatives)
      d.emplace(n);
  }
  Partial &operator+=(const Partial &o) {
    energy += o.energy;
    if (d && o.d)
      *d += *o.d;
    return *this;
  }
  TermDerivatives *derivatives() { return d ? &*d : nullptr; }
};

/// The energy of a finished sum, its derivatives added to d.
double merge(const Partial &p, TermDerivatives *d) {
  if (d)
    *d += *p.d;
  return p.energy;
}

/// Parallel sums are cut into at most this many blocks, of at least
/// kMinBlockPairs pairs: fixed by the work alone, so that the blocks' partial
/// sums (added in order) do not depend on the number of threads.
constexpr size_t kMaxBlocks = 32;
constexpr size_t kMinBlockPairs = 256;

/// Sum body(i, partial) over atoms i in [0, n), atom i in block i mod the
/// block count (the work per atom of a triangular loop falls with i).
template <typename P, typename Body>
P sum_atoms(int n, const P &zero, Body body) {
  const size_t nb = std::clamp<size_t>(n, 1, kMaxBlocks);
  std::vector<P> part(nb, zero);
  occ::parallel::parallel_for(size_t{0}, nb, [&](size_t b) {
    for (size_t i = b; i < static_cast<size_t>(n); i += nb)
      body(static_cast<int>(i), part[b]);
  });
  for (size_t b = 1; b < nb; ++b)
    part[0] += part[b];
  return std::move(part[0]);
}

} // namespace

template <typename P, typename Body>
P Evaluator::sum_pairs(const P &zero, Body body) const {
  const size_t nb = m_blocks.size() - 1;
  std::vector<P> part(nb, zero);
  occ::parallel::parallel_for(size_t{0}, nb, [&](size_t b) {
    for (size_t k = m_blocks[b]; k < m_blocks[b + 1]; ++k)
      body(m_pairs[k], part[b]);
  });
  for (size_t b = 1; b < nb; ++b)
    part[0] += part[b];
  return std::move(part[0]);
}

namespace {

/// scale(r) times SI Eq. 5 of qi at atom i and qj at atom j through T at
/// R = r_j - r_i; with d, its derivatives too (dscale = d scale / dr), the
/// potentials into vi / vj where given.
using Potentials = std::vector<Set> TermDerivatives::*;

double add_pair(TermDerivatives *d, int i, int j, const Vec3 &R, const Set &qi,
                const Set &qj, const Tensor &T, double scale,
                double dscale = 0.0, Potentials vi = nullptr,
                Potentials vj = nullptr) {
  if (!d)
    return scale * contract(qi, qj, T.data());
  const auto pd = contract_derivatives(qi, qj, T.data());
  Vec3 g = scale * pd.dR;
  if (dscale != 0.0)
    g += dscale * pd.energy * R.normalized();
  d->position.col(j) += g;
  d->position.col(i) -= g;
  d->virial += g * R.transpose();
  for (int k = 0; k < kSetSize; ++k) {
    if (vi)
      (d->*vi)[i][k] += scale * pd.vi[k];
    if (vj)
      (d->*vj)[j][k] += scale * pd.vj[k];
  }
  return scale * pd.energy;
}

/// dE/dtheta of the lab tensor B turned by dtheta (B -> B + [dtheta]x B -
/// B [dtheta]x), given G = dE/dB.
Vec3 matrix_torque(const Mat3 &G, const Mat3 &B) {
  Vec3 tau;
  for (int k = 0; k < 3; ++k) {
    Mat3 W = Mat3::Zero(); // [e_k]x
    W((k + 2) % 3, (k + 1) % 3) = 1.0;
    W((k + 1) % 3, (k + 2) % 3) = -1.0;
    tau(k) = G.cwiseProduct(W * B - B * W).sum();
  }
  return tau;
}

} // namespace

Evaluator::Evaluator(const Model &model, std::vector<PlacedMolecule> molecules,
                     std::optional<Mat3> lattice, EvaluatorSettings settings)
    : m_model(model), m_molecules(std::move(molecules)), m_settings(settings),
      m_lattice(lattice) {
  for (size_t mol = 0; mol < m_molecules.size(); ++mol) {
    const auto &pm = m_molecules[mol];
    if (pm.template_index < 0 ||
        pm.template_index >= static_cast<int>(model.molecules.size()))
      throw std::invalid_argument("DES-XFF: no such molecule template");
    const auto &t = model.molecules[pm.template_index];
    if (pm.positions.cols() != t.size())
      throw std::invalid_argument(
          fmt::format("DES-XFF: molecule {} has {} atoms, its template '{}' {}",
                      mol, pm.positions.cols(), t.name, t.size()));
    auto R = t.axes(pm.positions);
    if (pm.mirrored)
      for (int a = 0; a < t.size(); ++a)
        R[a].col(mirror_axis(t.frames[a].kind)) *= -1.0;
    // SI Eq. 8: each atom's static charge from the bond increments (and the
    // atom charges of ions and fragments). An atom without bonds has none:
    // klasp instead takes the cloud's monopole as the whole charge when no
    // molecule of the structure has bonds, which charges a neutral atom.
    std::vector<double> static_total;
    if (t.induction) {
      m_has_induction = true;
      const auto &ind = *t.induction;
      static_total.assign(t.size(), 0.0);
      for (size_t b = 0; b < ind.bond_charges.size(); ++b) {
        static_total[t.bonds[b][0]] += ind.bond_charges[b];
        static_total[t.bonds[b][1]] -= ind.bond_charges[b];
      }
      for (size_t a = 0; a < ind.atom_charges.size(); ++a)
        static_total[a] += ind.atom_charges[a];
    }
    if (t.datm)
      m_has_datm = true;
    m_first_atom.push_back(static_cast<int>(m_atoms.size()));
    for (int a = 0; a < t.size(); ++a) {
      Atom at;
      at.molecule = static_cast<int>(mol);
      at.index = a;
      at.atomic_number = t.atomic_numbers[a];
      at.position = pm.positions.col(a);
      at.es = rotate_set(t.es[a], R[a]);
      at.ex = rotate_set(t.ex[a], R[a]);
      at.ds = rotate_set(t.ds[a], R[a]);
      at.es_cloud = t.es_cloud[a];
      at.es_width = t.es_width[a];
      at.ex_width = t.ex_width[a];
      at.ds_width = t.ds_width[a];
      at.core_distance =
          t.core_distance.empty()
              ? (at.atomic_number == 1 ? kCoreDistanceH : kCoreDistance)
              : t.core_distance[a];
      if (t.induction) {
        const auto &ind = *t.induction;
        const Set s = truncated(ind.static_set[a], 2);
        at.static_point = rotate_set(s, R[a]);
        // the nucleus is what the cloud's monopole leaves of the charge
        at.static_nucleus = static_total[a] - s[0];
        at.static_point[0] = static_total[a];
        at.static_width = ind.static_width[a];
        at.dipole_width = ind.dipole_width[a];
        if (!ind.dipole_exchange_width.empty())
          at.dipole_exchange_width = ind.dipole_exchange_width[a];
        const Mat3 alpha = voigt_matrix(ind.alpha[a]);
        at.polarizable = std::abs(alpha.determinant()) >= kMinAlphaDeterminant;
        if (at.polarizable)
          at.alpha_inverse = R[a] * alpha.inverse() * R[a].transpose();
      }
      if (t.datm) {
        at.datm_alpha = t.datm->alpha[a];
        at.datm_omega = t.datm->omega[a];
        at.datm_width = t.datm->width[a];
      }
      m_atoms.push_back(at);
    }
  }

  const int n = num_atoms();
  const double cut = short_range_cutoff();
  std::vector<Vec3> images{Vec3::Zero()};
  if (m_lattice) {
    double q = 0.0;
    for (const auto &a : m_atoms)
      q += a.es[0];
    // a charged cell's Ewald sum needs a background (and, past charges, more
    // than that): refuse it rather than add one
    if (std::abs(q) > kNeutralCell)
      throw std::invalid_argument(fmt::format(
          "DES-XFF: the cell has net charge {:.3e}; it must be neutral", q));
    m_ewald =
        std::make_unique<Ewald>(*m_lattice, n, m_settings.ewald_precision);
    set_ewald_kappa(m_ewald->kappa());
    images = lattice_translations(*m_lattice, cut + spread());
  }
  m_images = std::move(images);
  // every pair of different molecules (or images) within the cutoff, once:
  // i <= j, and an atom with its own image at one of +-t (the translations
  // come in exactly negated pairs)
  auto positive = [](const Vec3 &t) {
    return t.x() > 0 ||
           (t.x() == 0 && (t.y() > 0 || (t.y() == 0 && t.z() > 0)));
  };
  std::vector<std::vector<Pair>> of_atom(n);
  occ::parallel::parallel_for(
      size_t{0}, static_cast<size_t>(n), [&](size_t ii) {
        const int i = static_cast<int>(ii);
        for (int j = i; j < n; ++j)
          for (int t = 0; t < static_cast<int>(m_images.size()); ++t) {
            if (t == 0 && m_atoms[i].molecule == m_atoms[j].molecule)
              continue;
            if (i == j && !positive(m_images[t]))
              continue;
            const Vec3 R =
                m_atoms[j].position + m_images[t] - m_atoms[i].position;
            const double r = R.norm();
            if (r < cut)
              of_atom[i].push_back({i, j, t, R, r});
          }
      });
  size_t total = 0;
  for (const auto &v : of_atom)
    total += v.size();
  m_pairs.reserve(total);
  // blocks of about equal numbers of pairs, each starting an atom
  const size_t nb = std::clamp<size_t>(total / kMinBlockPairs, 1, kMaxBlocks);
  m_blocks = {0};
  for (const auto &v : of_atom) {
    m_pairs.insert(m_pairs.end(), v.begin(), v.end());
    if (m_blocks.size() < nb && m_pairs.size() >= m_blocks.size() * total / nb)
      m_blocks.push_back(m_pairs.size());
  }
  if (m_blocks.back() != m_pairs.size() || m_blocks.size() == 1)
    m_blocks.push_back(m_pairs.size());
}

Evaluator::~Evaluator() = default;

double Evaluator::ewald_kappa() const {
  return m_ewald ? m_ewald->kappa() : 0.0;
}

double Evaluator::spread() const {
  // the largest distance between two atoms of the cell: images within
  // cut + spread of the origin reach every pair within cut
  double d = 0.0;
  for (const auto &a : m_atoms)
    for (const auto &b : m_atoms)
      d = std::max(d, (a.position - b.position).norm());
  return d;
}

void Evaluator::set_ewald_kappa(double kappa) {
  if (!m_ewald)
    return;
  m_ewald->set_kappa(kappa);
  m_ewald_translations =
      lattice_translations(*m_lattice, m_ewald->real_cutoff() + spread());
}

double Evaluator::diffuse_es_cutoff() const {
  double wmax = 0.0;
  for (const auto &a : m_atoms)
    wmax = std::max(wmax, a.es_width);
  const double cut = m_model.es_cutoff;
  // where the clouds' penetration stops (klasp desxff_ranges)
  return m_model.es_diffuse_cutoff > 0
             ? std::min(m_model.es_diffuse_cutoff, cut)
         : wmax > 0 ? std::min(cut, kDiffuseRange * wmax + m_model.taper)
                    : 0.0;
}

double Evaluator::induction_cutoff() const {
  // the diffuse corrections reach 30 times the widest induction width
  double wmax = 0.0;
  for (const auto &a : m_atoms)
    wmax = std::max(
        {wmax, a.static_width, a.dipole_width, a.dipole_exchange_width});
  return m_has_induction ? kInductionRange * wmax : 0.0;
}

double Evaluator::short_range_cutoff() const {
  double core = 0.0;
  if (m_model.core)
    for (const auto &a : m_atoms)
      core = std::max(core, a.core_distance + m_model.core_k * m_model.core_w);
  return std::max({diffuse_es_cutoff(), m_model.ex_cutoff, m_model.ds_cutoff,
                   m_has_datm ? m_model.datm_cutoff : 0.0, induction_cutoff(),
                   core});
}

Tensor Evaluator::point_tensor(int i, int j) const {
  const auto &A = m_atoms[i], &B = m_atoms[j];
  const Vec3 R = B.position - A.position;
  if (!m_ewald)
    return A.molecule == B.molecule ? Tensor{} : coulomb_tensor(R);
  const auto &ew = *m_ewald;
  Tensor T{};
  auto add = [&T](const Tensor &X, double f) {
    for (int k = 0; k < kPairTensorSize; ++k)
      T[k] += f * X[k];
  };
  // real space over images; the cell's own intramolecular pair (and the
  // atom itself) is only in the reciprocal sum, so take it out again
  for (size_t t = 0; t < m_ewald_translations.size(); ++t) {
    const Vec3 Rt = R + m_ewald_translations[t];
    if (t == 0 && A.molecule == B.molecule) {
      add(ew.erf_tensor(Rt), -1.0);
      continue;
    }
    if (Rt.norm() < ew.real_cutoff())
      add(ew.real_tensor(Rt), 1.0);
  }
  return T;
}

double Evaluator::point_energy(const std::vector<Set> &q, TermDerivatives *d,
                               Potentials v, double scale) const {
  const int n = num_atoms();
  // every pair of atoms once, and each atom with its own images (half each)
  const auto part =
      sum_atoms(n, Partial(n, d != nullptr), [&](int i, Partial &acc) {
        TermDerivatives *pd = acc.derivatives();
        for (int j = m_ewald ? i : i + 1; j < n; ++j) {
          const double f = scale * ((i == j) ? 0.5 : 1.0);
          if (!pd) {
            acc.energy += f * contract(q[i], q[j], point_tensor(i, j).data());
            continue;
          }
          // as point_tensor, image by image: the virial needs each image's R
          const bool same = m_atoms[i].molecule == m_atoms[j].molecule;
          const Vec3 R = m_atoms[j].position - m_atoms[i].position;
          if (!m_ewald) {
            if (!same)
              acc.energy += add_pair(pd, i, j, R, q[i], q[j], coulomb_tensor(R),
                                     f, 0.0, v, v);
            continue;
          }
          for (size_t t = 0; t < m_ewald_translations.size(); ++t) {
            const Vec3 Rt = R + m_ewald_translations[t];
            if (t == 0 && same) {
              acc.energy += add_pair(pd, i, j, Rt, q[i], q[j],
                                     m_ewald->erf_tensor(Rt), -f, 0.0, v, v);
              continue;
            }
            if (Rt.norm() < m_ewald->real_cutoff())
              acc.energy += add_pair(pd, i, j, Rt, q[i], q[j],
                                     m_ewald->real_tensor(Rt), f, 0.0, v, v);
          }
        }
      });
  double e = merge(part, d);
  if (m_ewald)
    e += d ? m_ewald->add_reciprocal_derivatives(positions(), q, scale,
                                                 d->position, d->*v, d->virial)
           : scale * m_ewald->reciprocal_energy(positions(), q);
  return e;
}

std::vector<Vec3> Evaluator::positions() const {
  std::vector<Vec3> r;
  for (const auto &a : m_atoms)
    r.push_back(a.position);
  return r;
}

double Evaluator::electrostatics() const { return electrostatics(nullptr); }

double Evaluator::electrostatics(TermDerivatives *d) const {
  std::vector<Set> q;
  for (const auto &a : m_atoms)
    q.push_back(a.es);
  // the whole sets as points (SI Eq. 11's four terms with 1/r) ...
  double e = point_energy(q, d, &TermDerivatives::es);
  // ... and what the clouds add: the cloud carries the monopole es_cloud and
  // every higher moment, the nucleus the rest of the charge
  const double dcut = diffuse_es_cutoff();
  const double on = taper_start(dcut, m_model.taper);
  constexpr Potentials v = &TermDerivatives::es;
  const auto part = sum_pairs(
      Partial(num_atoms(), d != nullptr), [&](const Pair &p, Partial &acc) {
        if (p.r >= dcut)
          return;
        TermDerivatives *pd = acc.derivatives();
        const auto &A = m_atoms[p.i], &B = m_atoms[p.j];
        Set Ca = A.es, Cb = B.es;
        Ca[0] = A.es_cloud;
        Cb[0] = B.es_cloud;
        const Set Na = monopole(A.es[0] - A.es_cloud);
        const Set Nb = monopole(B.es[0] - B.es_cloud);
        const double S = taper(p.r, on, dcut);
        const double dS = taper_derivative(p.r, on, dcut);
        acc.energy += add_pair(pd, p.i, p.j, p.R, Ca, Cb,
                               penetration_tensor(p.R, A.es_width, B.es_width),
                               S, dS, v, v);
        acc.energy += add_pair(pd, p.i, p.j, p.R, Na, Cb,
                               penetration_tensor(p.R, 0.0, B.es_width), S, dS,
                               nullptr, v);
        acc.energy += add_pair(pd, p.i, p.j, p.R, Ca, Nb,
                               penetration_tensor(p.R, A.es_width, 0.0), S, dS,
                               v, nullptr);
      });
  return e + merge(part, d);
}

double Evaluator::exchange() const { return exchange(nullptr); }

double Evaluator::exchange(TermDerivatives *d) const {
  const double cut = m_model.ex_cutoff;
  const double on = taper_start(cut, m_model.taper);
  constexpr Potentials v = &TermDerivatives::ex;
  const auto part = sum_pairs(
      Partial(num_atoms(), d != nullptr), [&](const Pair &p, Partial &acc) {
        const auto &A = m_atoms[p.i], &B = m_atoms[p.j];
        if (p.r >= cut || A.ex_width <= 0 || B.ex_width <= 0)
          return;
        const auto T = pair_tensor(p.R, [&](const Jet<kN> &x) {
          return kernels::exchange(x, A.ex_width, B.ex_width);
        });
        acc.energy +=
            add_pair(acc.derivatives(), p.i, p.j, p.R, A.ex, B.ex, T,
                     taper(p.r, on, cut), taper_derivative(p.r, on, cut), v, v);
      });
  return merge(part, d);
}

double Evaluator::dispersion() const { return dispersion(nullptr); }

double Evaluator::dispersion(TermDerivatives *d) const {
  const double cut = m_model.ds_cutoff;
  const double on = taper_start(cut, m_model.taper);
  constexpr Potentials v = &TermDerivatives::ds;
  const auto part = sum_pairs(
      Partial(num_atoms(), d != nullptr), [&](const Pair &p, Partial &acc) {
        const auto &A = m_atoms[p.i], &B = m_atoms[p.j];
        if (p.r >= cut || !(A.ds_width + B.ds_width > 0))
          return;
        const auto T = pair_tensor(p.R, [&](const Jet<kN> &x) {
          return kernels::dispersion(x, A.ds_width, B.ds_width, m_model.a6,
                                     m_model.a8);
        });
        acc.energy +=
            add_pair(acc.derivatives(), p.i, p.j, p.R, A.ds, B.ds, T,
                     taper(p.r, on, cut), taper_derivative(p.r, on, cut), v, v);
      });
  double e = merge(part, d);
  // the tail depends on the volume alone: E ~ 1/V, so dE/dF = -E I
  if (m_ewald && m_model.dispersion_tail) {
    const double tail = dispersion_tail();
    e += tail;
    if (d)
      d->virial -= tail * Mat3::Identity();
  }
  return e;
}

double Evaluator::dispersion_tail() const {
  // E = (2 pi / V) sum_ij q_i q_j I(w_i + w_j) over the cell's atoms, with
  // I(W) = int_on^inf r^2 F_ds(r; W/2, W/2) (1 - S(r)) dr: the monopoles'
  // dispersion the taper and cutoff leave out, as a uniform continuum
  // (klasp dispersion_tail)
  const double cut = m_model.ds_cutoff;
  const double on = taper_start(cut, m_model.taper);
  const double a6 = std::pow(m_model.a6, 6), a8 = std::pow(m_model.a8, 8);
  const auto [x, w] =
      occ::sht::gauss_legendre_quadrature(kTailQuadraturePoints);
  auto integral = [&](double W) {
    const double wbar = 0.5 * W;
    auto F = [&](double r) {
      const double y = r / wbar, y2 = y * y, y6 = y2 * y2 * y2;
      return -(1.0 / (y6 + a6) + 1.0 / (y6 * y2 + a8));
    };
    double sum = 0.0;
    for (int k = 0; k < x.size(); ++k) {
      if (on < cut) {
        const double r = on + 0.5 * (cut - on) * (x(k) + 1.0);
        sum +=
            0.5 * (cut - on) * w(k) * r * r * F(r) * (1.0 - taper(r, on, cut));
      }
      // beyond the cutoff, r = cut / u
      const double u = 0.5 * (x(k) + 1.0);
      sum += 0.5 * w(k) * cut * cut * cut * F(cut / u) / (u * u * u * u);
    }
    return sum;
  };
  double e = 0.0;
  for (const auto &A : m_atoms)
    for (const auto &B : m_atoms) {
      const double W = A.ds_width + B.ds_width;
      if (W > 0)
        e += A.ds[0] * B.ds[0] * integral(W);
    }
  return 2.0 * std::numbers::pi / m_ewald->volume() * e;
}

double Evaluator::core_repulsion() const { return core_repulsion(nullptr); }

double Evaluator::core_repulsion(TermDerivatives *d) const {
  if (!m_model.core)
    return 0.0;
  const double k = m_model.core_k, w = m_model.core_w;
  constexpr double kPi = std::numbers::pi;
  const auto part = sum_pairs(
      Partial(num_atoms(), d != nullptr), [&](const Pair &p, Partial &acc) {
        const auto &A = m_atoms[p.i], &B = m_atoms[p.j];
        const double rho =
            (p.r - 0.5 * (A.core_distance + B.core_distance)) / w;
        if (rho >= k)
          return;
        // SI Eq. 14: eps exp(-rho) cos^2(pi x / 2), x = rho / k, cut to 1 below
        // x = 0
        const double x = rho / k;
        double s = 1.0, ds = 0.0;
        if (x > 0) {
          const double c = std::cos(0.5 * kPi * x);
          s = c * c;
          ds = -0.5 * kPi * std::sin(kPi * x);
        }
        const double f = m_model.core_epsilon * std::exp(-rho);
        acc.energy += f * s;
        if (TermDerivatives *pd = acc.derivatives()) {
          const Vec3 g = f * (ds / k - s) / w * p.R / p.r;
          pd->position.col(p.j) += g;
          pd->position.col(p.i) -= g;
          pd->virial += g * p.R.transpose();
        }
      });
  return merge(part, d);
}

double Evaluator::three_body_dispersion() const {
  return three_body_dispersion(nullptr);
}

double Evaluator::three_body_dispersion(TermDerivatives *d) const {
  if (!m_has_datm)
    return 0.0;
  const double cut = m_model.datm_cutoff;
  const double on = taper_start(cut, m_model.taper);
  // each atom's partners within the cutoff; a triplet is found once from
  // each of its atoms, hence 1/3
  // (each pair in both directions, with the cell translation of the partner)
  struct Partner {
    int j;
    Vec3 R, shift;
    double r;
  };
  std::vector<std::vector<Partner>> partners(num_atoms());
  for (const auto &p : m_pairs)
    if (p.r < cut && m_atoms[p.i].datm_alpha != 0.0 &&
        m_atoms[p.j].datm_alpha != 0.0) {
      partners[p.i].push_back({p.j, p.R, m_images[p.image], p.r});
      partners[p.j].push_back({p.i, -p.R, -m_images[p.image], p.r});
    }
  auto cube = [](double v) { return v * v * v; };
  const auto part = sum_atoms(
      num_atoms(), Partial(num_atoms(), d != nullptr),
      [&](int i, Partial &acc) {
        TermDerivatives *pd = acc.derivatives();
        const auto &I = m_atoms[i];
        const auto &L = partners[i];
        for (size_t y = 0; y < L.size(); ++y) {
          const int j = L[y].j;
          const auto &J = m_atoms[j];
          for (size_t z = y + 1; z < L.size(); ++z) {
            const int k = L[z].j;
            const auto &K = m_atoms[k];
            if (J.molecule == K.molecule && L[y].shift == L[z].shift)
              continue;
            const Vec3 Rjk = L[z].R - L[y].R;
            // the triangle's sides: a = r_ij, b = r_ik, c = r_jk
            const double a = L[y].r, b = L[z].r, c = Rjk.norm();
            if (c >= cut)
              continue;
            const double ai = I.datm_alpha, aj = J.datm_alpha,
                         ak = K.datm_alpha;
            const double oi = I.datm_omega, oj = J.datm_omega,
                         ok = K.datm_omega;
            const double C = 1.5 * ai * aj * ak * oi * oj * ok *
                             (oi + oj + ok) /
                             ((oi + oj) * (oj + ok) * (ok + oi)) / 3.0;
            const double wa = cube(0.5 * (I.datm_width + J.datm_width));
            const double wc = cube(0.5 * (J.datm_width + K.datm_width));
            const double wb = cube(0.5 * (K.datm_width + I.datm_width));
            const double a2 = a * a, b2 = b * b, c2 = c * c;
            const double ci = (a2 + b2 - c2) / (2.0 * (a * b));
            const double cj = (a2 + c2 - b2) / (2.0 * (a * c));
            const double ck = (b2 + c2 - a2) / (2.0 * (b * c));
            const double Da = wa + a2 * a, Db = wb + b2 * b, Dc = wc + c2 * c;
            const double P = 1.0 + 3.0 * (ci * cj * ck);
            const double Sa = taper(a, on, cut), Sb = taper(b, on, cut),
                         Sc = taper(c, on, cut);
            const double E = C * P / (Da * Db * Dc) * Sa * Sb * Sc;
            acc.energy += E;
            if (!pd)
              continue;
            // dP/da etc. through the three cosines
            const double dP_a =
                3.0 * ((a2 - b2 + c2) / (2.0 * a2 * b) * cj * ck +
                       ci * (a2 - c2 + b2) / (2.0 * a2 * c) * ck +
                       ci * cj * (-a / (b * c)));
            const double dP_b =
                3.0 * ((b2 - a2 + c2) / (2.0 * a * b2) * cj * ck +
                       ci * (-b / (a * c)) * ck +
                       ci * cj * (b2 - c2 + a2) / (2.0 * b2 * c));
            const double dP_c =
                3.0 * ((-c / (a * b)) * cj * ck +
                       ci * (c2 - a2 + b2) / (2.0 * a * c2) * ck +
                       ci * cj * (c2 - b2 + a2) / (2.0 * b * c2));
            const double base = C / (Da * Db * Dc) * Sa * Sb * Sc;
            const double dE_a =
                base * dP_a - E * 3.0 * a2 / Da +
                C * P / (Da * Db * Dc) * taper_derivative(a, on, cut) * Sb * Sc;
            const double dE_b =
                base * dP_b - E * 3.0 * b2 / Db +
                C * P / (Da * Db * Dc) * Sa * taper_derivative(b, on, cut) * Sc;
            const double dE_c =
                base * dP_c - E * 3.0 * c2 / Dc +
                C * P / (Da * Db * Dc) * Sa * Sb * taper_derivative(c, on, cut);
            const Vec3 ga = dE_a * L[y].R / a, gb = dE_b * L[z].R / b,
                       gc = dE_c * Rjk / c;
            pd->position.col(i) -= ga + gb;
            pd->position.col(j) += ga - gc;
            pd->position.col(k) += gb + gc;
            pd->virial += ga * L[y].R.transpose() + gb * L[z].R.transpose() +
                          gc * Rjk.transpose();
          }
        }
      });
  return merge(part, d);
}

Tensor Evaluator::dipole_pair_tensor(const Pair &p) const {
  const auto &I = m_atoms[p.i], &J = m_atoms[p.j];
  Tensor T = penetration_tensor(p.R, I.dipole_width, J.dipole_width);
  if (I.dipole_exchange_width > 0 && J.dipole_exchange_width > 0) {
    // SI Eq. 13 with epsilon = 1
    const auto X = pair_tensor(p.R, [&](const Jet<kN> &x) {
      return kernels::exchange(x, I.dipole_exchange_width,
                               J.dipole_exchange_width);
    });
    for (int k = 0; k < kPairTensorSize; ++k)
      T[k] += X[k];
  }
  return T;
}

InductionResult Evaluator::induction() const {
  InductionResult result;
  result.dipoles = Mat3N::Zero(3, num_atoms());
  // nothing to polarise is the (trivially converged) zero
  result.converged = true;
  if (!m_has_induction)
    return result;
  const int n = num_atoms();
  std::vector<int> slot(n, -1), pol;
  for (int i = 0; i < n; ++i)
    if (m_atoms[i].polarizable) {
      slot[i] = static_cast<int>(pol.size());
      pol.push_back(i);
    }
  const int np = static_cast<int>(pol.size());
  if (np == 0)
    return result;

  // E(d) = g0 . d + 1/2 d^T A d + restraint, exactly quadratic apart from the
  // restraint: build g0 and A once.
  Vec g0 = Vec::Zero(3 * np);
  Mat A = Mat::Zero(3 * np, 3 * np);

  // point part: E_pt(static + d) - E_pt(static) over every pair of the cell.
  // Each pair writes its own blocks of A; g0 is summed over the blocks.
  g0 = sum_atoms(n, g0, [&](int i, Vec &g) {
    const int si = slot[i];
    for (int j = m_ewald ? i : i + 1; j < n; ++j) {
      const int sj = slot[j];
      if (si < 0 && sj < 0)
        continue;
      const Tensor T = point_tensor(i, j);
      if (si >= 0)
        g.segment<3>(3 * si) += dipole_gradient(m_atoms[j].static_point, T);
      if (i == j) {
        if (si >= 0)
          A.block<3, 3>(3 * si, 3 * si) += dipole_block(T);
        continue;
      }
      if (sj >= 0)
        g.segment<3>(3 * sj) +=
            dipole_gradient(m_atoms[i].static_point, reversed(T));
      if (si >= 0 && sj >= 0) {
        const Mat3 M = dipole_block(T);
        A.block<3, 3>(3 * si, 3 * sj) += M;
        A.block<3, 3>(3 * sj, 3 * si) += M.transpose();
      }
    }
  });

  if (m_ewald) {
    std::vector<Set> statics;
    for (const auto &a : m_atoms)
      statics.push_back(a.static_point);
    m_ewald->add_reciprocal_induction(positions(), statics, pol, g0, A);
  }

  // diffuse part, pair by pair: each dipole with the other atom's nucleus
  // and cloud, and dipole with dipole. A pair's blocks of A are written by
  // its block of pairs alone (sum_pairs).
  const double dcut = induction_cutoff();
  g0 += sum_pairs(Vec(Vec::Zero(3 * np)), [&](const Pair &p, Vec &g) {
    if (p.r >= dcut)
      return;
    // the dipole of atom a in the static charges of atom b, at R = r_b - r_a
    auto static_field = [&](int a, int b, const Vec3 &R) {
      const int sa = slot[a];
      if (sa < 0)
        return;
      const auto &I = m_atoms[a], &J = m_atoms[b];
      Vec3 ga = Vec3::Zero();
      if (J.static_nucleus != 0.0)
        ga += dipole_gradient(monopole(J.static_nucleus),
                              penetration_tensor(R, I.dipole_width, 0.0));
      Set cloud = J.static_point;
      cloud[0] -= J.static_nucleus;
      ga += dipole_gradient(
          cloud, penetration_tensor(R, I.dipole_width, J.static_width));
      g.segment<3>(3 * sa) += ga;
    };
    static_field(p.i, p.j, p.R);
    static_field(p.j, p.i, -p.R);
    const int si = slot[p.i], sj = slot[p.j];
    if (si < 0 || sj < 0)
      return;
    const Mat3 M = dipole_block(dipole_pair_tensor(p));
    A.block<3, 3>(3 * si, 3 * sj) += M;
    A.block<3, 3>(3 * sj, 3 * si) += M.transpose();
  });

  // SI Eq. 16: mu^2 (1 - sqrt(1 - d^T B d / mu^2)) per polarisable atom
  const double mu2 = m_settings.restraint_mu * m_settings.restraint_mu;
  auto inside = [&](const Vec &d) {
    for (int x = 0; x < np; ++x) {
      const Vec3 dx = d.segment<3>(3 * x);
      if (!(dx.dot(m_atoms[pol[x]].alpha_inverse * dx) < mu2))
        return false;
    }
    return true;
  };
  auto energy = [&](const Vec &d) {
    double e = g0.dot(d) + 0.5 * d.dot(A * d);
    for (int x = 0; x < np; ++x) {
      const Vec3 dx = d.segment<3>(3 * x);
      const double q = dx.dot(m_atoms[pol[x]].alpha_inverse * dx);
      e += mu2 * (1.0 - std::sqrt(1.0 - q / mu2));
    }
    return e;
  };
  auto gradient_hessian = [&](const Vec &d, Vec &g, Mat &H) {
    g = g0 + A * d;
    H = A;
    for (int x = 0; x < np; ++x) {
      const Mat3 &B = m_atoms[pol[x]].alpha_inverse;
      const Vec3 dx = d.segment<3>(3 * x);
      const Vec3 Bd = B * dx;
      const double q = dx.dot(Bd);
      const double root = std::sqrt(1.0 - q / mu2);
      const double f1 = 0.5 / root;                        // df/dq
      const double f2 = 0.25 / (mu2 * root * root * root); // d2f/dq2
      g.segment<3>(3 * x) += 2.0 * f1 * Bd;
      H.block<3, 3>(3 * x, 3 * x) +=
          2.0 * f1 * B + 4.0 * f2 * (Bd * Bd.transpose());
    }
  };

  result.converged = false;
  // damped Newton from d = 0, as klasp minimises
  Vec d = Vec::Zero(3 * np), g;
  Mat H;
  double e = energy(d), lambda = 0.0;
  int it = 0;
  for (; it < m_settings.max_iterations; ++it) {
    gradient_hessian(d, g, H);
    if (g.cwiseAbs().maxCoeff() <= m_settings.gradient_tolerance) {
      result.converged = true;
      break;
    }
    // near the tolerance, a step that cannot lower the energy means the
    // dipoles are at the minimum to rounding: stop there, converged
    const bool near = g.cwiseAbs().maxCoeff() <=
                      kInductionStallFactor * m_settings.gradient_tolerance;
    bool stepped = false, stalled = false;
    while (lambda < kMaxDamping) {
      Mat Hl = H;
      Hl.diagonal().array() += lambda;
      Eigen::LLT<Mat> llt(Hl);
      if (llt.info() == Eigen::Success) {
        const Vec trial = d - llt.solve(g);
        if (inside(trial)) {
          const double et = energy(trial);
          if (et < e) {
            d = trial;
            e = et;
            lambda *= kDampingDecrease;
            stepped = true;
            break;
          }
          if (near) {
            stalled = true;
            break;
          }
        }
      }
      lambda = std::max(kDampingIncrease * lambda, kMinDamping);
    }
    if (stalled) {
      result.converged = true;
      break;
    }
    if (!stepped)
      break;
  }
  result.iterations = it;
  result.energy = e;
  for (int x = 0; x < np; ++x)
    result.dipoles.col(pol[x]) = d.segment<3>(3 * x);
  return result;
}

double Evaluator::induction_derivatives(const InductionResult &ind,
                                        TermDerivatives &d) const {
  // At the minimising dipoles, dE/dr is the explicit derivative of
  //   E_pt(static + dipoles) - E_pt(static) + diffuse + restraint
  // at fixed dipoles: E's own gradient in the dipoles is zero.
  const int n = num_atoms();
  std::vector<Set> statics(n), full(n), dip(n);
  for (int a = 0; a < n; ++a) {
    statics[a] = m_atoms[a].static_point;
    full[a] = statics[a];
    dip[a] = Set{};
    for (int k = 0; k < 3; ++k) {
      full[a][1 + k] += ind.dipoles(k, a);
      dip[a][1 + k] = ind.dipoles(k, a);
    }
  }
  constexpr Potentials v = &TermDerivatives::static_point;
  double e =
      point_energy(full, &d, v, 1.0) + point_energy(statics, &d, v, -1.0);

  // diffuse part, pair by pair: each dipole with the other atom's nucleus and
  // cloud, and dipole with dipole
  const double dcut = induction_cutoff();
  const auto part =
      sum_pairs(Partial(n, true), [&](const Pair &p, Partial &acc) {
        if (p.r >= dcut)
          return;
        TermDerivatives *pd = acc.derivatives();
        // the dipole of atom a in the static charges of atom b, at R = r_b -
        // r_a
        auto static_field = [&](int a, int b, const Vec3 &R) {
          const auto &I = m_atoms[a], &J = m_atoms[b];
          if (!I.polarizable)
            return;
          if (J.static_nucleus != 0.0)
            acc.energy +=
                add_pair(pd, a, b, R, dip[a], monopole(J.static_nucleus),
                         penetration_tensor(R, I.dipole_width, 0.0), 1.0);
          Set cloud = J.static_point;
          cloud[0] -= J.static_nucleus;
          acc.energy +=
              add_pair(pd, a, b, R, dip[a], cloud,
                       penetration_tensor(R, I.dipole_width, J.static_width),
                       1.0, 0.0, nullptr, v);
        };
        static_field(p.i, p.j, p.R);
        static_field(p.j, p.i, -p.R);
        if (m_atoms[p.i].polarizable && m_atoms[p.j].polarizable)
          acc.energy += add_pair(pd, p.i, p.j, p.R, dip[p.i], dip[p.j],
                                 dipole_pair_tensor(p), 1.0);
      });
  e += merge(part, &d);

  // SI Eq. 16: mu^2 (1 - sqrt(1 - q / mu^2)), q = d^T B d, dE/dB = f'(q) d d^T
  const double mu2 = m_settings.restraint_mu * m_settings.restraint_mu;
  for (int a = 0; a < n; ++a) {
    if (!m_atoms[a].polarizable)
      continue;
    const Vec3 da = ind.dipoles.col(a);
    const double q = da.dot(m_atoms[a].alpha_inverse * da);
    const double root = std::sqrt(1.0 - q / mu2);
    e += mu2 * (1.0 - root);
    d.alpha_inverse[a] += (0.5 / root) * da * da.transpose();
  }
  return e;
}

Gradient Evaluator::gradient() const {
  const int n = num_atoms();
  TermDerivatives d(n);
  Gradient out;
  auto &t = out.energy;
  t.es = electrostatics(&d);
  t.ex = exchange(&d);
  t.ds = dispersion(&d);
  const auto ind = induction();
  if (!ind.converged)
    occ::log::warn("DES-XFF induction stopped after {} iterations without "
                   "converging: its gradient is not exact",
                   ind.iterations);
  if (m_has_induction)
    t.ind = induction_derivatives(ind, d);
  t.datm = three_body_dispersion(&d);
  t.core = core_repulsion(&d);

  // the cell deformed by F, each molecule translated with its centre: the
  // affine virial less what moving the atoms within a molecule contributes
  // (no frame turns, so the sets stay as they are)
  if (m_lattice) {
    out.strain = d.virial;
    for (int a = 0; a < n; ++a) {
      const auto &pm = m_molecules[m_atoms[a].molecule];
      const Vec3 centre = pm.positions.rowwise().mean();
      out.strain -=
          d.position.col(a) * (m_atoms[a].position - centre).transpose();
    }
  }

  // the sets turn with their frames: each atom's torque to forces on the
  // atoms that define its frame
  out.atoms = d.position;
  for (int a = 0; a < n; ++a) {
    const auto &A = m_atoms[a];
    const Vec3 tau = set_torque(d.es[a], A.es) + set_torque(d.ex[a], A.ex) +
                     set_torque(d.ds[a], A.ds) +
                     set_torque(d.static_point[a], A.static_point) +
                     matrix_torque(d.alpha_inverse[a], A.alpha_inverse);
    const auto &pm = m_molecules[A.molecule];
    const auto &frame = m_model.molecules[pm.template_index].frames[A.index];
    const auto J = frame_rotation_derivatives(frame, A.index, pm.positions);
    const int first = m_first_atom[A.molecule];
    out.atoms.col(a) += J[0].transpose() * tau;
    for (int k = 0; k < 3; ++k)
      if (frame.b[k] >= 0)
        out.atoms.col(first + frame.b[k]) += J[1 + k].transpose() * tau;
  }
  return out;
}

Terms Evaluator::terms() const {
  Terms t;
  t.es = electrostatics();
  t.ex = exchange();
  t.ds = dispersion();
  const auto ind = induction();
  if (!ind.converged)
    occ::log::warn("DES-XFF induction stopped after {} iterations without "
                   "converging",
                   ind.iterations);
  t.ind = ind.energy;
  t.datm = three_body_dispersion();
  t.core = core_repulsion();
  return t;
}

} // namespace occ::desxff
