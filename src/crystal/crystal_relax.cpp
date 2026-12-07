#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <cmath>
#include <fmt/core.h>
#include <limits>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/crystal/crystal_relax.h>
#include <stdexcept>

namespace occ::crystal {

namespace {

// Below this angle (rad) the left Jacobian is its first-order series.
constexpr double kSmallAngle = 1e-8;
// Rotations are scaled by the radius of gyration, at least this (Bohr).
constexpr double kMinRadius = 0.5;
// Singular values below this make a direction free under the site symmetry,
// and a projected unit strain shorter than this adds nothing new.
constexpr double kNullTolerance = 1e-6;

Mat3 skew(const Vec3 &v) {
  Mat3 m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}

Mat3 rotation(const Vec3 &phi) {
  const double t = phi.norm();
  if (t == 0.0)
    return Mat3::Identity();
  return Eigen::AngleAxisd(t, phi / t).toRotationMatrix();
}

// d exp([phi]x) exp(-[phi]x) = [J dphi]x
Mat3 left_jacobian(const Vec3 &phi) {
  const double t = phi.norm();
  const Mat3 K = skew(phi);
  if (t < kSmallAngle)
    return Mat3::Identity() + 0.5 * K;
  return Mat3::Identity() + (1.0 - std::cos(t)) / (t * t) * K +
         (t - std::sin(t)) / (t * t * t) * K * K;
}

// Orthonormal basis (columns) of the vectors v with A v = 0 for every A.
Mat null_space(const std::vector<Mat3> &constraints) {
  if (constraints.empty())
    return Mat::Identity(3, 3);
  Mat A(3 * constraints.size(), 3);
  for (size_t i = 0; i < constraints.size(); ++i)
    A.block<3, 3>(3 * i, 0) = constraints[i];
  Eigen::JacobiSVD<Mat> svd(A, Eigen::ComputeFullV);
  const auto &sv = svd.singularValues();
  std::vector<int> free;
  for (int i = 0; i < 3; ++i)
    if (i >= sv.size() || sv(i) < kNullTolerance)
      free.push_back(i);
  Mat basis(3, free.size());
  for (size_t i = 0; i < free.size(); ++i)
    basis.col(i) = svd.matrixV().col(free[i]);
  return basis;
}

// The unit strains in the order stretches, then shears (Frobenius norm 1).
std::array<Mat3, 6> unit_strains() {
  std::array<Mat3, 6> e;
  constexpr int ij[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
  for (int k = 0; k < 6; ++k) {
    e[k].setZero();
    const auto [i, j] = ij[k];
    if (i == j)
      e[k](i, i) = 1.0;
    else
      e[k](i, j) = e[k](j, i) = 1.0 / std::sqrt(2.0);
  }
  return e;
}

std::vector<Mat3>
cartesian_rotations(const Mat3 &lattice,
                    const std::vector<SymmetryOperation> &symmetry) {
  const Mat3 inv = lattice.inverse();
  std::vector<Mat3> out;
  for (const auto &op : symmetry)
    out.push_back(lattice * op.rotation() * inv);
  if (out.empty())
    out.push_back(Mat3::Identity());
  return out;
}

// Pressure in Hartree/Bohr^3 for logging in GPa
double to_gpa(double p) {
  return p * occ::units::AU_TO_JOULE /
         std::pow(occ::units::BOHR_TO_METER, 3) * occ::units::PA_TO_GPA;
}

} // namespace

PeriodicStructure periodic_structure(const Crystal &crystal) {
  PeriodicStructure s;
  const auto &mols = crystal.unit_cell_molecules();
  int n = 0;
  for (const auto &m : mols)
    n += m.size();
  s.atomic_numbers.resize(n);
  s.positions.resize(3, n);
  int i = 0;
  for (const auto &m : mols) {
    std::vector<int> idx;
    for (int a = 0; a < m.size(); ++a, ++i) {
      s.atomic_numbers(i) = m.atomic_numbers()(a);
      s.positions.col(i) = m.positions().col(a) * occ::units::ANGSTROM_TO_BOHR;
      idx.push_back(i);
    }
    s.molecules.push_back(std::move(idx));
  }
  s.lattice = crystal.unit_cell().direct() * occ::units::ANGSTROM_TO_BOHR;
  s.symmetry = crystal.symmetry_operations();
  return s;
}

std::vector<Mat3>
symmetric_strain_basis(const Mat3 &lattice,
                       const std::vector<SymmetryOperation> &symmetry) {
  const auto rotations = cartesian_rotations(lattice, symmetry);
  auto project = [&](const Mat3 &e) {
    Mat3 p = Mat3::Zero();
    for (const auto &C : rotations)
      p += C * e * C.transpose();
    p /= static_cast<double>(rotations.size());
    return Mat3(0.5 * (p + p.transpose()));
  };
  std::vector<Mat3> basis;
  for (const auto &e : unit_strains()) {
    Mat3 v = project(e);
    for (const auto &b : basis)
      v -= (v.cwiseProduct(b).sum()) * b;
    const double norm = v.norm();
    if (norm < kNullTolerance)
      continue;
    v /= norm;
    v = v.unaryExpr([](double x) { return std::abs(x) < 1e-12 ? 0.0 : x; });
    basis.push_back(v / v.norm());
  }
  return basis;
}

SymmetricCoordinates::SymmetricCoordinates(const PeriodicStructure &s,
                                           RelaxMode mode, bool relax_cell,
                                           double tolerance)
    : m_positions(s.positions), m_lattice(s.lattice) {
  const int n = static_cast<int>(s.positions.cols());
  if (s.atomic_numbers.size() != n)
    throw std::invalid_argument("crystal relax: atomic numbers and positions "
                                "differ in length");

  // bodies: the molecules (rigid mode), and every other atom on its own
  std::vector<std::vector<int>> bodies;
  std::vector<int> owner(n, -1);
  if (mode == RelaxMode::Rigid) {
    for (const auto &mol : s.molecules) {
      for (int a : mol) {
        if (a < 0 || a >= n || owner[a] >= 0)
          throw std::invalid_argument(
              fmt::format("crystal relax: atom {} is in no or two molecules",
                          a));
        owner[a] = static_cast<int>(bodies.size());
      }
      if (!mol.empty())
        bodies.push_back(mol);
    }
  }
  for (int a = 0; a < n; ++a)
    if (owner[a] < 0) {
      owner[a] = static_cast<int>(bodies.size());
      bodies.push_back({a});
    }
  m_num_bodies = static_cast<int>(bodies.size());

  // the operations, identity first
  std::vector<SymmetryOperation> ops;
  ops.push_back(SymmetryOperation(16484));
  for (const auto &op : s.symmetry)
    if (!op.is_identity())
      ops.push_back(op);

  const Mat3 &L = s.lattice;
  const Mat3 Linv = L.inverse();
  const Mat3N frac = Linv * s.positions;

  // the image of body `from` under `op` onto body `to`, if there is one
  auto match = [&](const std::vector<int> &from, const std::vector<int> &to,
                   const SymmetryOperation &op, Image &image) {
    if (from.size() != to.size())
      return false;
    const Mat3 W = op.rotation();
    const Vec3 t = op.translation();
    const int m = static_cast<int>(from.size());
    Mat3N f(3, m);
    for (int a = 0; a < m; ++a)
      f.col(a) = W * frac.col(from[a]) + t;
    // the lattice translation from the first atom's possible partners
    for (int c0 : to) {
      if (s.atomic_numbers(c0) != s.atomic_numbers(from[0]))
        continue;
      const Vec3 shift = (frac.col(c0) - f.col(0)).array().round();
      std::vector<int> atoms(m, -1);
      std::vector<bool> used(m, false);
      bool ok = true;
      for (int a = 0; a < m && ok; ++a) {
        const Vec3 r = L * (f.col(a) + shift);
        ok = false;
        for (int c = 0; c < m; ++c) {
          if (used[c] ||
              s.atomic_numbers(to[c]) != s.atomic_numbers(from[a]))
            continue;
          if ((r - s.positions.col(to[c])).norm() < tolerance) {
            atoms[a] = to[c];
            used[c] = true;
            ok = true;
            break;
          }
        }
      }
      if (ok) {
        image.atoms = std::move(atoms);
        image.rotation = L * W * Linv;
        image.shift = t + shift;
        return true;
      }
    }
    return false;
  };

  std::vector<bool> assigned(bodies.size(), false);
  for (size_t b = 0; b < bodies.size(); ++b) {
    if (assigned[b])
      continue;
    assigned[b] = true;
    const auto &rep = bodies[b];
    Body body;
    const int m = static_cast<int>(rep.size());
    Mat3N r(3, m);
    for (int a = 0; a < m; ++a)
      r.col(a) = s.positions.col(rep[a]);
    // the centre of mass: what a strain carries with the cell (so the
    // clamped elastic constants are the usual rigid-molecule ones)
    Vec masses(m);
    for (int a = 0; a < m; ++a)
      masses(a) = occ::core::Element(s.atomic_numbers(rep[a])).mass();
    body.centre = r * masses / masses.sum();
    body.offset = r.colwise() - body.centre;
    body.radius = std::max(
        kMinRadius, std::sqrt(body.offset.colwise().squaredNorm().mean()));
    body.images.push_back({rep, Mat3::Identity(), Vec3::Zero()});

    std::vector<Mat3> site_translation, site_rotation;
    for (size_t o = 1; o < ops.size(); ++o) {
      Image image;
      if (match(rep, rep, ops[o], image)) {
        const Mat3 &C = image.rotation;
        site_translation.push_back(C - Mat3::Identity());
        site_rotation.push_back(C.determinant() * C - Mat3::Identity());
        continue;
      }
      for (size_t j = b + 1; j < bodies.size(); ++j) {
        if (assigned[j])
          continue;
        if (match(rep, bodies[j], ops[o], image)) {
          assigned[j] = true;
          body.images.push_back(std::move(image));
          break;
        }
      }
    }
    body.translation_basis = null_space(site_translation);
    body.rotation_basis =
        m > 1 ? null_space(site_rotation) : Mat::Zero(3, 0);
    m_unique.push_back(std::move(body));
  }

  // every atom is generated exactly once
  std::vector<int> seen(n, 0);
  for (const auto &body : m_unique)
    for (const auto &image : body.images)
      for (int a : image.atoms)
        seen[a]++;
  for (int a = 0; a < n; ++a)
    if (seen[a] != 1)
      throw std::runtime_error(fmt::format(
          "crystal relax: the symmetry generates atom {} {} times", a,
          seen[a]));

  for (auto &body : m_unique) {
    body.offset_t = m_num_translations;
    m_num_translations += static_cast<int>(body.translation_basis.cols());
  }
  for (auto &body : m_unique) {
    body.offset_r = m_num_translations + m_num_rotations;
    m_num_rotations += static_cast<int>(body.rotation_basis.cols());
  }
  if (relax_cell)
    m_strain_basis = symmetric_strain_basis(L, ops);
  m_strain_scale = L.colwise().norm().maxCoeff();
  m_size = m_num_translations + m_num_rotations + num_strains();
}

void SymmetricCoordinates::apply(const Vec &x, std::vector<Vec3> &centres,
                                 std::vector<Mat3> &rotations,
                                 Mat3 &deformation) const {
  if (x.size() != m_size)
    throw std::invalid_argument("crystal relax: wrong number of coordinates");
  deformation = Mat3::Identity();
  const int s0 = m_num_translations + m_num_rotations;
  for (int s = 0; s < num_strains(); ++s)
    deformation += (x(s0 + s) / m_strain_scale) * m_strain_basis[s];
  centres.resize(m_unique.size());
  rotations.resize(m_unique.size());
  for (size_t u = 0; u < m_unique.size(); ++u) {
    const auto &b = m_unique[u];
    const int nt = static_cast<int>(b.translation_basis.cols());
    const int nr = static_cast<int>(b.rotation_basis.cols());
    centres[u] = b.centre + b.translation_basis * x.segment(b.offset_t, nt);
    rotations[u] =
        rotation(b.rotation_basis * x.segment(b.offset_r, nr) / b.radius);
  }
}

void SymmetricCoordinates::structure(const Vec &x, Mat3N &positions,
                                     Mat3 &lattice) const {
  std::vector<Vec3> centres;
  std::vector<Mat3> rotations;
  Mat3 F;
  apply(x, centres, rotations, F);
  positions.resize(3, m_positions.cols());
  for (size_t u = 0; u < m_unique.size(); ++u) {
    const auto &b = m_unique[u];
    const Mat3N turned = rotations[u] * b.offset;
    for (const auto &image : b.images) {
      const Vec3 centre =
          F * (image.rotation * centres[u] + m_lattice * image.shift);
      for (size_t a = 0; a < image.atoms.size(); ++a)
        positions.col(image.atoms[a]) = centre + image.rotation * turned.col(a);
    }
  }
  lattice = F * m_lattice;
}

Vec SymmetricCoordinates::gradient(
    const Vec &x, const LatticeCalculatorResult &result) const {
  std::vector<Vec3> centres;
  std::vector<Mat3> rotations;
  Mat3 F;
  apply(x, centres, rotations, F);
  const Mat3N &g = result.gradient;
  // the strain derivative with the molecules rigid: their centres move with
  // the cell, their atoms about them do not
  Mat3 rigid = result.strain_derivative;
  Vec out = Vec::Zero(m_size);
  for (size_t u = 0; u < m_unique.size(); ++u) {
    const auto &b = m_unique[u];
    const Mat3N turned = rotations[u] * b.offset;
    Vec3 dc = Vec3::Zero(), torque = Vec3::Zero();
    for (const auto &image : b.images) {
      const Mat3 &C = image.rotation;
      Vec3 sum = Vec3::Zero(), tau = Vec3::Zero();
      for (size_t a = 0; a < image.atoms.size(); ++a) {
        const Vec3 ga = g.col(image.atoms[a]);
        const Vec3 d = C * turned.col(a);
        rigid -= ga * d.transpose();
        sum += ga;
        tau += d.cross(ga);
      }
      dc += C.transpose() * (F.transpose() * sum);
      torque += C.determinant() * C.transpose() * tau;
    }
    const int nt = static_cast<int>(b.translation_basis.cols());
    const int nr = static_cast<int>(b.rotation_basis.cols());
    out.segment(b.offset_t, nt) = b.translation_basis.transpose() * dc;
    if (nr > 0) {
      const Vec3 phi =
          b.rotation_basis * x.segment(b.offset_r, nr) / b.radius;
      out.segment(b.offset_r, nr) = b.rotation_basis.transpose() *
                                    (left_jacobian(phi).transpose() * torque) /
                                    b.radius;
    }
  }
  if (num_strains() > 0) {
    const Mat3 G = rigid * F.inverse().transpose();
    const int s0 = m_num_translations + m_num_rotations;
    for (int s = 0; s < num_strains(); ++s)
      out(s0 + s) = G.cwiseProduct(m_strain_basis[s]).sum() / m_strain_scale;
  }
  return out;
}

void SymmetricCoordinates::move_anchor(const Vec &x) {
  std::vector<Vec3> centres;
  std::vector<Mat3> rotations;
  Mat3 F;
  apply(x, centres, rotations, F);
  Mat3 lattice;
  structure(x, m_positions, lattice);
  for (size_t u = 0; u < m_unique.size(); ++u) {
    auto &b = m_unique[u];
    b.centre = F * centres[u];
    b.offset = rotations[u] * b.offset;
  }
  m_lattice = lattice;
}

namespace {

// Dogleg step for min g.p + p.B.p/2 within |p| <= delta; returns the
// predicted reduction -(g.p + p.B.p/2).
double dogleg(const Mat &B, const Vec &g, double delta, Vec &p) {
  const double gnorm = g.norm();
  p = Vec::Zero(g.size());
  if (gnorm == 0.0)
    return 0.0;
  auto reduction = [&]() { return -(g.dot(p) + 0.5 * p.dot(B * p)); };
  Eigen::LLT<Mat> llt(B);
  const bool pd = llt.info() == Eigen::Success;
  Vec pn;
  if (pd) {
    pn = llt.solve(-g);
    if (pn.norm() <= delta) {
      p = pn;
      return reduction();
    }
  }
  const double gBg = g.dot(B * g);
  if (!pd || gBg <= 0.0) {
    p = -(delta / gnorm) * g;
    return reduction();
  }
  const Vec pu = -(g.squaredNorm() / gBg) * g;
  if (pu.norm() >= delta) {
    p = -(delta / gnorm) * g;
    return reduction();
  }
  const Vec d = pn - pu;
  const double a = d.squaredNorm(), bb = 2.0 * pu.dot(d),
               c = pu.squaredNorm() - delta * delta;
  const double disc = bb * bb - 4.0 * a * c;
  double tau = (a > 0.0 && disc > 0.0) ? (-bb + std::sqrt(disc)) / (2.0 * a)
                                       : 1.0;
  tau = std::clamp(tau, 0.0, 1.0);
  p = pu + tau * d;
  return reduction();
}

// Powell-damped BFGS update: y is damped so y.s >= 0.2 s.B.s and B stays
// positive definite.
void bfgs_update(Mat &B, const Vec &s, const Vec &y) {
  const Vec Bs = B * s;
  const double sBs = s.dot(Bs);
  if (!(sBs > 0.0))
    return;
  const double ys = y.dot(s);
  Vec yd = y;
  if (ys < 0.2 * sBs) {
    const double theta = 0.8 * sBs / (sBs - ys);
    yd = theta * y + (1.0 - theta) * Bs;
  }
  const double yds = yd.dot(s);
  if (!(yds > 1e-30))
    return;
  B += yd * yd.transpose() / yds - Bs * Bs.transpose() / sBs;
}

} // namespace

CrystalRelaxResult relax_crystal(LatticeCalculator &calculator,
                                 const PeriodicStructure &structure,
                                 const CrystalRelaxSettings &settings) {
  if (settings.mode == RelaxMode::Atoms &&
      !calculator.supports_atom_relaxation())
    throw std::invalid_argument(
        "this energy model does not support relaxing every atom (it treats "
        "molecules as rigid, or nothing in it holds a molecule together)");
  PeriodicStructure s = structure;
  if (!settings.use_symmetry)
    s.symmetry.clear();
  SymmetricCoordinates q(s, settings.mode, settings.relax_cell,
                         settings.symmetry_tolerance);
  const int n = q.size();

  CrystalRelaxResult out;
  out.num_unique = q.num_unique();
  out.num_translations = q.num_translations();
  out.num_rotations = q.num_rotations();
  out.num_strains = q.num_strains();
  occ::log::info("Relaxing {} {}{} ({} symmetry-unique): {} translations, {} "
                 "rotations, {} cell strains",
                 q.num_bodies(),
                 settings.mode == RelaxMode::Rigid ? "bodies" : "atoms",
                 settings.use_symmetry ? "" : " in P1", q.num_unique(),
                 q.num_translations(), q.num_rotations(), q.num_strains());
  if (settings.pressure != 0.0)
    occ::log::info("External pressure {:.4f} GPa", to_gpa(settings.pressure));

  Mat3N positions;
  Mat3 lattice;
  // enthalpy and its scaled gradient at x from the anchor
  auto evaluate = [&](const Vec &x, LatticeCalculatorResult &r, Vec &g) {
    q.structure(x, positions, lattice);
    r = calculator.compute(positions, lattice);
    out.evaluations++;
    const double V = std::abs(lattice.determinant());
    LatticeCalculatorResult rp = r;
    rp.strain_derivative += settings.pressure * V * Mat3::Identity();
    g = q.gradient(x, rp);
    return r.energy + settings.pressure * V;
  };
  auto max_abs = [](const Vec &v) {
    return v.size() > 0 ? v.cwiseAbs().maxCoeff() : 0.0;
  };

  LatticeCalculatorResult current;
  Vec g;
  calculator.update_neighbours(q.positions(), q.lattice());
  double E = evaluate(Vec::Zero(n), current, g);
  out.initial = current;
  out.initial_enthalpy = E;
  if (settings.on_step)
    settings.on_step(0, E, q.positions(), q.lattice());

  if (settings.minimizer && n > 0) {
    // a line search has no accepted points: neighbours follow every call
    const auto objective = [&](const Vec &x, Vec &grad) {
      LatticeCalculatorResult r;
      q.structure(x, positions, lattice);
      calculator.update_neighbours(positions, lattice);
      return evaluate(x, r, grad);
    };
    // as the trust region: converged on a fresh neighbour list, at most
    // three restarts
    bool converged = false;
    for (int round = 0; round < 3 && !converged; ++round) {
      const int budget = settings.max_iterations - out.evaluations;
      if (budget <= 0)
        break;
      const auto [x, stopped_converged] = settings.minimizer(
          objective, Vec::Zero(n), settings.gradient_tolerance, budget);
      q.move_anchor(x);
      calculator.update_neighbours(q.positions(), q.lattice(), true);
      E = evaluate(Vec::Zero(n), current, g);
      converged = max_abs(g) <= settings.gradient_tolerance;
      if (stopped_converged && !converged)
        occ::log::info("converged before the neighbour list was rebuilt; "
                       "again from there");
      out.iterations++;
    }
    out.converged = converged;
    out.termination = out.converged ? "converged" : "minimiser stopped";
    if (settings.on_step)
      settings.on_step(1, E, q.positions(), q.lattice());
  } else {
    Mat B;
    bool scaled = false;
    // converged points re-checked on a fresh neighbour list, at most
    constexpr int kMaxFreshRebuilds = 3;
    int fresh_rebuilds = 0;
    double delta = settings.initial_radius;
    int restarts = 0, step = 0;
    out.termination = "maximum iterations";
    occ::log::info("{:>5s} {:>20s} {:>12s} {:>10s} {:>8s}", "step",
                   "E + pV (Hartree)", "change", "max grad", "radius");
    occ::log::info("{:>5d} {:>20.10f} {:>12s} {:>10.2e} {:>8.4f}", 0, E, "",
                   max_abs(g), delta);
    while (true) {
      if (max_abs(g) <= settings.gradient_tolerance) {
        // converged on this neighbour list: once more on a fresh one, so
        // the answer does not depend on where the list was last built
        if (fresh_rebuilds < kMaxFreshRebuilds &&
            calculator.update_neighbours(q.positions(), q.lattice(), true)) {
          fresh_rebuilds++;
          E = evaluate(Vec::Zero(n), current, g);
          occ::log::info("{:>5s} {:>20.10f} {:>12s} {:>10.2e} {:>8s}",
                         "fresh", E, "", max_abs(g), "");
          if (max_abs(g) > settings.gradient_tolerance)
            continue;
        }
        out.converged = true;
        out.termination = "converged";
        break;
      }
      if (out.evaluations >= settings.max_iterations)
        break;
      if (B.size() == 0) {
        // first model: a Newton step as long as the radius
        B = Mat::Identity(n, n) * std::max(g.norm() / delta, 1e-8);
        scaled = false;
      }
      Vec p;
      const double pred = dogleg(B, g, delta, p);

      LatticeCalculatorResult trial;
      Vec gt;
      double Et = std::numeric_limits<double>::quiet_NaN();
      try {
        Et = evaluate(p, trial, gt);
      } catch (const std::exception &e) {
        occ::log::debug("crystal relax: trial step failed: {}", e.what());
      }
      const bool finite = std::isfinite(Et);

      // accept from actual against predicted reduction; changes below the
      // energy's resolution are not evidence
      const double noise =
          settings.energy_precision * std::max(std::abs(E), 1.0);
      bool accept = false, collapsed = !finite;
      if (finite && pred > 1e-30) {
        if (pred <= noise) {
          accept = Et <= E + noise;
        } else {
          const double rho = (E - Et + noise) / pred;
          collapsed = rho > 10.0;
          accept = !collapsed && rho > 0.1;
          if (accept && rho > 0.75 && p.norm() > 0.8 * delta)
            delta = std::min(2.0 * delta, settings.max_radius);
        }
      }
      // learn the curvature whether or not the step is taken
      if (finite) {
        const Vec y = gt - g;
        if (!scaled && y.dot(p) > 0.0) {
          B = Mat::Identity(n, n) * (y.squaredNorm() / y.dot(p));
          scaled = true;
        }
        bfgs_update(B, p, y);
      }
      if (accept) {
        step++;
        const double change = Et - E;
        E = Et;
        current = trial;
        q.move_anchor(p);
        if (calculator.update_neighbours(q.positions(), q.lattice())) {
          // a new neighbour list: the energy here, as it now is
          E = evaluate(Vec::Zero(n), current, g);
        } else {
          auto rp = current;
          rp.strain_derivative += settings.pressure *
                                  std::abs(q.lattice().determinant()) *
                                  Mat3::Identity();
          g = q.gradient(Vec::Zero(n), rp);
        }
        occ::log::info("{:>5d} {:>20.10f} {:>12.4e} {:>10.2e} {:>8.4f}", step,
                       E, change, max_abs(g), delta);
        if (settings.on_step)
          settings.on_step(step, E, q.positions(), q.lattice());
      } else {
        const double shrunk = delta * (collapsed ? 0.25 : 0.5);
        if (shrunk >= settings.min_radius) {
          delta = shrunk;
        } else if (restarts < settings.max_restarts) {
          restarts++;
          delta = settings.initial_radius;
          B.resize(0, 0);
          occ::log::debug("crystal relax: radius collapsed, restarting the "
                          "model ({})",
                          restarts);
        } else {
          out.termination = "no further decrease (energy precision)";
          break;
        }
      }
    }
    out.iterations = step;
  }

  out.positions = q.positions();
  out.lattice = q.lattice();
  out.final = current;
  out.enthalpy = E;
  out.max_gradient = max_abs(g);
  return out;
}

Crystal symmetrised_crystal(const Crystal &crystal, const Mat3N &positions,
                            const Mat3 &lattice, double *max_deviation) {
  const auto &copies = crystal.unit_cell_molecules();
  const auto &unique = crystal.symmetry_unique_molecules();
  constexpr double bohr = occ::units::BOHR_TO_ANGSTROM;
  const Mat3 a0 = crystal.unit_cell().direct();
  const Mat3 a0_inv = a0.inverse();
  const Mat3 a1 = lattice * bohr;
  const Mat3 a1_inv = a1.inverse();

  std::vector<int> first(copies.size() + 1, 0);
  for (size_t m = 0; m < copies.size(); ++m)
    first[m + 1] = first[m] + copies[m].size();
  if (first.back() != positions.cols())
    throw std::invalid_argument(fmt::format(
        "symmetrised crystal: {} atoms for a unit cell of {}",
        positions.cols(), first.back()));

  // each copy's symmetry operation in fractional coordinates, as placed
  std::vector<Mat3> rot(copies.size());
  std::vector<Vec3> trans(copies.size());
  for (size_t m = 0; m < copies.size(); ++m) {
    const auto [r, t] = copies[m].asymmetric_unit_transformation();
    rot[m] = a0_inv * r * a0;
    trans[m] = a0_inv * t;
  }

  // the symmetry-unique molecules, averaged over their copies
  std::vector<Mat3N> frac(unique.size());
  std::vector<int> count(unique.size(), 0);
  for (size_t u = 0; u < unique.size(); ++u)
    frac[u] = Mat3N::Zero(3, unique[u].size());
  auto copy_frac = [&](size_t m) -> Mat3N {
    return a1_inv * (positions.middleCols(first[m], copies[m].size()) * bohr);
  };
  for (size_t m = 0; m < copies.size(); ++m) {
    const int u = copies[m].asymmetric_molecule_idx();
    frac[u] += rot[m].inverse() * (copy_frac(m).colwise() - trans[m]);
    count[u]++;
  }
  for (size_t u = 0; u < unique.size(); ++u)
    frac[u] /= std::max(count[u], 1);

  if (max_deviation) {
    *max_deviation = 0.0;
    for (size_t m = 0; m < copies.size(); ++m) {
      const int u = copies[m].asymmetric_molecule_idx();
      const Mat3N ideal = a1 * ((rot[m] * frac[u]).colwise() + trans[m]);
      const Mat3N actual = positions.middleCols(first[m], copies[m].size());
      *max_deviation = std::max(
          *max_deviation,
          (ideal / bohr - actual).colwise().norm().maxCoeff());
    }
  }

  // asymmetric unit atoms: each unique molecule atom is its asymmetric unit
  // atom through a space group operation and a lattice translation, both
  // kept
  auto asym = crystal.asymmetric_unit();
  const Mat3N asym0 = asym.positions;
  std::vector<bool> placed(asym.positions.cols(), false);
  for (size_t u = 0; u < unique.size(); ++u) {
    const auto &idx = unique[u].asymmetric_unit_idx();
    const auto &symop = unique[u].asymmetric_unit_symop();
    const Mat3N f0 = a0_inv * unique[u].positions();
    for (int a = 0; a < f0.cols(); ++a) {
      const int i = idx(a);
      if (placed[i])
        continue;
      const SymmetryOperation op(symop(a));
      const Vec3 image = op.rotation() * asym0.col(i) + op.translation();
      const Vec3 shift = (f0.col(a) - image).array().round();
      asym.positions.col(i) = op.rotation().inverse() *
                              (frac[u].col(a) - shift - op.translation());
      placed[i] = true;
    }
  }
  for (size_t i = 0; i < placed.size(); ++i)
    if (!placed[i])
      throw std::runtime_error(fmt::format(
          "symmetrised crystal: asymmetric unit atom {} is in no "
          "symmetry-unique molecule",
          i));
  return Crystal(asym, crystal.space_group(),
                 UnitCell::from_lattice_vectors(a1));
}

ElasticConstants elastic_constants(LatticeCalculator &calculator,
                                   const PeriodicStructure &structure,
                                   RelaxMode mode, double step) {
  PeriodicStructure p1 = structure;
  p1.symmetry.clear();
  const SymmetricCoordinates q(p1, mode, true);
  const int n = q.size();
  const int ns = q.num_strains(); // 6, last
  const int ni = n - ns;
  ElasticConstants out;

  Mat3N r;
  Mat3 L;
  auto gradient = [&](const Vec &x) {
    q.structure(x, r, L);
    out.evaluations++;
    return q.gradient(x, calculator.compute(r, L));
  };
  // the Hessian in the scaled coordinates, column by column
  Mat H(n, n);
  for (int k = 0; k < n; ++k) {
    Vec x = Vec::Zero(n);
    x(k) = step;
    const Vec gp = gradient(x);
    x(k) = -step;
    const Vec gm = gradient(x);
    H.col(k) = (gp - gm) / (2 * step);
  }
  H = 0.5 * (H + H.transpose()).eval();
  q.structure(Vec::Zero(n), r, L);
  const auto r0 = calculator.compute(r, L);
  out.evaluations++;
  const double V = std::abs(L.determinant());

  // scaled strain coordinate x_s = (longest edge) a_s, e = sum_s a_s b_s;
  // Voigt strain = T a
  Mat6 T;
  for (int s = 0; s < ns; ++s) {
    const Mat3 &b = q.strain_basis()[s];
    T.col(s) << b(0, 0), b(1, 1), b(2, 2), 2 * b(1, 2), 2 * b(0, 2),
        2 * b(0, 1);
  }
  const Mat6 Tinv = T.inverse();
  const double c = q.strain_scale();
  const Mat6 Hee = c * c * H.bottomRightCorner(ns, ns);
  const Mat Hei = c * H.bottomLeftCorner(ns, ni);
  const Mat Hii = H.topLeftCorner(ni, ni);

  Eigen::SelfAdjointEigenSolver<Mat> eig(Hii);
  const Vec lambda = eig.eigenvalues();
  const double threshold =
      std::max(1e-10, 1e-7 * (lambda.size() ? lambda.cwiseAbs().maxCoeff() : 0.0));
  Vec inverse = Vec::Zero(lambda.size());
  for (int k = 0; k < lambda.size(); ++k) {
    if (std::abs(lambda(k)) > threshold)
      inverse(k) = 1.0 / lambda(k);
    else
      out.dropped_modes++;
  }
  const Mat X = eig.eigenvectors() * inverse.asDiagonal() *
                eig.eigenvectors().transpose();
  const Mat6 relaxed = Hee - Hei * X * Hei.transpose();

  out.clamped = Tinv.transpose() * Hee * Tinv / V;
  out.relaxed = Tinv.transpose() * relaxed * Tinv / V;
  const Mat3 &S = r0.strain_derivative;
  out.stress << S(0, 0), S(1, 1), S(2, 2), 0.5 * (S(1, 2) + S(2, 1)),
      0.5 * (S(0, 2) + S(2, 0)), 0.5 * (S(0, 1) + S(1, 0));
  out.stress /= V;
  return out;
}

} // namespace occ::crystal
