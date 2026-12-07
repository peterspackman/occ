#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <occ/core/element.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/crystal/crystal_relax.h>
#include <occ/io/cifparser.h>
#include <occ/main/crystal_relax.h>
#include <random>

using Catch::Matchers::WithinAbs;
using occ::IVec;
using occ::Mat3;
using occ::Mat3N;
using occ::Vec;
using occ::Vec3;
using occ::Vec6;
using occ::crystal::Crystal;
using occ::crystal::LatticeCalculator;
using occ::crystal::LatticeCalculatorResult;
using occ::crystal::PeriodicStructure;
using occ::crystal::RelaxMode;
using occ::crystal::SymmetricCoordinates;

namespace {

Crystal read_cif(const std::string &name) {
  occ::io::CifParser parser;
  auto c = parser.parse_crystal_from_file(std::string(OCC_TEST_DATA_DIR) +
                                          "/crystal_relax/" + name + ".cif");
  REQUIRE(c.has_value());
  return *c;
}

/// Shifted-force Lennard-Jones between atoms of different molecules (or of
/// one molecule's periodic images): smooth enough for finite differences,
/// with an exact strain derivative.
class LennardJones : public LatticeCalculator {
public:
  LennardJones(const PeriodicStructure &s, double cutoff = 15.0)
      : m_numbers(s.atomic_numbers), m_cutoff(cutoff),
        m_molecule(s.atomic_numbers.size(), -1) {
    for (size_t m = 0; m < s.molecules.size(); ++m)
      for (int a : s.molecules[m])
        m_molecule[a] = static_cast<int>(m);
  }

  LatticeCalculatorResult compute(const Mat3N &r, const Mat3 &L) override {
    LatticeCalculatorResult out;
    const int n = static_cast<int>(r.cols());
    out.gradient = Mat3N::Zero(3, n);
    const Mat3 recip = L.inverse();
    int range[3];
    for (int i = 0; i < 3; ++i)
      range[i] =
          static_cast<int>(std::ceil(m_cutoff * recip.row(i).norm())) + 1;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        for (int a = -range[0]; a <= range[0]; ++a)
          for (int b = -range[1]; b <= range[1]; ++b)
            for (int c = -range[2]; c <= range[2]; ++c) {
              const bool home = a == 0 && b == 0 && c == 0;
              if (home && (i == j || (m_molecule[i] >= 0 &&
                                      m_molecule[i] == m_molecule[j])))
                continue;
              const Vec3 d = r.col(j) + L * Vec3(a, b, c) - r.col(i);
              const double x = d.norm();
              if (x >= m_cutoff)
                continue;
              const double s = sigma(i, j);
              const double e = 0.5 * (v(x, s) - v(m_cutoff, s) -
                                      (x - m_cutoff) * dv(m_cutoff, s));
              const Vec3 g =
                  0.5 * (dv(x, s) - dv(m_cutoff, s)) * d / x; // dE/dd
              out.energy += e;
              out.gradient.col(j) += g;
              out.gradient.col(i) -= g;
              out.strain_derivative += g * d.transpose();
            }
    return out;
  }
  bool supports_atom_relaxation() const override { return true; }

private:
  double sigma(int i, int j) const {
    auto s = [&](int k) { return m_numbers(k) == 1 ? 4.5 : 6.0; };
    return 0.5 * (s(i) + s(j));
  }
  static constexpr double eps = 2e-4;
  static double v(double x, double s) {
    const double q = std::pow(s / x, 6);
    return 4 * eps * (q * q - q);
  }
  static double dv(double x, double s) {
    const double q = std::pow(s / x, 6);
    return 4 * eps * (-12 * q * q + 6 * q) / x;
  }
  IVec m_numbers;
  double m_cutoff;
  std::vector<int> m_molecule;
};

/// The Lennard-Jones crystal with each molecule's atoms held together by
/// harmonic springs (at their starting lengths) between atoms within 3.2
/// Bohr: a model for which a full-atom relaxation is meaningful.
class Bonded : public LatticeCalculator {
public:
  explicit Bonded(const PeriodicStructure &s) : m_lj(s) {
    for (const auto &mol : s.molecules)
      for (size_t a = 0; a < mol.size(); ++a)
        for (size_t b = a + 1; b < mol.size(); ++b) {
          const double d =
              (s.positions.col(mol[a]) - s.positions.col(mol[b])).norm();
          if (d < 3.2)
            m_bonds.push_back({mol[a], mol[b], d});
        }
  }
  LatticeCalculatorResult compute(const Mat3N &r, const Mat3 &L) override {
    auto out = m_lj.compute(r, L);
    for (const auto &b : m_bonds) {
      const Vec3 d = r.col(b.j) - r.col(b.i);
      const double x = d.norm();
      out.energy += 0.5 * kSpring * (x - b.length) * (x - b.length);
      const Vec3 g = kSpring * (x - b.length) * d / x;
      out.gradient.col(b.j) += g;
      out.gradient.col(b.i) -= g;
      out.strain_derivative += g * d.transpose();
    }
    return out;
  }
  bool supports_atom_relaxation() const override { return true; }
  size_t num_bonds() const { return m_bonds.size(); }

private:
  struct Bond {
    int i, j;
    double length;
  };
  static constexpr double kSpring = 0.3; // Hartree/Bohr^2
  LennardJones m_lj;
  std::vector<Bond> m_bonds;
};

/// A rigid-molecule stand-in: Lennard-Jones, but not for atom relaxation.
class RigidOnly : public LennardJones {
public:
  using LennardJones::LennardJones;
  bool supports_atom_relaxation() const override { return false; }
};

Vec random_vector(int n, double scale, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> u(-scale, scale);
  Vec x(n);
  for (int i = 0; i < n; ++i)
    x(i) = u(gen);
  return x;
}

/// Largest difference between the chain-ruled gradient at x and central
/// differences of the energy, relative to the largest component.
double gradient_error(LatticeCalculator &calc, const SymmetricCoordinates &q,
                      const Vec &x, double h = 1e-4) {
  Mat3N r;
  Mat3 L;
  q.structure(x, r, L);
  const Vec g = q.gradient(x, calc.compute(r, L));
  Vec fd(g.size());
  for (int i = 0; i < g.size(); ++i) {
    Vec xp = x, xm = x;
    xp(i) += h;
    xm(i) -= h;
    q.structure(xp, r, L);
    const double ep = calc.compute(r, L).energy;
    q.structure(xm, r, L);
    const double em = calc.compute(r, L).energy;
    fd(i) = (ep - em) / (2 * h);
  }
  INFO("analytic " << g.transpose());
  INFO("numeric  " << fd.transpose());
  return (g - fd).cwiseAbs().maxCoeff() / std::max(fd.cwiseAbs().maxCoeff(),
                                                   1e-12);
}

} // namespace

TEST_CASE("symmetric strain bases follow the lattice system",
          "[crystal_relax]") {
  const std::vector<std::pair<std::string, int>> cases = {
      {"FORMAM", 4}, {"ACETAC", 3}, {"UREAXX", 2}, {"CO2", 1}};
  for (const auto &[name, dim] : cases) {
    const auto c = read_cif(name);
    const auto s = occ::crystal::periodic_structure(c);
    const auto basis =
        occ::crystal::symmetric_strain_basis(s.lattice, s.symmetry);
    INFO(name);
    REQUIRE(basis.size() == dim);
    const Mat3 inv = s.lattice.inverse();
    for (size_t i = 0; i < basis.size(); ++i) {
      REQUIRE_THAT((basis[i] - basis[i].transpose()).norm(),
                   WithinAbs(0, 1e-14));
      for (size_t j = 0; j < basis.size(); ++j)
        REQUIRE_THAT(basis[i].cwiseProduct(basis[j]).sum(),
                     WithinAbs(i == j ? 1.0 : 0.0, 1e-12));
      // invariant under every operation of the point group
      for (const auto &op : s.symmetry) {
        const Mat3 C = s.lattice * op.rotation() * inv;
        REQUIRE_THAT((C * basis[i] * C.transpose() - basis[i]).norm(),
                     WithinAbs(0, 1e-8));
      }
    }
  }
  REQUIRE(occ::crystal::symmetric_strain_basis(Mat3::Identity(), {}).size() ==
          6);
}

TEST_CASE("the test calculator's strain derivative is its energy's",
          "[crystal_relax]") {
  const auto s = occ::crystal::periodic_structure(read_cif("FORMAM"));
  LennardJones lj(s);
  const auto res = lj.compute(s.positions, s.lattice);
  const double h = 1e-5;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Mat3 F = Mat3::Identity();
      F(i, j) += h;
      const double ep = lj.compute(F * s.positions, F * s.lattice).energy;
      F(i, j) -= 2 * h;
      const double em = lj.compute(F * s.positions, F * s.lattice).energy;
      REQUIRE_THAT(res.strain_derivative(i, j),
                   WithinAbs((ep - em) / (2 * h), 1e-7));
    }
}

TEST_CASE("symmetry-reduced coordinates: counts and chain rule",
          "[crystal_relax]") {
  struct Case {
    std::string name;
    RelaxMode mode;
    int unique, translations, rotations, strains;
  };
  // UREAXX: Z' = 1/4 on 2mm, free only along the 2-fold axis; CO2: Z' =
  // 1/24 on -3, turning only about its own axis; PYRZOL: Z' = 2; FORMAM:
  // monoclinic, with a shear strain.
  const std::vector<Case> cases = {
      {"UREAXX", RelaxMode::Rigid, 1, 1, 0, 2},
      {"CO2", RelaxMode::Rigid, 1, 0, 1, 1},
      {"PYRZOL", RelaxMode::Rigid, 2, 6, 6, 3},
      {"FORMAM", RelaxMode::Rigid, 1, 3, 3, 4},
      {"UREAXX", RelaxMode::Atoms, 5, 8, 0, 2},
      {"FORMAM", RelaxMode::Atoms, 6, 18, 0, 4},
  };
  for (const auto &t : cases) {
    INFO(t.name << (t.mode == RelaxMode::Rigid ? " rigid" : " atoms"));
    const auto c = read_cif(t.name);
    const auto s = occ::crystal::periodic_structure(c);
    LennardJones lj(s);
    SymmetricCoordinates q(s, t.mode, true);
    CHECK(q.num_unique() == t.unique);
    CHECK(q.num_translations() == t.translations);
    CHECK(q.num_rotations() == t.rotations);
    CHECK(q.num_strains() == t.strains);

    // zero is the input structure
    Mat3N r;
    Mat3 L;
    q.structure(Vec::Zero(q.size()), r, L);
    REQUIRE((r - s.positions).cwiseAbs().maxCoeff() < 1e-10);

    // a random displacement keeps the space group
    const Vec x = random_vector(q.size(), 0.3, 7);
    q.structure(x, r, L);
    double deviation = 1.0;
    occ::crystal::symmetrised_crystal(c, r, L, &deviation);
    REQUIRE(deviation < 1e-8);

    REQUIRE(gradient_error(lj, q, x) < 1e-6);

    // and so does the chain rule from a moved anchor
    q.move_anchor(x);
    REQUIRE(gradient_error(lj, q, random_vector(q.size(), 0.2, 11)) < 1e-6);
  }
}

TEST_CASE("P1 coordinates move every molecule and the whole cell",
          "[crystal_relax]") {
  auto s = occ::crystal::periodic_structure(read_cif("UREAXX"));
  s.symmetry.clear();
  LennardJones lj(s);
  SymmetricCoordinates q(s, RelaxMode::Rigid, true);
  CHECK(q.num_unique() == 2);
  CHECK(q.size() == 2 * 6 + 6);
  REQUIRE(gradient_error(lj, q, random_vector(q.size(), 0.3, 3)) < 1e-6);
}

TEST_CASE("relaxing under symmetry reaches the P1 minimum",
          "[crystal_relax]") {
  const auto c = read_cif("UREAXX");
  const auto s = occ::crystal::periodic_structure(c);
  LennardJones lj(s);
  occ::crystal::CrystalRelaxSettings settings;
  settings.gradient_tolerance = 1e-7;
  const auto sym = occ::crystal::relax_crystal(lj, s, settings);
  REQUIRE(sym.converged);
  REQUIRE(sym.enthalpy < sym.initial_enthalpy);
  double deviation = 1.0;
  occ::crystal::symmetrised_crystal(c, sym.positions, sym.lattice, &deviation);
  REQUIRE(deviation < 1e-8);

  // starting from the symmetric minimum the free relaxation stays there
  PeriodicStructure moved = s;
  moved.positions = sym.positions;
  moved.lattice = sym.lattice;
  settings.use_symmetry = false;
  const auto free = occ::crystal::relax_crystal(lj, moved, settings);
  REQUIRE(free.converged);
  REQUIRE_THAT(free.enthalpy, WithinAbs(sym.enthalpy, 1e-9));

  // under pressure the cell shrinks
  settings.use_symmetry = true;
  settings.pressure = 1e-5;
  const auto pressed = occ::crystal::relax_crystal(lj, s, settings);
  REQUIRE(pressed.converged);
  REQUIRE(std::abs(pressed.lattice.determinant()) <
          std::abs(sym.lattice.determinant()));
}

TEST_CASE("full-atom relaxation of an fcc crystal", "[crystal_relax]") {
  using namespace occ::crystal;
  AsymmetricUnit asym(Mat3N::Zero(3, 1), IVec::Constant(1, 18));
  const Crystal fcc(asym, SpaceGroup("F m -3 m"), cubic_cell(5.6));
  auto s = periodic_structure(fcc);
  REQUIRE(s.positions.cols() == 4);
  LennardJones lj(s, 20.0);

  CrystalRelaxSettings settings;
  settings.mode = RelaxMode::Atoms;
  settings.gradient_tolerance = 1e-8;
  const auto sym = relax_crystal(lj, s, settings);
  REQUIRE(sym.converged);
  CHECK(sym.num_translations == 0);
  CHECK(sym.num_strains == 1);

  // P1: every atom and every strain free, a rattled start
  s.symmetry.clear();
  s.positions += 0.1 * Mat3N::Random(3, 4);
  SymmetricCoordinates q(s, RelaxMode::Atoms, true);
  REQUIRE(q.size() == 12 + 6);
  REQUIRE(gradient_error(lj, q, random_vector(q.size(), 0.2, 5)) < 1e-6);
  settings.use_symmetry = false;
  const auto free = relax_crystal(lj, s, settings);
  REQUIRE(free.converged);
  REQUIRE_THAT(free.enthalpy, WithinAbs(sym.enthalpy, 1e-9));
}

TEST_CASE("the command-line front end relaxes every atom only where the "
          "model allows", "[crystal_relax]") {
  const auto crystal = read_cif("UREAXX");
  const auto s = occ::crystal::periodic_structure(crystal);
  occ::main::CrystalRelaxOptions options;
  options.relax_atoms = true;
  REQUIRE(options.active());
  REQUIRE(occ::main::crystal_relax_settings(options).mode == RelaxMode::Atoms);

  RigidOnly rigid(s);
  REQUIRE_THROWS(occ::main::relax_and_report(rigid, s, nullptr, options, 2,
                                             "crystal_relax_test"));

  Bonded bonded(s);
  REQUIRE(bonded.num_bonds() == 2 * 7);
  options.gradient_tolerance = 1e-4; // kJ/mol/A
  const auto atoms = occ::main::relax_and_report(bonded, s, nullptr, options,
                                                 2, "crystal_relax_test");
  REQUIRE(atoms.result.converged);
  CHECK(atoms.result.num_translations == 8); // 5 unique atoms on 2mm sites
  CHECK(atoms.result.num_rotations == 0);

  // the rigid relaxation's minimum is a constrained one: freeing the atoms
  // goes lower, and moves them off their rigid geometry
  options.relax_atoms = false;
  options.relax = true;
  const auto rigid_relax = occ::main::relax_and_report(
      bonded, s, nullptr, options, 2, "crystal_relax_test");
  REQUIRE(rigid_relax.result.converged);
  CHECK(atoms.result.enthalpy < rigid_relax.result.enthalpy - 1e-7);
}

TEST_CASE("elastic constants from the gradient match the energy's",
          "[crystal_relax]") {
  using namespace occ::crystal;
  auto s = periodic_structure(read_cif("FORMAM"));
  s.symmetry.clear();
  LennardJones lj(s);
  // the internal coordinates at their minimum in this cell, so that the
  // relaxed constants are second derivatives of the relaxed energy
  CrystalRelaxSettings settings;
  settings.relax_cell = false;
  settings.use_symmetry = false;
  settings.gradient_tolerance = 1e-10;
  settings.max_iterations = 2000;
  const auto min = relax_crystal(lj, s, settings);
  REQUIRE(min.converged);
  s.positions = min.positions;

  const auto C = elastic_constants(lj, s);
  CHECK(C.dropped_modes == 3);
  const double V = std::abs(s.lattice.determinant());
  // the energy of the strained crystal, molecules' centres of mass moved
  // with the cell (and, relaxed, every molecule then relaxed in it)
  auto strained = [&](const Vec6 &voigt, bool relax) {
    Mat3 e;
    e << voigt(0), voigt(5) / 2, voigt(4) / 2, voigt(5) / 2, voigt(1),
        voigt(3) / 2, voigt(4) / 2, voigt(3) / 2, voigt(2);
    const Mat3 F = Mat3::Identity() + e;
    PeriodicStructure t = s;
    t.lattice = F * s.lattice;
    for (const auto &mol : s.molecules) {
      Vec3 c = Vec3::Zero();
      double M = 0.0;
      for (int a : mol) {
        const double m = occ::core::Element(s.atomic_numbers(a)).mass();
        c += m * s.positions.col(a);
        M += m;
      }
      c /= M;
      for (int a : mol)
        t.positions.col(a) = s.positions.col(a) + (F * c - c);
    }
    if (!relax)
      return lj.compute(t.positions, t.lattice).energy;
    return relax_crystal(lj, t, settings).enthalpy;
  };
  const double d = 2e-3;
  const double e0 = lj.compute(s.positions, s.lattice).energy;
  for (int j = 0; j < 6; ++j) {
    Vec6 v = Vec6::Zero();
    v(j) = d;
    for (bool relax : {false, true}) {
      const double second =
          (strained(v, relax) + strained(-v, relax) - 2 * e0) / (d * d * V);
      const double analytic = relax ? C.relaxed(j, j) : C.clamped(j, j);
      INFO("voigt " << j << " relaxed " << relax);
      CHECK_THAT(analytic, WithinAbs(second, 2e-3 * std::abs(second) + 1e-9));
    }
  }
  // the residual stress is the strain derivative's
  const auto r = lj.compute(s.positions, s.lattice);
  CHECK_THAT(C.stress(0), WithinAbs(r.strain_derivative(0, 0) / V, 1e-14));
}
