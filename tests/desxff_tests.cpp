#include <occ/core/element.h>
#include <occ/core/units.h>
#include <occ/desxff/calculator.h>
#include <occ/desxff/crystal.h>
#include <occ/desxff/derive.h>
#include <occ/io/cifparser.h>
#include <occ/driver/single_point.h>
#include <occ/io/occ_input.h>
#include <occ/io/xyz.h>
#include <Eigen/Geometry>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <occ/desxff/frames.h>
#include <occ/desxff/kernels.h>
#include <occ/desxff/evaluator.h>
#include <occ/desxff/extxyz.h>
#include <occ/desxff/model.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
namespace dx = occ::desxff;

namespace {

const std::string kData = std::string(OCC_TEST_DATA_DIR) + "/desxff/";

occ::Mat3 rotation_zyz(double a, double b, double c) {
  return (Eigen::AngleAxisd(a, occ::Vec3::UnitZ()) *
          Eigen::AngleAxisd(b, occ::Vec3::UnitY()) *
          Eigen::AngleAxisd(c, occ::Vec3::UnitZ()))
      .toRotationMatrix();
}

dx::Set random_set(std::mt19937 &rng) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  dx::Set s;
  for (auto &v : s)
    v = u(rng);
  return s;
}

// The set of point charges q_k at x_k (relative to the atom): primitive
// moments sum_k q_k x^t y^u z^v, exactly what an SI Eq. 5 set holds.
dx::Set moments_of(const std::vector<double> &q,
                   const std::vector<occ::Vec3> &x) {
  dx::Set s{};
  for (int l = 0; l <= 3; ++l)
    for (int t = l; t >= 0; --t)
      for (int u = l - t; u >= 0; --u) {
        const int v = l - t - u;
        double m = 0.0;
        for (size_t k = 0; k < q.size(); ++k)
          m += q[k] * std::pow(x[k].x(), t) * std::pow(x[k].y(), u) *
               std::pow(x[k].z(), v);
        s[dx::hermite_index(t, u, v)] = m;
      }
  return s;
}

} // namespace

TEST_CASE("the electrostatic kernel's limits", "[desxff][kernels]") {
  // Far apart, every kernel is 1/r; points are exactly 1/r.
  auto F = [](double r, double wi, double wj) {
    return dx::kernel_derivatives<1>(r, [&](const auto &x) {
      return dx::kernels::electrostatic(x, wi, wj);
    })[0];
  };
  CHECK_THAT(F(2.0, 0.0, 0.0), WithinRel(0.5, 1e-15));
  CHECK_THAT(F(60.0, 0.4, 0.0), WithinRel(1.0 / 60.0, 1e-12));
  CHECK_THAT(F(60.0, 0.4, 0.7), WithinRel(1.0 / 60.0, 1e-12));
  CHECK_THAT(F(60.0, 0.5, 0.5), WithinRel(1.0 / 60.0, 1e-12));
  // At contact the clouds are finite: point-cloud 1/(2w), cloud-cloud
  // 5/(16 w) at equal widths (the energy of two unit Slater 1s clouds).
  CHECK_THAT(F(1e-6, 0.4, 0.0), WithinRel(1.0 / 0.8, 1e-5));
  CHECK_THAT(F(1e-6, 0.5, 0.5), WithinRel(5.0 / (16.0 * 0.5), 1e-5));
  // Just past the equal-width switch, the unequal form agrees with the equal
  // one at the mean width to O(delta^2).
  const double w1 = 0.5 * (1 + 2e-4), wbar = 0.5 * (0.5 + w1);
  CHECK_THAT(F(1.3, 0.5, w1), WithinRel(F(1.3, wbar, wbar), 1e-7));
}

TEST_CASE("kernel derivatives in s match finite differences",
          "[desxff][kernels]") {
  // D_m = d^m F / ds^m with s = r^2 / 2: check D_1 and D_2 by central
  // differences in s for each kernel.
  const double r0 = 2.3, s0 = 0.5 * r0 * r0, h = 1e-4;
  auto check = [&](auto kernel) {
    const auto D = dx::kernel_derivatives<3>(r0, kernel);
    auto f = [&](double s) {
      return dx::kernel_derivatives<1>(std::sqrt(2 * s), kernel)[0];
    };
    CHECK_THAT(D[1], WithinRel((f(s0 + h) - f(s0 - h)) / (2 * h), 1e-7));
    CHECK_THAT(D[2],
               WithinRel((f(s0 + h) - 2 * f(s0) + f(s0 - h)) / (h * h), 1e-5));
  };
  check([](const auto &r) { return dx::kernels::electrostatic(r, 0.45, 0.0); });
  check([](const auto &r) { return dx::kernels::electrostatic(r, 0.45, 0.6); });
  check([](const auto &r) { return dx::kernels::exchange(r, 0.45, 0.6); });
  check([](const auto &r) { return dx::kernels::exchange(r, 0.5, 0.5); });
  check([](const auto &r) {
    return dx::kernels::dispersion(r, 2.1, 2.6, 1.032, 1.076);
  });
  // and 1/r's closed form
  const auto C = dx::coulomb_derivatives<5>(r0);
  const auto J = dx::kernel_derivatives<5>(
      r0, [](const auto &r) { return dx::kernels::electrostatic(r, 0.0, 0.0); });
  for (int m = 0; m < 5; ++m)
    CHECK_THAT(J[m], WithinRel(C[m], 1e-13));
}

TEST_CASE("SI Eq. 5 through 1/r is the energy of the point charges",
          "[desxff][kernels]") {
  // Two atoms, each a little cluster of point charges; their sets hold the
  // primitive moments to rank 3. The multipole energy converges to the
  // charge-charge sum as the separation grows: the truncation at rank 3 is
  // the only error, about q d^4 / R^5 ~ 1e-10 here.
  const std::vector<double> qa{0.3, -0.5, 0.25}, qb{-0.2, 0.45, 0.1};
  const std::vector<occ::Vec3> xa{{0.05, -0.02, 0.03}, {-0.04, 0.06, 0.0},
                                  {0.01, 0.0, -0.05}},
      xb{{-0.03, 0.02, 0.04}, {0.05, -0.01, 0.02}, {0.0, -0.04, -0.03}};
  const auto sa = moments_of(qa, xa), sb = moments_of(qb, xb);
  const occ::Vec3 R(3.4, -4.8, 6.2);
  double exact = 0.0;
  for (size_t i = 0; i < qa.size(); ++i)
    for (size_t j = 0; j < qb.size(); ++j)
      exact += qa[i] * qb[j] / (R + xb[j] - xa[i]).norm();
  const double e = dx::pair_energy(sa, sb, R,
                                   [](const auto &r) {
                                     return dx::kernels::electrostatic(r, 0.0,
                                                                       0.0);
                                   });
  CHECK_THAT(e, WithinAbs(exact, 1e-9));
}

TEST_CASE("a pair energy is invariant under rotating everything",
          "[desxff][kernels]") {
  std::mt19937 rng(17);
  const auto sa = random_set(rng), sb = random_set(rng);
  const occ::Vec3 R(1.1, 2.2, -0.7);
  const occ::Mat3 Q = rotation_zyz(0.4, 1.9, -2.2);
  auto kernel = [](const auto &r) {
    return dx::kernels::exchange(r, 0.7, 0.9);
  };
  const occ::Vec3 RQ = Q * R;
  const double e0 = dx::pair_energy(sa, sb, R, kernel);
  const double e1 = dx::pair_energy(dx::rotate_set(sa, Q), dx::rotate_set(sb, Q),
                                    RQ, kernel);
  CHECK_THAT(e1, WithinRel(e0, 1e-12));
}

TEST_CASE("rotating a set and back is the identity", "[desxff][frames]") {
  std::mt19937 rng(3);
  const auto s = random_set(rng);
  const occ::Mat3 Q = rotation_zyz(-1.2, 0.8, 2.9);
  const auto back = dx::rotate_set(dx::rotate_set(s, Q), Q.transpose());
  for (int k = 0; k < dx::kSetSize; ++k)
    CHECK_THAT(back[k], WithinAbs(s[k], 1e-14));
  // and a set of point charges rotates as its charges do
  const std::vector<double> q{0.3, -0.5};
  const std::vector<occ::Vec3> x{{0.1, -0.2, 0.3}, {-0.25, 0.05, 0.15}};
  const auto rot = dx::rotate_set(moments_of(q, x), Q);
  const auto direct = moments_of(q, {Q * x[0], Q * x[1]});
  for (int k = 0; k < dx::kSetSize; ++k)
    CHECK_THAT(rot[k], WithinAbs(direct[k], 1e-14));
}

TEST_CASE("benzene's frames follow klasp's rule", "[desxff][frames]") {
  const auto model = dx::read_model(kData + "benzene_model.json");
  REQUIRE(model.molecules.size() == 1);
  const auto &m = model.molecules[0];
  REQUIRE(m.size() == 12);
  // Every carbon has two non-collinear neighbours, ranked carbon first then
  // hydrogen: a TwoNeighbours frame on its two ring neighbours. A hydrogen has
  // one neighbour, whose other neighbours are two ring carbons of one class.
  for (int a = 0; a < m.size(); ++a) {
    CAPTURE(a);
    if (m.atomic_numbers[a] == 6) {
      CHECK(m.frames[a].kind == dx::FrameKind::TwoNeighbours);
      CHECK(m.atomic_numbers[m.frames[a].b[0]] == 6);
      CHECK(m.atomic_numbers[m.frames[a].b[1]] == 6);
    } else {
      CHECK(m.frames[a].kind == dx::FrameKind::NeighbourAndTwoSeconds);
    }
  }
  // the axes are orthonormal and right-handed
  for (const auto &R : m.axes(m.reference)) {
    CHECK_THAT((R.transpose() * R - occ::Mat3::Identity()).norm(),
               WithinAbs(0.0, 1e-14));
    CHECK_THAT(R.determinant(), WithinAbs(1.0, 1e-14));
  }
}

TEST_CASE("a model survives writing and reading", "[desxff][model]") {
  // read in local frames, written in reference axes
  const auto model = dx::read_model(kData + "benzene_model.json");
  {
    const auto back = dx::read_model_json(dx::write_model_json(model));
    const auto &a = model.molecules[0], &b = back.molecules[0];
    REQUIRE(b.size() == a.size());
    CHECK(b.frames == a.frames);
    for (int i = 0; i < a.size(); ++i)
      for (int k = 0; k < dx::kSetSize; ++k) {
        CHECK_THAT(b.es[i][k], WithinAbs(a.es[i][k], 1e-13));
        CHECK_THAT(b.ex[i][k], WithinAbs(a.ex[i][k], 1e-13));
        CHECK_THAT(b.induction->static_set[i][k],
                   WithinAbs(a.induction->static_set[i][k], 1e-13));
      }
    for (int i = 0; i < a.size(); ++i)
      for (int k = 0; k < 6; ++k)
        CHECK_THAT(b.induction->alpha[i][k],
                   WithinAbs(a.induction->alpha[i][k], 1e-13));
    CHECK(back.a6 == model.a6);
    CHECK(back.taper == model.taper);
    CHECK(back.core == model.core);
  }
}

TEST_CASE("models with shape dependence are refused", "[desxff][model]") {
  const std::string doc = R"({"molecules": [{"elements": ["He"], "bonds": [],
    "reference": [[0, 0, 0]], "es": [[0]], "factors": [{"host": 0}]}]})";
  CHECK_THROWS_AS(dx::read_model_json(doc), std::invalid_argument);
  const std::string local2 = R"({"molecules": [{"elements": ["He"],
    "bonds": [], "frame": "local2", "reference": [[0, 0, 0]]}]})";
  CHECK_THROWS_AS(dx::read_model_json(local2), std::invalid_argument);
}

// klasp's DES-XFF evaluator (host path) on the benzene model and its first
// dimer, each term from a variant model with
// the other terms switched off; Hartree, %.17g. "hard": taper 0 and
// es_diffuse = es, which leaves no taper anywhere.
TEST_CASE("the benzene dimer matches klasp term by term",
          "[desxff][evaluator]") {
  auto model = dx::read_model(kData + "benzene_model.json");
  const auto frames = dx::read_extxyz(kData + "benzene_dimer.extxyz");
  REQUIRE(frames.size() == 1);
  struct Ref {
    double es, ex, ds, ind, total;
  };
  auto check = [&](const Ref &ref) {
    const dx::Evaluator ev(model, dx::placed_molecules(model, frames[0]));
    REQUIRE(ev.num_atoms() == 24);
    const auto ind = ev.induction();
    CHECK(ind.converged);
    const auto t = ev.terms();
    CHECK_THAT(t.es, WithinRel(ref.es, 1e-10));
    CHECK_THAT(t.ex, WithinRel(ref.ex, 1e-10));
    CHECK_THAT(t.ds, WithinRel(ref.ds, 1e-10));
    CHECK_THAT(t.ind, WithinRel(ref.ind, 1e-10));
    CHECK(t.datm == 0.0);
    CHECK_THAT(t.total(), WithinRel(ref.total, 1e-10));
  };
  SECTION("klasp's default taper") {
    check({-0.062393040504680836, 0.076537058936078275,
           -0.0091259345235637085, -0.00092479613307320998,
           0.0040932877747605016});
  }
  SECTION("hard cutoffs") {
    model.taper = 0.0;
    model.es_diffuse_cutoff = model.es_cutoff;
    check({-0.06239304050471936, 0.076601845045064801,
           -0.0091259345282920859, -0.00092479613307320998,
           0.0041580738789801352});
  }
}

TEST_CASE("the extended XYZ reader keeps molecules and the lattice",
          "[desxff][extxyz]") {
  const auto f = dx::parse_extxyz(
      "3\nLattice=\"10 0 0 0 11 0 0 0 12\" "
      "Properties=species:S:1:pos:R:3:molecule:I:1 energy=-1.5 name=\"a b\"\n"
      "O 0 0 0 7\nH 1 0 0 7\nHe 5 5 5 2\n");
  REQUIRE(f.size() == 1);
  CHECK(f[0].species == std::vector<std::string>{"O", "H", "He"});
  CHECK(f[0].molecule == std::vector<int>{7, 7, 2});
  REQUIRE(f[0].lattice);
  CHECK((*f[0].lattice)(1, 1) == 11.0);
  CHECK(f[0].info.at("energy") == "-1.5");
  CHECK(f[0].info.at("name") == "a b");
}

// ---------------------------------------------------------------------------
// model0: every per-atom parameter of CO2 against an independent (Python)
// implementation of the same derivation, from the same
// wB97X/def2-SVPD SCF with exact integrals. CO2 is well conditioned; buried
// atoms (urea's C) are not, which is why derive tightens the ISA. The SCF
// here stays on exact integrals (as `occ desxff derive --exact-integrals`)
// to pin the derivation against the reference, not occ's acceleration.
TEST_CASE("model0 reproduces the reference derivation for CO2",
          "[desxff][derive]") {
  using Catch::Matchers::WithinRel;
  const auto mol = occ::io::molecule_from_xyz_string(
      "3\nCO2\nC 0 0 0\n"
      "O -0.668070652011168 -0.668070652011168 -0.668070652011168\n"
      "O 0.668070652011168 0.668070652011168 0.668070652011168\n");
  occ::io::OccInput input;
  input.method.name = "wb97x";
  input.basis.name = "def2-svpd";
  input.basis.spherical = true;
  input.method.ri_policy = occ::io::RIPolicy::None;
  input.geometry.set_molecule(mol);
  const auto wfn = occ::driver::single_point(input);

  occ::desxff::Model0Settings settings;
  occ::desxff::Model0Atoms d;
  const auto m = occ::desxff::derive_model0(wfn, settings, &d);

  // q, q_cloud, q_ex and w_ex from occ's variational ISA on a molecular
  // grid (B-spline pro-atoms, charges integrated where they are solved).
  // The reference's radial-grid ISA gave q(C) = 0.95246, 3.8e-3 e higher,
  // with a 1e-2 e electron-count leak shared out afterwards; horton-part's
  // classic ISA agrees with occ's to 1e-4 e on this molecule. Reference at
  // the default ISA grid (radial 1e-16, knots one per shell); over radial
  // 1e-14..1e-20, q moves by 2e-4 e and q_ex by 0.2% (its fit sees the
  // pro-atoms' tails), so these pin the implementation, not the physics.
  const double q[] = {0.948604356, -0.4743022052};
  const double qc[] = {-3.5756201197, -6.6255111501};
  const double wes[] = {0.43050767221995606, 0.39301595929600613};
  const double qx[] = {2.6887588092, 6.2485843757};
  const double wx[] = {0.5279457974, 0.4666748531};
  const double qd[] = {0.020490682642217848, 0.03348546032143911};
  const double wd[] = {6.192173025513577, 4.745004719642698};
  const double pol[] = {9.866928051018121, 5.133380101246262};
  for (int a = 0; a < 2; ++a) {
    CHECK_THAT(d.q(a), WithinRel(q[a], 1e-4));
    CHECK_THAT(d.q_cloud(a), WithinRel(qc[a], 1e-4));
    CHECK_THAT(d.w_es(a), WithinRel(wes[a], 1e-10)); // a grid point
    CHECK_THAT(d.q_ex(a), WithinRel(qx[a], 1e-4));
    CHECK_THAT(d.w_ex(a), WithinRel(wx[a], 1e-4));
    CHECK_THAT(d.q_ds(a), WithinRel(qd[a], 1e-4));
    CHECK_THAT(d.w_ds(a), WithinRel(wd[a], 1e-4));
    CHECK_THAT(d.polarizability(a), WithinRel(pol[a], 1e-4));
  }
  CHECK(d.sp[0]);
  CHECK_FALSE(d.sp[1]);
  REQUIRE(m.bonds.size() == 2);
  // the bond charges reproduce the atomic charges
  REQUIRE(m.induction);
  CHECK(std::abs(m.induction->bond_charges[0] + m.induction->bond_charges[1] -
                 d.q(0)) < 1e-10);
  // the local sets rotate back to the derived ones at the reference geometry,
  // but for the non-axial noise symmetrised away, and are axial
  const auto R = m.axes(m.reference);
  for (int a = 0; a < 3; ++a) {
    CHECK(m.frames[a].kind == occ::desxff::FrameKind::Diatomic);
    const auto es = occ::desxff::rotate_set(m.es[a], R[a]);
    const auto axial = occ::desxff::axial_average(m.es[a]);
    for (int k = 0; k < occ::desxff::kSetSize; ++k) {
      CHECK(std::abs(es[k] - d.es[a][k]) < 2e-4);
      CHECK(std::abs(axial[k] - m.es[a][k]) < 1e-14);
    }
  }
}

// ---------------------------------------------------------------------------
// Crystals: the Ewald sums must not depend on kappa
TEST_CASE("crystal electrostatics and induction do not depend on kappa",
          "[desxff][ewald]") {
  namespace dx = occ::desxff;
  for (const std::string name : {"co2", "urea"}) {
    const auto model = dx::read_model(kData + name + "_model.json");
    const auto frames = dx::read_extxyz(kData + name + "_crystal.extxyz");
    REQUIRE(frames.size() == 1);
    dx::Evaluator ev(model, dx::placed_molecules(model, frames[0]),
                     dx::cell(frames[0]));
    const double kappa = ev.ewald_kappa();
    const double es = ev.electrostatics(), ind = ev.induction().energy;
    for (double f : {0.7, 1.4}) {
      INFO(name << ", kappa x " << f);
      ev.set_ewald_kappa(f * kappa);
      CHECK_THAT(ev.electrostatics(), WithinRel(es, 1e-9));
      CHECK_THAT(ev.induction().energy, WithinRel(ind, 1e-9));
    }
  }
}

// ---------------------------------------------------------------------------
// Crystals: the energy per cell is the crystal's, whatever cell describes it
namespace {

struct Cell {
  std::vector<occ::desxff::PlacedMolecule> molecules;
  occ::Mat3 lattice;
};

double cell_energy(const occ::desxff::Model &model, const Cell &cell) {
  return occ::desxff::Evaluator(model, cell.molecules, cell.lattice)
      .terms()
      .total();
}

} // namespace

TEST_CASE("a crystal's energy does not depend on the cell describing it",
          "[desxff][ewald]") {
  namespace dx = occ::desxff;
  // acetic acid with DATM: every term of the crystal
  const auto model = dx::read_model(kData + "acetic_acid_model.json");
  const auto frame =
      dx::read_extxyz(kData + "acetic_acid_crystal.extxyz").at(0);
  const Cell cell{dx::placed_molecules(model, frame), *dx::cell(frame)};
  const double e = cell_energy(model, cell);
  const occ::Vec3 a = cell.lattice.col(0), b = cell.lattice.col(1);

  SECTION("a 1x2x1 supercell holds twice the energy") {
    Cell super = cell;
    super.lattice.col(1) = 2.0 * b;
    for (auto m : cell.molecules) {
      m.positions.colwise() += b;
      super.molecules.push_back(m);
    }
    CHECK_THAT(cell_energy(model, super), WithinRel(2.0 * e, 1e-11));
  }
  SECTION("translating the crystal") {
    Cell shifted = cell;
    for (auto &m : shifted.molecules)
      m.positions.colwise() += occ::Vec3(0.3, -1.1, 2.7);
    CHECK_THAT(cell_energy(model, shifted), WithinRel(e, 1e-11));
  }
  SECTION("one molecule by a lattice vector") {
    Cell moved = cell;
    moved.molecules[1].positions.colwise() += a - b;
    CHECK_THAT(cell_energy(model, moved), WithinRel(e, 1e-11));
  }
  SECTION("the mirror image of the crystal") {
    // every molecule the template's mirror image, through local frames of
    // both handednesses (acetic acid has TwoNeighbours and bond frames)
    Cell mirror = cell;
    mirror.lattice.row(0) *= -1.0;
    for (auto &m : mirror.molecules) {
      m.positions.row(0) *= -1.0;
      m.mirrored = true;
    }
    CHECK_THAT(cell_energy(model, mirror), WithinRel(e, 1e-11));
  }
  SECTION("a skewed choice of cell vectors") {
    Cell skew = cell;
    skew.lattice.col(1) = b + 3.0 * a;
    CHECK_THAT(cell_energy(model, skew), WithinRel(e, 1e-11));
  }
}

TEST_CASE("unit cells are placed on templates in occ's atom order",
          "[desxff][crystal]") {
  namespace dx = occ::desxff;
  occ::io::CifParser parser;
  const auto crystal = parser.parse_crystal_from_file(
      std::string(OCC_TEST_DATA_DIR) + "/compack/acetic-a.cif");
  REQUIRE(crystal.has_value());
  const auto &unique = crystal->symmetry_unique_molecules();
  REQUIRE(unique.size() == 1);

  // a template carrying only the geometry: all placement looks at
  dx::Model model;
  dx::MoleculeTemplate t;
  const auto Z = unique[0].atomic_numbers();
  for (int a = 0; a < Z.size(); ++a) {
    t.atomic_numbers.push_back(Z(a));
    t.elements.push_back(occ::core::Element(Z(a)).symbol());
  }
  t.reference = unique[0].positions() * occ::units::ANGSTROM_TO_BOHR;
  model.molecules.push_back(t);

  const auto cell = dx::unit_cell(model, *crystal);
  REQUIRE(cell.molecules.size() == crystal->unit_cell_molecules().size());
  for (const auto &m : cell.molecules) {
    // each a rigid image of the template
    for (int a = 0; a < t.size(); ++a)
      for (int b = a + 1; b < t.size(); ++b)
        CHECK_THAT((m.positions.col(a) - m.positions.col(b)).norm(),
                   WithinAbs((t.reference.col(a) - t.reference.col(b)).norm(),
                             1e-6));
  }

  // the same atoms in another order are refused, not misread
  int o1 = -1, o2 = -1;
  for (int a = 0; a < t.size(); ++a)
    if (t.atomic_numbers[a] == 8)
      (o1 < 0 ? o1 : o2) = a;
  REQUIRE(o2 >= 0);
  auto &ref = model.molecules[0].reference;
  const occ::Vec3 tmp = ref.col(o1);
  ref.col(o1) = ref.col(o2);
  ref.col(o2) = tmp;
  CHECK_THROWS_AS(dx::unit_cell(model, *crystal), std::invalid_argument);
}

TEST_CASE("a crystal read as a CIF has its extended XYZ energy",
          "[desxff][crystal]") {
  // acetic acid with DATM, its frame written as a P1 crystal: every
  // molecule symmetry-unique, on a copy of the one template
  const auto model = dx::read_model(kData + "acetic_acid_model.json");
  const auto frame =
      dx::read_extxyz(kData + "acetic_acid_crystal.extxyz").at(0);
  const auto molecules = dx::placed_molecules(model, frame);
  const occ::Mat3 lattice = *dx::cell(frame);
  const double e = dx::Evaluator(model, molecules, lattice).terms().total();

  int n = 0;
  for (const auto &m : molecules)
    n += m.positions.cols();
  occ::Mat3N frac(3, n);
  occ::IVec numbers(n);
  int i = 0;
  for (const auto &m : molecules)
    for (int a = 0; a < m.positions.cols(); ++a, ++i) {
      frac.col(i) = lattice.inverse() * m.positions.col(a);
      numbers(i) = model.molecules[0].atomic_numbers[a];
    }
  const occ::crystal::Crystal crystal(
      occ::crystal::AsymmetricUnit(frac, numbers), occ::crystal::SpaceGroup(1),
      occ::crystal::UnitCell::from_lattice_vectors(
          lattice / occ::units::ANGSTROM_TO_BOHR));
  REQUIRE(crystal.symmetry_unique_molecules().size() == molecules.size());
  // each template's reference is its own molecule: klasp's frame holds
  // molecules 0.1 Bohr from the template geometry, which placement refuses
  dx::Model p1 = model;
  p1.molecules.assign(molecules.size(), model.molecules[0]);
  for (size_t m = 0; m < molecules.size(); ++m)
    p1.molecules[m].reference = molecules[m].positions;
  const auto cell = dx::unit_cell(p1, crystal);
  CHECK_THAT(dx::Evaluator(p1, cell.molecules, cell.lattice).terms().total(),
             WithinRel(e, 1e-10));
}

TEST_CASE("a strained unit cell goes back to its space group",
          "[desxff][crystal]") {
  occ::io::CifParser parser;
  const auto crystal = parser.parse_crystal_from_file(
      std::string(OCC_TEST_DATA_DIR) + "/compack/acetic-a.cif");
  REQUIRE(crystal.has_value());
  const auto &unique = crystal->symmetry_unique_molecules();
  dx::Model model;
  dx::MoleculeTemplate t;
  const auto Z = unique[0].atomic_numbers();
  for (int a = 0; a < Z.size(); ++a) {
    t.atomic_numbers.push_back(Z(a));
    t.elements.push_back(occ::core::Element(Z(a)).symbol());
  }
  t.reference = unique[0].positions() * occ::units::ANGSTROM_TO_BOHR;
  model.molecules.push_back(t);
  auto cell = dx::unit_cell(model, *crystal);

  // an affine strain keeps every fractional coordinate and the symmetry
  occ::Mat3 strain;
  strain << 1.02, 0.01, 0.0, 0.01, 0.99, 0.005, 0.0, 0.005, 1.01;
  for (auto &m : cell.molecules)
    m.positions = strain * m.positions;
  const occ::Mat3 lattice = strain * cell.lattice;

  double deviation = 1.0;
  auto positions = [&] {
    occ::Mat3N r(3, 0);
    for (const auto &m : cell.molecules) {
      r.conservativeResize(3, r.cols() + m.positions.cols());
      r.rightCols(m.positions.cols()) = m.positions;
    }
    return r;
  };
  const auto out = occ::crystal::symmetrised_crystal(*crystal, positions(),
                                                     lattice, &deviation);
  CHECK(deviation < 1e-10);
  CHECK(out.space_group().number() == crystal->space_group().number());
  CHECK_THAT((out.unit_cell().direct() -
              lattice / occ::units::ANGSTROM_TO_BOHR)
                 .cwiseAbs()
                 .maxCoeff(),
             WithinAbs(0.0, 1e-12));
  CHECK_THAT((out.asymmetric_unit().positions -
              crystal->asymmetric_unit().positions)
                 .cwiseAbs()
                 .maxCoeff(),
             WithinAbs(0.0, 1e-10));

  // moving one molecule breaks the symmetry, and says by how much
  cell.molecules[1].positions.colwise() += occ::Vec3(0.01, 0.0, 0.0);
  occ::crystal::symmetrised_crystal(*crystal, positions(), lattice,
                                    &deviation);
  CHECK(deviation > 1e-3);
}

// ---------------------------------------------------------------------------
// Gradients against central differences of the energy
namespace {

void check_gradient(const occ::desxff::Model &model,
                    const std::vector<occ::desxff::PlacedMolecule> &molecules,
                    std::optional<occ::Mat3> lattice, int stride) {
  namespace dx = occ::desxff;
  const dx::Evaluator ev(model, molecules, lattice);
  const auto g = ev.gradient();
  CHECK_THAT(g.energy.total(), WithinRel(ev.terms().total(), 1e-12));
  constexpr double h = 1e-4;
  int atom = 0;
  for (size_t m = 0; m < molecules.size(); ++m)
    for (int a = 0; a < molecules[m].positions.cols(); ++a, ++atom) {
      if (atom % stride)
        continue;
      for (int x = 0; x < 3; ++x) {
        auto energy = [&](double step) {
          auto moved = molecules;
          moved[m].positions(x, a) += step;
          return dx::Evaluator(model, moved, lattice).terms().total();
        };
        const double fd = (energy(h) - energy(-h)) / (2 * h);
        INFO("molecule " << m << " atom " << a << " axis " << x);
        CHECK_THAT(g.atoms(x, atom), WithinAbs(fd, 1e-8));
      }
    }
}

} // namespace

TEST_CASE("cluster gradients match finite differences", "[desxff][gradient]") {
  namespace dx = occ::desxff;
  const auto model = dx::read_model(kData + "benzene_model.json");
  const auto frame = dx::read_extxyz(kData + "benzene_dimer.extxyz").at(0);
  check_gradient(model, dx::placed_molecules(model, frame), std::nullopt, 1);
}

TEST_CASE("crystal gradients match finite differences", "[desxff][gradient]") {
  namespace dx = occ::desxff;
  const auto model = dx::read_model(kData + "acetic_acid_model.json");
  const auto frame =
      dx::read_extxyz(kData + "acetic_acid_crystal.extxyz").at(0);
  const auto molecules = dx::placed_molecules(model, frame);
  const occ::Mat3 lattice = *dx::cell(frame);
  SECTION("as given") { check_gradient(model, molecules, lattice, 3); }
  SECTION("mirrored") {
    auto mirror = molecules;
    occ::Mat3 L = lattice;
    L.row(0) *= -1.0;
    for (auto &m : mirror) {
      m.positions.row(0) *= -1.0;
      m.mirrored = true;
    }
    check_gradient(model, mirror, L, 5);
  }
}

TEST_CASE("the rigid-molecule cell gradient matches finite differences",
          "[desxff][gradient]") {
  namespace dx = occ::desxff;
  const auto model = dx::read_model(kData + "acetic_acid_model.json");
  const auto frame =
      dx::read_extxyz(kData + "acetic_acid_crystal.extxyz").at(0);
  const auto molecules = dx::placed_molecules(model, frame);
  const occ::Mat3 lattice = *dx::cell(frame);
  const auto g = dx::Evaluator(model, molecules, lattice).gradient();
  auto energy = [&](const occ::Mat3 &F) {
    auto moved = molecules;
    for (auto &m : moved) {
      const occ::Vec3 c = m.positions.rowwise().mean();
      m.positions.colwise() += (F - occ::Mat3::Identity()) * c;
    }
    return dx::Evaluator(model, moved, F * lattice).terms().total();
  };
  constexpr double h = 1e-5;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      occ::Mat3 Fp = occ::Mat3::Identity(), Fm = Fp;
      Fp(a, b) += h;
      Fm(a, b) -= h;
      const double fd = (energy(Fp) - energy(Fm)) / (2 * h);
      INFO("F(" << a << "," << b << ")");
      CHECK_THAT(g.strain(a, b), WithinAbs(fd, 1e-7));
    }
}

// ---------------------------------------------------------------------------
// model0 of atoms and ions: SI Eq. 8's static charges with no bonds, and a
// molecular charge the bond increments cannot carry
namespace {

occ::qm::Wavefunction model0_scf(const std::string &xyz, int charge) {
  auto mol = occ::io::molecule_from_xyz_string(xyz);
  mol.set_charge(charge);
  occ::desxff::require_closed_shell(mol);
  occ::io::OccInput input;
  input.method.name = "wb97x";
  input.basis.name = "def2-svpd";
  input.basis.spherical = true;
  input.method.ri_policy = occ::io::RIPolicy::None;
  input.method.scf_commutator_threshold = 1e-8;
  input.geometry.set_molecule(mol);
  input.electronic.charge = charge;
  return occ::driver::single_point(input);
}

/// Each atom's static charge: bond increments plus atom charges.
std::vector<double> static_totals(const occ::desxff::MoleculeTemplate &t) {
  std::vector<double> q(t.size(), 0.0);
  const auto &ind = *t.induction;
  for (size_t b = 0; b < ind.bond_charges.size(); ++b) {
    q[t.bonds[b][0]] += ind.bond_charges[b];
    q[t.bonds[b][1]] -= ind.bond_charges[b];
  }
  for (size_t a = 0; a < ind.atom_charges.size(); ++a)
    q[a] += ind.atom_charges[a];
  return q;
}

} // namespace

TEST_CASE("model0 of atoms and ions", "[desxff][derive]") {
  namespace dx = occ::desxff;
  SECTION("open-shell monomers are refused before any SCF") {
    auto oh = occ::io::molecule_from_xyz_string("2\nOH\nO 0 0 0\nH 0 0 0.97\n");
    CHECK_THROWS_AS(dx::require_closed_shell(oh), std::invalid_argument);
    oh.set_charge(-1);
    CHECK_NOTHROW(dx::require_closed_shell(oh));
  }
  SECTION("a neon atom carries no static charge") {
    dx::Model model = dx::model0({model0_scf("1\nNe\nNe 0 0 0\n", 0)});
    const auto &t = model.molecules[0];
    REQUIRE(t.induction);
    CHECK(t.bonds.empty());
    CHECK(t.induction->atom_charges.empty());
    CHECK(std::abs(t.es[0][0]) < 1e-12);
    // the cloud's monopole is not a charge: two atoms 3 Angstrom apart
    // polarise each other only through the clouds' penetration
    std::vector<dx::PlacedMolecule> pair(2);
    pair[0].positions = occ::Mat3N::Zero(3, 1);
    pair[1].positions = occ::Mat3N::Zero(3, 1);
    pair[1].positions(2, 0) = 3.0 / occ::units::BOHR_TO_ANGSTROM;
    const auto e = dx::Evaluator(model, pair).terms();
    CHECK(std::abs(e.ind) < 1e-6);
    CHECK(std::abs(e.es) < 1e-3);
  }
  SECTION("fluoride") {
    dx::Model model = dx::model0({model0_scf("1\nF-\nF 0 0 0\n", -1)});
    const auto &t = model.molecules[0];
    REQUIRE(t.induction->atom_charges.size() == 1);
    CHECK_THAT(t.induction->atom_charges[0], WithinAbs(-1.0, 1e-12));
    CHECK_THAT(t.es[0][0], WithinAbs(-1.0, 1e-12));
    // and through the model file
    const auto back = dx::read_model_json(dx::write_model_json(model));
    CHECK(back.molecules[0].induction->atom_charges ==
          t.induction->atom_charges);
  }
  SECTION("hydroxide") {
    std::vector<dx::Model0Atoms> atoms;
    dx::Model model = dx::model0(
        {model0_scf("2\nOH-\nO 0 0 0\nH 0 0 0.97\n", -1)}, {}, &atoms);
    const auto &t = model.molecules[0];
    const auto q = static_totals(t);
    REQUIRE(t.bonds.size() == 1);
    CHECK_THAT(q[0] + q[1], WithinAbs(-1.0, 1e-10));
    for (int a = 0; a < 2; ++a)
      CHECK_THAT(q[a], WithinAbs(atoms[0].q(a), 1e-10));
  }
}

// ---------------------------------------------------------------------------
// Linear molecules: a Diatomic frame takes its axes perpendicular to the bond
// from the lab, so only axial sets give energies independent of the lab
// orientation. A linear molecule turned about its own axis does not move, so
// the test is turning the whole cluster, which changes those lab-picked axes.
TEST_CASE("a CO2 cluster's energy does not depend on its orientation",
          "[desxff][frames]") {
  // klasp's CO2 model, whose sets are axial only to ~1e-3: reading it
  // averages them about the frame axes (written back, they differ from the
  // file's), so that what is read is axial
  auto model = dx::read_model(kData + "co2_model.json");
  {
    std::ifstream f(kData + "co2_model.json");
    const auto raw = nlohmann::json::parse(f);
    const auto back =
        nlohmann::json::parse(dx::write_model_json(model))["molecules"][0];
    double change = 0.0;
    for (const char *key : {"es", "ex"})
      for (int a = 0; a < 3; ++a)
        for (int k = 0; k < dx::kSetSize; ++k)
          change = std::max(
              change, std::abs(raw["molecules"][0][key][a][k].get<double>() -
                               back[key][a][k].get<double>()));
    CHECK(change > 1e-4);
  }
  CHECK(dx::symmetrise_free_frames(model.molecules[0]) < 1e-14);
  const auto frame = dx::read_extxyz(kData + "co2_crystal.extxyz").at(0);
  const auto cluster = dx::placed_molecules(model, frame); // no lattice
  const auto e0 = dx::Evaluator(model, cluster).terms();
  CHECK(std::abs(e0.ind) > 1e-6); // every term at work
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> angle(0.0, 2.0 * M_PI);
  for (int trial = 0; trial < 5; ++trial) {
    const occ::Mat3 Q = rotation_zyz(angle(rng), angle(rng), angle(rng));
    auto turned = cluster;
    for (auto &m : turned)
      m.positions = Q * m.positions;
    const auto e = dx::Evaluator(model, turned).terms();
    INFO("trial " << trial);
    CHECK_THAT(e.es, WithinRel(e0.es, 1e-11));
    CHECK_THAT(e.ex, WithinRel(e0.ex, 1e-11));
    CHECK_THAT(e.ds, WithinRel(e0.ds, 1e-11));
    CHECK_THAT(e.ind, WithinRel(e0.ind, 1e-9));
    CHECK_THAT(e.total(), WithinRel(e0.total(), 1e-11));
  }
  // and one molecule at a time, about its centre
  for (size_t k = 0; k < cluster.size(); ++k) {
    const occ::Mat3 Q = rotation_zyz(angle(rng), angle(rng), angle(rng));
    auto turned = cluster;
    auto &m = turned[k];
    const occ::Vec3 c = m.positions.rowwise().mean();
    m.positions = (Q * (m.positions.colwise() - c)).colwise() + c;
    // the same molecule turned again about its own axis lands on the same
    // atoms, whatever the lab axes its frames then pick
    const occ::Vec3 axis = (m.positions.col(1) - m.positions.col(0)).normalized();
    auto spun = turned;
    const occ::Mat3 S = Eigen::AngleAxisd(angle(rng), axis).toRotationMatrix();
    spun[k].positions = (S * (m.positions.colwise() - c)).colwise() + c;
    CHECK_THAT(dx::Evaluator(model, spun).terms().total(),
               WithinRel(dx::Evaluator(model, turned).terms().total(), 1e-11));
  }
}

// ---------------------------------------------------------------------------
// DES-XFF as a LatticeCalculator for occ::crystal::relax_crystal

TEST_CASE("the DES-XFF calculator's strain derivative is its energy's",
          "[desxff][relax]") {
  // acetic acid, with induction and DATM: every term's lattice dependence
  const auto model = dx::read_model(kData + "acetic_acid_model.json");
  const auto frame =
      dx::read_extxyz(kData + "acetic_acid_crystal.extxyz").at(0);
  dx::CrystalCalculator calc(model, dx::placed_molecules(model, frame));
  const auto s = calc.structure(*dx::cell(frame));
  const auto res = calc.compute(s.positions, s.lattice);
  CHECK_THAT((res.strain_derivative - res.strain_derivative.transpose())
                 .cwiseAbs()
                 .maxCoeff(),
             WithinAbs(0.0, 1e-7));
  const double h = 1e-5;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      occ::Mat3 F = occ::Mat3::Identity();
      F(i, j) += h;
      const double ep = calc.compute(F * s.positions, F * s.lattice).energy;
      F(i, j) -= 2 * h;
      const double em = calc.compute(F * s.positions, F * s.lattice).energy;
      INFO(i << j);
      CHECK_THAT(res.strain_derivative(i, j),
                 WithinAbs((ep - em) / (2 * h), 1e-7));
    }
}

TEST_CASE("DES-XFF relaxes under its crystal's symmetry",
          "[desxff][relax]") {
  // urea (P-42_1m, Z' = 1/4 on 2mm): the chain rule through the symmetry
  // operations and site symmetry, then a relaxation that keeps the space
  // group and matches the free one
  const auto model = dx::read_model(kData + "urea_model.json");
  occ::io::CifParser parser;
  const auto crystal = parser.parse_crystal_from_file(
      std::string(OCC_TEST_DATA_DIR) + "/crystal_relax/UREAXX.cif");
  REQUIRE(crystal.has_value());
  const auto cell = dx::unit_cell(model, *crystal);
  dx::CrystalCalculator calc(model, cell.molecules);
  const auto s = calc.structure(cell.lattice, crystal->symmetry_operations());

  occ::crystal::SymmetricCoordinates q(s, occ::crystal::RelaxMode::Rigid,
                                       true);
  REQUIRE(q.size() == 1 + 0 + 2);
  occ::Vec x(3);
  x << 0.05, -0.1, 0.2;
  occ::Mat3N r;
  occ::Mat3 L;
  q.structure(x, r, L);
  const occ::Vec g = q.gradient(x, calc.compute(r, L));
  const double h = 1e-4;
  for (int i = 0; i < x.size(); ++i) {
    occ::Vec xp = x, xm = x;
    xp(i) += h;
    xm(i) -= h;
    q.structure(xp, r, L);
    const double ep = calc.compute(r, L).energy;
    q.structure(xm, r, L);
    const double em = calc.compute(r, L).energy;
    CHECK_THAT(g(i), WithinAbs((ep - em) / (2 * h), 1e-8));
  }

  occ::crystal::CrystalRelaxSettings settings;
  settings.gradient_tolerance = 1e-6;
  const auto sym = occ::crystal::relax_crystal(calc, s, settings);
  REQUIRE(sym.converged);
  double deviation = 1.0;
  occ::crystal::symmetrised_crystal(*crystal, sym.positions, sym.lattice,
                                    &deviation);
  CHECK(deviation < 1e-8);

  settings.use_symmetry = false;
  auto moved = s;
  moved.positions = sym.positions;
  moved.lattice = sym.lattice;
  const auto free = occ::crystal::relax_crystal(calc, moved, settings);
  REQUIRE(free.converged);
  CHECK_THAT(free.enthalpy, WithinAbs(sym.enthalpy, 1e-7));
}
