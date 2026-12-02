#include <Eigen/LU>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>
#include <fmt/ostream.h>
#include <iostream>
#include <occ/core/bondgraph.h>
#include <occ/core/format_matrix.h>
#include <occ/core/molecular_symmetry.h>
#include <occ/core/point_group.h>
#include <occ/core/timings.h>
#include <occ/core/units.h>
#include <occ/core/util.h>
#include <occ/crystal/crystal.h>
#include <occ/crystal/dimer_mapping_table.h>
#include <occ/crystal/muldin.h>
#include <occ/crystal/powder.h>
#include <occ/crystal/spacegroup.h>
#include <occ/crystal/standard_bonds.h>
#include <occ/crystal/subgroup.h>
#include <occ/crystal/surface.h>
#include <occ/crystal/symmetryoperation.h>
#include <occ/io/cifwriter.h>

using occ::format_matrix;
using occ::IVec3;
using occ::Mat3;
using occ::Mat3N;
using occ::MatN3;
using occ::Vec3;
using occ::core::Molecule;
using occ::crystal::AsymmetricUnit;
using occ::crystal::Crystal;
using occ::crystal::HKL;
using occ::crystal::SpaceGroup;
using occ::crystal::Surface;
using occ::crystal::SymmetryOperation;
using occ::crystal::UnitCell;
using occ::units::radians;
using occ::util::all_close;

// Crystal

auto ice_ii_asym() {
  const std::vector<std::string> labels = {
      "O1",  "H1",  "H2",  "O2",  "H3",  "H4",  "O3",  "H5",  "H6",
      "O4",  "H7",  "H8",  "O5",  "H9",  "H10", "O6",  "H11", "H12",
      "O7",  "H13", "H14", "O8",  "H15", "H16", "O9",  "H17", "H18",
      "O10", "H19", "H20", "O11", "H21", "H22", "O12", "H23", "H24",
  };

  occ::IVec nums(labels.size());
  occ::Mat positions(labels.size(), 3);
  for (size_t i = 0; i < labels.size(); i++) {
    nums(i) = occ::core::Element(labels[i]).atomic_number();
  }

  positions << 0.273328954083, 0.026479033257, 0.855073668062, 0.152000330304,
      0.043488909374, 0.793595454907, 0.420775085827, 0.191165194485,
      0.996362203192, 0.144924657237, 0.726669877048, 0.973520141937,
      0.206402797363, 0.847998481439, 0.956510183901, 0.003636687868,
      0.579223433079, 0.808833958746, 0.026477491142, 0.855072949204,
      0.273328854276, 0.043487719387, 0.793594459529, 0.152000553858,
      0.191163388489, 0.996362120061, 0.420774953988, 0.726670757782,
      0.973520932681, 0.144926297633, 0.847999275418, 0.956510882297,
      0.206404294889, 0.579224602173, 0.808834869258, 0.003637530197,
      0.855073412561, 0.273329597478, 0.026478702027, 0.793594909621,
      0.152000771295, 0.043488316376, 0.996362312075, 0.420775512814,
      0.191164826329, 0.973520717390, 0.144925628579, 0.726671054509,
      0.956510600982, 0.206403626100, 0.847999547813, 0.808834607385,
      0.003637609551, 0.579224562315, 0.477029330652, 0.749805220756,
      0.331717174202, 0.402360172390, 0.720795433576, 0.401054786853,
      0.368036378343, 0.742284933413, 0.207434128329, 0.668282055550,
      0.522969467265, 0.250193622013, 0.598945169999, 0.597639203188,
      0.279204514235, 0.792565160978, 0.631962548905, 0.257714022497,
      0.749805496250, 0.331717033025, 0.477029827575, 0.720795009402,
      0.401054437437, 0.402360618546, 0.742284706875, 0.207433751728,
      0.368036342085, 0.522969071341, 0.250193392512, 0.668282780114,
      0.597638176364, 0.279203622225, 0.598945231951, 0.631962932785,
      0.257715003205, 0.792566578018, 0.331715381178, 0.477028907327,
      0.749804544234, 0.401053887354, 0.402360576463, 0.720795552111,
      0.207432480540, 0.368035542438, 0.742284142147, 0.250193225247,
      0.668282913065, 0.522970147212, 0.279203658434, 0.598945325854,
      0.597639149965, 0.257715011998, 0.792566781760, 0.631964289620;

  return AsymmetricUnit(positions.transpose(), nums, labels);
}

auto acetic_asym() {

  const std::vector<std::string> labels = {"C1", "C2", "H1", "H2",
                                           "H3", "H4", "O1", "O2"};
  occ::IVec nums(labels.size());
  occ::Mat positions(labels.size(), 3);
  for (size_t i = 0; i < labels.size(); i++) {
    nums(i) = occ::core::Element(labels[i]).atomic_number();
  }
  positions << 0.16510, 0.28580, 0.17090, 0.08940, 0.37620, 0.34810, 0.18200,
      0.05100, -0.11600, 0.12800, 0.51000, 0.49100, 0.03300, 0.54000, 0.27900,
      0.05300, 0.16800, 0.42100, 0.12870, 0.10750, 0.00000, 0.25290, 0.37030,
      0.17690;
  return AsymmetricUnit(positions.transpose(), nums, labels);
}

void print_asymmetric_unit(const AsymmetricUnit &asym) {
  for (size_t i = 0; i < asym.size(); i++) {
    fmt::print("{:<6s} {:>3d}   {:.6f} {:.6f} {:.6f}\n", asym.labels[i],
               asym.atomic_numbers(i), asym.positions(0, i),
               asym.positions(1, i), asym.positions(2, i));
  }
}

TEST_CASE("AsymmetricUnit constructor", "[crystal]") {

  AsymmetricUnit asym = ice_ii_asym();
  print_asymmetric_unit(asym);
  REQUIRE(asym.labels.size() == 36);
  std::vector<std::string> old_labels = asym.labels;
  asym.generate_default_labels();
  print_asymmetric_unit(asym);
  REQUIRE(old_labels == asym.labels);
}

TEST_CASE("UnitCell constructor", "[crystal]") {
  UnitCell ice = occ::crystal::rhombohedral_cell(7.78, radians(113.1));
  REQUIRE(ice.a() == Catch::Approx(7.78));
}

TEST_CASE("Symmetry unique and unit cell molecules (ice-II crystal)",
          "[crystal]") {
  AsymmetricUnit asym = ice_ii_asym();
  SpaceGroup sg(1);
  UnitCell cell = occ::crystal::rhombohedral_cell(7.78, radians(113.1));
  Crystal ice_ii(asym, sg, cell);
  REQUIRE(ice_ii.symmetry_operations().size() == 1);
  fmt::print("Unit cell molecules:\n");
  for (const auto &mol : ice_ii.unit_cell_molecules()) {
    fmt::print("{}\n", mol.name());
  }
  REQUIRE(ice_ii.symmetry_unique_molecules().size() == 12);
  fmt::print("Asymmetric unit molecules:\n");
  for (const auto &mol : ice_ii.symmetry_unique_molecules()) {
    fmt::print("{}\n", mol.name());
  }
}

SymmetryOperation dimer_symop(const occ::core::Dimer &dimer,
                              const Crystal &crystal) {
  const auto &a = dimer.a();
  const auto &b = dimer.b();

  int sa_int = a.asymmetric_unit_symop()(0);
  int sb_int = b.asymmetric_unit_symop()(0);

  SymmetryOperation symop_a(sa_int);
  SymmetryOperation symop_b(sb_int);

  auto symop_ab = symop_b * symop_a.inverted();
  occ::Vec3 c_a =
      symop_ab(crystal.to_fractional(a.positions())).rowwise().mean();
  occ::Vec3 v_ab = crystal.to_fractional(b.centroid()) - c_a;

  symop_ab = symop_ab.translated(v_ab);
  return symop_ab;
}

TEST_CASE("Symmetry unique and unit cell molecules (acetic acid crystal)",
          "[crystal]") {
  AsymmetricUnit asym = acetic_asym();
  SpaceGroup sg(33);
  UnitCell cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);

  Crystal acetic(asym, sg, cell);
  REQUIRE(acetic.unit_cell_molecules().size() == 4);
  fmt::print("Unit cell molecules:\n");
  for (const auto &mol : acetic.unit_cell_molecules()) {
    fmt::print("{}\n", mol.name());
  }
  REQUIRE(acetic.symmetry_unique_molecules().size() == 1);
  fmt::print("Asymmetric unit molecules:\n");
  for (const auto &mol : acetic.symmetry_unique_molecules()) {
    fmt::print("{}\n", mol.name());
  }

  auto crystal_dimers = acetic.symmetry_unique_dimers(3.8);
  const auto &dimers = crystal_dimers.unique_dimers;
  REQUIRE(dimers.size() == 7);
  fmt::print("Dimers\n");
  for (const auto &dimer : dimers) {
    auto s_ab = dimer_symop(dimer, acetic);
    fmt::print("R = {:.3f}, symop = {}\n", dimer.nearest_distance(),
               s_ab.to_string());
  }

  const auto &mol_neighbors = crystal_dimers.molecule_neighbors;
  for (size_t i = 0; i < mol_neighbors.size(); i++) {
    const auto &n = mol_neighbors[i];
    fmt::print("Neighbors for molecule {}\n", i);
    for (const auto &[dimer, unique_index] : n) {
      auto s_ab = dimer_symop(dimer, acetic);
      fmt::print("R = {:.3f}, symop = {}, unique_idx = {}\n",
                 dimer.nearest_distance(), s_ab.to_string(), unique_index);
    }
  }
}

TEST_CASE("Supercell construction (acetic acid crystal)", "[crystal]") {
  AsymmetricUnit asym = acetic_asym();
  SpaceGroup sg(33);
  UnitCell cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);

  Crystal acetic(asym, sg, cell);
  REQUIRE(acetic.unit_cell_molecules().size() == 4);
  fmt::print("Unit cell molecules:\n");
  for (const auto &mol : acetic.unit_cell_molecules()) {
    fmt::print("{}\n", mol.name());
  }
  Crystal acetic_p1 = Crystal::create_primitive_supercell(acetic, {1, 1, 1});
  REQUIRE(acetic.unit_cell_molecules().size() ==
          acetic_p1.symmetry_unique_molecules().size());
  fmt::print("Unique P1 molecules:\n");
  for (const auto &mol : acetic_p1.symmetry_unique_molecules()) {
    fmt::print("{}\n", mol.name());
  }
}

// SpaceGroup

TEST_CASE("SpaceGroup constructor", "[space_group]") {
  SpaceGroup sg14c = SpaceGroup("P21/c");
  REQUIRE(sg14c.number() == 14);
  SpaceGroup sg14a = SpaceGroup("P21/a");
  REQUIRE(sg14a.number() == 14);
  REQUIRE(sg14a.symmetry_operations().size() == 4);
}

TEST_CASE("Spacegroup symmetry operations are correct (P21/c)",
          "[space_group]") {
  MatN3 coords(8, 3);
  coords << 1.650999999999999968e-01, 2.857999999999999985e-01,
      1.708999999999999964e-01, 8.939999999999999336e-02,
      3.761999999999999789e-01, 3.481000000000000205e-01,
      1.819999999999999951e-01, 5.099999999999999672e-02,
      -1.160000000000000059e-01, 1.280000000000000027e-01,
      5.100000000000000089e-01, 4.909999999999999920e-01,
      3.300000000000000155e-02, 5.400000000000000355e-01,
      2.790000000000000258e-01, 5.299999999999999850e-02,
      1.680000000000000104e-01, 4.209999999999999853e-01,
      1.287000000000000088e-01, 1.074999999999999983e-01,
      0.000000000000000000e+00, 2.529000000000000137e-01,
      3.703000000000000180e-01, 1.769000000000000017e-01;

  REQUIRE(coords(0, 2) == 1.708999999999999964e-01);

  MatN3 coords_expected(32, 3);
  coords_expected << 1.650999999999999968e-01, 2.857999999999999985e-01,
      1.708999999999999964e-01, 8.939999999999999336e-02,
      3.761999999999999789e-01, 3.481000000000000205e-01,
      1.819999999999999951e-01, 5.099999999999999672e-02,
      -1.160000000000000059e-01, 1.280000000000000027e-01,
      5.100000000000000089e-01, 4.909999999999999920e-01,
      3.300000000000000155e-02, 5.400000000000000355e-01,
      2.790000000000000258e-01, 5.299999999999999850e-02,
      1.680000000000000104e-01, 4.209999999999999853e-01,
      1.287000000000000088e-01, 1.074999999999999983e-01,
      0.000000000000000000e+00, 2.529000000000000137e-01,
      3.703000000000000180e-01, 1.769000000000000017e-01,
      -1.650999999999999968e-01, 7.858000000000000540e-01,
      3.291000000000000036e-01, -8.939999999999999336e-02,
      8.761999999999999789e-01, 1.518999999999999795e-01,
      -1.819999999999999951e-01, 5.510000000000000453e-01,
      6.159999999999999920e-01, -1.280000000000000027e-01,
      1.010000000000000009e+00, 9.000000000000007994e-03,
      -3.300000000000000155e-02, 1.040000000000000036e+00,
      2.209999999999999742e-01, -5.299999999999999850e-02,
      6.680000000000000382e-01, 7.900000000000001465e-02,
      -1.287000000000000088e-01, 6.075000000000000400e-01,
      5.000000000000000000e-01, -2.529000000000000137e-01,
      8.703000000000000735e-01, 3.230999999999999983e-01,
      -1.650999999999999968e-01, -2.857999999999999985e-01,
      -1.708999999999999964e-01, -8.939999999999999336e-02,
      -3.761999999999999789e-01, -3.481000000000000205e-01,
      -1.819999999999999951e-01, -5.099999999999999672e-02,
      1.160000000000000059e-01, -1.280000000000000027e-01,
      -5.100000000000000089e-01, -4.909999999999999920e-01,
      -3.300000000000000155e-02, -5.400000000000000355e-01,
      -2.790000000000000258e-01, -5.299999999999999850e-02,
      -1.680000000000000104e-01, -4.209999999999999853e-01,
      -1.287000000000000088e-01, -1.074999999999999983e-01,
      0.000000000000000000e+00, -2.529000000000000137e-01,
      -3.703000000000000180e-01, -1.769000000000000017e-01,
      1.650999999999999968e-01, 2.142000000000000015e-01,
      6.709000000000000519e-01, 8.939999999999999336e-02,
      1.238000000000000211e-01, 8.481000000000000760e-01,
      1.819999999999999951e-01, 4.490000000000000102e-01,
      3.840000000000000080e-01, 1.280000000000000027e-01,
      -1.000000000000000888e-02, 9.909999999999999920e-01,
      3.300000000000000155e-02, -4.000000000000003553e-02,
      7.790000000000000258e-01, 5.299999999999999850e-02,
      3.319999999999999618e-01, 9.210000000000000409e-01,
      1.287000000000000088e-01, 3.925000000000000155e-01,
      5.000000000000000000e-01, 2.529000000000000137e-01,
      1.296999999999999820e-01, 6.769000000000000572e-01;

  SpaceGroup sg14("P21/c");
  Mat3N asym(coords.transpose());
  auto [symops, expanded] = sg14.apply_all_symmetry_operations(asym);
  std::cout << "Value - expected\n" << expanded.transpose() - coords_expected;
  REQUIRE(all_close(expanded.transpose(), coords_expected, 1e-3, 1e-3));
}

// Surface

auto acetic_acid_crystal() {
  const std::vector<std::string> labels = {"C1", "C2", "H1", "H2",
                                           "H3", "H4", "O1", "O2"};
  occ::IVec nums(labels.size());
  occ::Mat positions(labels.size(), 3);
  for (size_t i = 0; i < labels.size(); i++) {
    nums(i) = occ::core::Element(labels[i]).atomic_number();
  }
  positions << 0.16510, 0.28580, 0.17090, 0.08940, 0.37620, 0.34810, 0.18200,
      0.05100, -0.11600, 0.12800, 0.51000, 0.49100, 0.03300, 0.54000, 0.27900,
      0.05300, 0.16800, 0.42100, 0.12870, 0.10750, 0.00000, 0.25290, 0.37030,
      0.17690;
  AsymmetricUnit asym = AsymmetricUnit(positions.transpose(), nums, labels);
  SpaceGroup sg(33);
  UnitCell cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);
  return Crystal(asym, sg, cell);
}

// A minimal P6_3/mmc crystal: only the cell and space group matter for the
// hkl-symmetry tests below.
auto hexagonal_p63mmc_crystal() {
  const std::vector<std::string> labels = {"Mg1"};
  occ::IVec nums(1);
  nums(0) = occ::core::Element("Mg").atomic_number();
  occ::Mat positions(1, 3);
  positions << 0.3333333333, 0.6666666667, 0.25;
  AsymmetricUnit asym = AsymmetricUnit(positions.transpose(), nums, labels);
  SpaceGroup sg(194);
  UnitCell cell = occ::crystal::hexagonal_cell(3.21, 5.21);
  return Crystal(asym, sg, cell);
}

TEST_CASE("Systematic absences use the transposed rotation",
          "[crystal][surface][absence]") {
  // Miller indices are covariant: F(h) = exp(2*pi*i h.t) F(R^T h), so an
  // absence requires R^T h == h, not R h == h. The two differ in the 14
  // trigonal/hexagonal groups with c-glides.
  //
  // P6_3/mmc conditions (ITA no. 194): 000l: l = 2n, and hhl: l = 2n.
  Crystal c = hexagonal_p63mmc_crystal();

  // genuinely absent
  REQUIRE(Surface::check_systematic_absence(c, HKL{0, 0, 1})); // 6_3 screw
  REQUIRE(Surface::check_systematic_absence(c, HKL{1, 1, 1})); // c-glide, hhl

  // genuinely present -- (1,0,1) is h0l, which carries no condition.
  // The old R*h test wrongly reported this one as absent.
  REQUIRE_FALSE(Surface::check_systematic_absence(c, HKL{1, 0, 1}));

  // controls, unaffected by the fix
  REQUIRE_FALSE(Surface::check_systematic_absence(c, HKL{0, 0, 2}));
  REQUIRE_FALSE(Surface::check_systematic_absence(c, HKL{1, 0, 2}));
  REQUIRE_FALSE(Surface::check_systematic_absence(c, HKL{1, -1, 1}));
}

TEST_CASE("Face equivalence uses the transposed rotation",
          "[crystal][surface][absence]") {
  // A face (hkl) maps to (R^T)^-1 h, so its orbit is taken under {R^T}.
  // In a hexagonal basis {R} and {R^T} generate different orbits.
  Crystal c = hexagonal_p63mmc_crystal();

  // The first-order prism {10-10}: (100) (010) (-110) and their negatives.
  REQUIRE(Surface::faces_are_equivalent(c, HKL{1, 0, 0}, HKL{0, 1, 0}));
  REQUIRE(Surface::faces_are_equivalent(c, HKL{1, 0, 0}, HKL{-1, 1, 0}));

  // The second-order prism {11-20}: (110) (-1-10) (2-10) ...
  REQUIRE(Surface::faces_are_equivalent(c, HKL{1, 1, 0}, HKL{-1, -1, 0}));
  REQUIRE(Surface::faces_are_equivalent(c, HKL{1, 1, 0}, HKL{2, -1, 0}));

  // These are two *distinct* forms. The old R*h test conflated them, and
  // also missed (-1,1,0) as a member of {10-10}.
  REQUIRE_FALSE(Surface::faces_are_equivalent(c, HKL{1, 0, 0}, HKL{1, 1, 0}));

  // basal vs prism faces are not equivalent
  REQUIRE_FALSE(Surface::faces_are_equivalent(c, HKL{0, 0, 1}, HKL{1, 0, 0}));
}

TEST_CASE("d_spacing is the reciprocal of HKL::d", "[crystal][powder]") {
  // HKL::d(reciprocal()) returns |G| = 1/d, not d. Guard the helper that
  // exists to stop callers tripping over that.
  Crystal c = acetic_acid_crystal();
  const auto &uc = c.unit_cell();
  for (HKL hkl : {HKL{1, 0, 0}, HKL{0, 1, 1}, HKL{2, 0, 1}, HKL{3, 2, 1}}) {
    double d = occ::crystal::d_spacing(hkl, uc);
    REQUIRE(d == Catch::Approx(1.0 / hkl.d(uc.reciprocal())));
  }
  // a = 13.31 => d(100) = 13.31 for an orthorhombic cell
  REQUIRE(occ::crystal::d_spacing(HKL{1, 0, 0}, uc) == Catch::Approx(13.31));
  REQUIRE(occ::crystal::d_spacing(HKL{0, 1, 0}, uc) == Catch::Approx(4.10));
}

TEST_CASE("Structure factor of a single atom is its form factor",
          "[crystal][powder]") {
  // One carbon at the origin in P1: F(hkl) = f_C(s) for every reflection.
  occ::IVec nums(1);
  nums(0) = 6;
  occ::Mat3N pos(3, 1);
  pos << 0.0, 0.0, 0.0;
  Crystal c(AsymmetricUnit(pos, nums, {"C1"}), SpaceGroup(1),
            occ::crystal::cubic_cell(5.0));

  std::vector<occ::crystal::PowderPeak> refl;
  for (HKL hkl : {HKL{1, 0, 0}, HKL{1, 1, 0}, HKL{1, 1, 1}, HKL{2, 0, 0}}) {
    occ::crystal::PowderPeak p;
    p.hkl = hkl;
    p.d = occ::crystal::d_spacing(hkl, c.unit_cell());
    refl.push_back(p);
  }
  auto f = occ::crystal::structure_factors(c, refl);

  // IT92 coefficients for carbon: f(s) = sum a_i exp(-b_i s^2) + c
  const std::array<double, 4> a{2.31, 1.02, 1.5886, 0.865};
  const std::array<double, 4> b{20.8439, 10.2075, 0.5687, 51.6512};
  const double cc = 0.2156;
  for (size_t i = 0; i < refl.size(); i++) {
    const double stol2 = 1.0 / (4 * refl[i].d * refl[i].d);
    double expected = cc;
    for (int j = 0; j < 4; j++)
      expected += a[j] * std::exp(-b[j] * stol2);
    REQUIRE(std::abs(f(i)) == Catch::Approx(expected).epsilon(1e-9));
  }
}

TEST_CASE("Systematically absent reflections have zero structure factor",
          "[crystal][powder]") {
  // Acetic acid is Pna2_1 (no. 33): h00: h = 2n, 0k0: k = 2n, 00l: l = 2n,
  // h0l: h = 2n, 0kl: k + l = 2n.
  Crystal c = acetic_acid_crystal();
  const auto &uc = c.unit_cell();

  auto f_squared = [&](HKL hkl) {
    std::vector<occ::crystal::PowderPeak> refl(1);
    refl[0].hkl = hkl;
    refl[0].d = occ::crystal::d_spacing(hkl, uc);
    return std::norm(occ::crystal::structure_factors(c, refl)(0));
  };

  // absent
  for (HKL hkl : {HKL{1, 0, 0}, HKL{0, 1, 0}, HKL{0, 0, 1}, HKL{1, 0, 1},
                  HKL{0, 1, 2}}) {
    REQUIRE(Surface::check_systematic_absence(c, hkl));
    REQUIRE(f_squared(hkl) < 1e-16);
  }
  // present, and genuinely non-zero
  for (HKL hkl : {HKL{2, 0, 0}, HKL{0, 1, 1}, HKL{2, 0, 1}}) {
    REQUIRE_FALSE(Surface::check_systematic_absence(c, hkl));
    REQUIRE(f_squared(hkl) > 1.0);
  }
}

TEST_CASE("Powder pattern of acetic acid", "[crystal][powder]") {
  // Cross-validated against chmpy (itself validated against PLATON). With the
  // same form factors the two agree to all printed digits; occ uses the
  // International Tables (IT92) coefficients, chmpy uses Waasmaier-Kirfel.
  Crystal c = acetic_acid_crystal();
  REQUIRE(c.asymmetric_unit().adps.isZero()); // no ADPs: Debye-Waller is inert
  occ::crystal::PowderPatternSettings settings; // Cu K-alpha, 5-50 degrees
  auto pattern = occ::crystal::compute_powder_pattern(c, settings);

  REQUIRE(pattern.wavelength() ==
          Catch::Approx(occ::crystal::xray_wavelength::Cu_Ka1));
  // 33, not 49: systematically absent reflections are no longer listed as peaks
  REQUIRE(pattern.size() == 33);
  for (const auto &peak : pattern.peaks()) {
    REQUIRE_FALSE(Surface::check_systematic_absence(c, peak.hkl));
    REQUIRE(peak.f_squared > 0.0);
  }

  // peaks come back sorted by increasing 2*theta
  for (size_t i = 1; i < pattern.size(); i++)
    REQUIRE(pattern.peaks()[i].two_theta >=
            pattern.peaks()[i - 1].two_theta);

  auto norm = pattern.normalized_intensities();
  // strongest reflection is (201)
  Eigen::Index strongest;
  norm.maxCoeff(&strongest);
  const auto &top = pattern.peaks()[strongest];
  REQUIRE(top.hkl == HKL{2, 0, 1});
  REQUIRE(top.d == Catch::Approx(4.3509).margin(1e-4));
  REQUIRE(top.two_theta == Catch::Approx(20.3951).margin(1e-4));
  REQUIRE(top.multiplicity == 4);
  REQUIRE(norm(strongest) == Catch::Approx(100.0));

  // a few more reference peaks: (hkl, d, 2theta, multiplicity, I/I_max)
  struct Ref {
    HKL hkl;
    double d, two_theta;
    int multiplicity;
    double intensity;
  };
  const std::vector<Ref> refs{
      {{0, 1, 1}, 3.3383, 26.6822, 4, 97.776},
      {{2, 1, 0}, 3.4907, 25.4969, 4, 89.425},
      {{2, 0, 0}, 6.6550, 13.2935, 2, 75.157},
      {{1, 1, 1}, 3.2380, 27.5247, 8, 65.267},
      {{2, 1, 1}, 2.9839, 29.9208, 8, 41.070},
  };
  for (const auto &ref : refs) {
    auto it = std::find_if(pattern.peaks().begin(), pattern.peaks().end(),
                           [&](const occ::crystal::PowderPeak &p) {
                             return p.hkl == ref.hkl;
                           });
    REQUIRE(it != pattern.peaks().end());
    const size_t i = std::distance(pattern.peaks().begin(), it);
    REQUIRE(it->d == Catch::Approx(ref.d).margin(1e-4));
    REQUIRE(it->two_theta == Catch::Approx(ref.two_theta).margin(1e-4));
    REQUIRE(it->multiplicity == ref.multiplicity);
    REQUIRE(norm(i) == Catch::Approx(ref.intensity).margin(1e-3));
  }
}

TEST_CASE("Powder profile conserves intensity", "[crystal][powder]") {
  Crystal c = acetic_acid_crystal();
  auto pattern = occ::crystal::compute_powder_pattern(c, {});

  double total = 0.0;
  for (const auto &p : pattern.peaks())
    total += p.intensity;

  // an unbroadened histogram is just a rebinning: it must preserve the sum
  auto [x_raw, y_raw] = pattern.profile(5.0, 50.0, 4500, 0.0);
  REQUIRE(y_raw.sum() == Catch::Approx(total));

  // Gaussian broadening is normalized, so it also preserves the sum (up to
  // the small leakage past the ends of the grid)
  auto [x, y] = pattern.profile(5.0, 50.0, 4500, 0.1);
  REQUIRE(x.size() == 4500);
  REQUIRE(y.sum() == Catch::Approx(total).epsilon(1e-3));
  REQUIRE(y.maxCoeff() > 0.0);
}

TEST_CASE("Crystal Surface construction", "[crystal][surface]") {
  Crystal a = acetic_acid_crystal();
  HKL m010{0, 1, 0};
  Surface surf010(m010, a);
  surf010.print();
  REQUIRE(surf010.depth_vector().norm() == Catch::Approx(surf010.depth()));
  REQUIRE(surf010.area() == Catch::Approx(76.5325));
  HKL m011{0, 1, 1};
  Surface surf011(m011, a);
  surf011.print();
  REQUIRE(surf011.depth_vector().norm() == Catch::Approx(surf011.depth()));
  REQUIRE(surf011.area() == Catch::Approx(93.9958));
  HKL m321{3, 2, 1};
  Surface surf321(m321, a);
  surf321.print();
  REQUIRE(surf321.depth_vector().norm() == Catch::Approx(surf321.depth()));
  REQUIRE(surf321.area() == Catch::Approx(177.2256));
}

TEST_CASE("Facet normal is the reciprocal lattice vector", "[crystal][surface]") {
  // Guards the convention used by write_wulff and the morphology driver:
  // the cartesian normal of plane (hkl) is reciprocal() * hkl. Checked
  // against Surface::normal_vector, which builds the normal geometrically
  // from in-plane lattice vectors.
  Crystal a = acetic_acid_crystal();
  const occ::Mat3 recip = a.unit_cell().reciprocal();
  for (HKL hkl : {HKL{0, 1, 1}, HKL{1, 1, 0}, HKL{3, 2, 1}, HKL{1, 0, 2}}) {
    occ::Vec3 g = (recip * occ::Vec3(hkl.h, hkl.k, hkl.l)).normalized();
    occ::Vec3 n = Surface(hkl, a).normal_vector();
    REQUIRE(std::abs(g.dot(n)) == Catch::Approx(1.0));
  }
}

TEST_CASE("Crystal surface generation (dhkl order)", "[crystal][surface]") {
  Crystal a = acetic_acid_crystal();
  occ::timing::StopWatch sw;
  sw.start();
  occ::crystal::CrystalSurfaceGenerationParameters params;
  params.d_min = 0.1;
  params.unique = false;
  auto surfaces = occ::crystal::generate_surfaces(a, params);
  sw.stop();
  size_t n = 0;
  fmt::print("Top 10 surfaces\n");
  for (const auto &surf : surfaces) {
    surf.print();
    fmt::print("Absent: {}\n",
               Surface::check_systematic_absence(a, surf.hkl()));
    n++;
    if (n > 10)
      break;
  }
  fmt::print("Generation took {} s\n", sw.read());
}

TEST_CASE("Crystal surface molecules", "[crystal][surface]") {
  Crystal a = acetic_acid_crystal();
  HKL m011{0, 1, 1};
  Surface surf011(m011, a);
  surf011.print();
  auto mols = a.unit_cell_molecules();
  auto translations = surf011.find_molecule_cell_translations(mols, -10.0);
  auto dimers = a.unit_cell_dimers(12.0);
  auto counts = surf011.count_crystal_dimers_cut_by_surface(dimers);
  for (int i = 0; i < counts.above.size(); i++) {
    const auto &neighbor_counts = counts.above[i];
    for (int j = 0; j < neighbor_counts.size(); j++) {
      if (neighbor_counts[j] > 0) {
        fmt::print("{} {}: {}\n", i, j, neighbor_counts[j]);
      }
    }
  }
}

// SymmetryOperation

TEST_CASE("SymmetryOperation constructor", "[symmetry_operation]") {
  REQUIRE(SymmetryOperation("x,y,z").is_identity());
  REQUIRE(SymmetryOperation(16484).is_identity());
}

TEST_CASE("SymmetryOperation Seitz matrix", "[symmetry_operation]") {
  auto id = SymmetryOperation(16484);
  REQUIRE(all_close(id.seitz(), Eigen::Matrix4d::Identity()));
  REQUIRE(all_close(id.rotation(), id.inverted().rotation()));
}

TEST_CASE("MULDIN 3d", "[transformations]") {
  occ::Vec3 hkl(1.0, 1.0, 0.0);
  occ::Mat3 result = occ::crystal::muldin(hkl);
  fmt::print("hkl\n{}\n", format_matrix(hkl));
  fmt::print("Result\n{}\n", format_matrix(result));
  {
    occ::Vec3 inp(1.0, 1.0, 0.0);
    occ::Mat3 result;
    result << 0, 1, 1, 0, 0, 1, 1, 0, 0;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(1.0, 0.0, 0.0);
    occ::Mat3 result;
    result << 0, 0, 1, 1, 0, 0, 0, 1, 0;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(0.0, 0.0, 1.0);
    occ::Mat3 result;
    result << 1, 0, 0, 0, 1, 0, 0, 0, 1;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {

    occ::Vec3 inp(-5.0, -1.0, 1.0);
    occ::Mat3 result;
    result << -1, 0, -5, 0, -1, -1, 0, 0, 1;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(2.0, 0.0, -3.0);
    occ::Mat3 result;
    result << 0, 1, 2, 1, 0, 0, 0, -1, -3;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(1.0, 1.0, -1.0);
    occ::Mat3 result;
    result << 0, 1, 1, 1, 0, 1, 0, 0, -1;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(-3.0, -2.0, 0.0);
    occ::Mat3 result;
    result << 0, -2, -3, 0, -1, -2, 1, 0, 0;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(0.0, -1.0, -3.0);
    occ::Mat3 result;
    result << 1, 0, 0, 0, -1, -1, 0, -2, -3;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(-1.0, -2.0, 0.0);
    occ::Mat3 result;
    result << 0, -1, -1, 0, -1, -2, 1, 0, 0;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(-3.0, -4.0, -3.0);
    occ::Mat3 result;
    result << -2, -1, -3, -3, 0, -4, -2, 0, -3;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(1.0, -5.0, -2.0);
    occ::Mat3 result;
    result << 1, 0, 1, -1, -1, -5, -1, 0, -2;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(-5.0, 0.0, 3.0);
    occ::Mat3 result;
    result << 0, -2, -5, 1, 0, 0, 0, 1, 3;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
  {
    occ::Vec3 inp(-1.0, 4.0, -5.0);
    occ::Mat3 result;
    result << -1, -1, -1, 3, 4, 4, -3, -4, -5;
    REQUIRE(all_close(result, occ::crystal::muldin(inp)));
  }
}

TEST_CASE("MULDIN surface transform", "[transformations]") {
  occ::Mat3N hkl_examples(3, 10);
  hkl_examples << 1, 0, 0, 2, 3, 4, 5, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0,
      0, 1, 0, 1, 3, 2, 0, 1, 1;

  occ::crystal::UnitCell cell(12.93, 12.3, 16.1, occ::units::radians(90),
                              occ::units::radians(115.9),
                              occ::units::radians(90));

  double volume = cell.volume();
  occ::Vec3 zeros(0, 0, 0);

  for (int i = 0; i < hkl_examples.cols(); i++) {
    occ::Mat3 S = occ::crystal::muldin(hkl_examples.col(i));
    occ::Mat3 transform = S.inverse().transpose();
    occ::Mat3 D = cell.direct() * transform;
    occ::Vec3 normal_vector =
        (cell.reciprocal() * hkl_examples.col(i)).normalized();
    occ::Vec3 dps = normal_vector.transpose() * D;
    REQUIRE_THAT(dps(0), Catch::Matchers::WithinAbs(0.0, 1e-12));
    REQUIRE_THAT(dps(1), Catch::Matchers::WithinAbs(0.0, 1e-12));
    REQUIRE_THAT(D.determinant(), Catch::Matchers::WithinAbs(volume, 1e-6));
  }
}

TEST_CASE("SymmetryOperation ADP rotation", "[crystal][symmetry]") {
  using occ::Vec6;

  SECTION("Identity operation") {
    SymmetryOperation identity("x,y,z");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 rotated_adp = identity.rotate_adp(adp);
    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(adp)));
    REQUIRE(rotated_adp.isApprox(adp));
  }

  SECTION("90-degree rotation around z-axis") {
    SymmetryOperation rot_z("-y,x,z");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 expected_adp(2.0, 1.0, 3.0, -0.1, -0.3, 0.2);
    Vec6 rotated_adp = rot_z.rotate_adp(adp);
    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(expected_adp)));
    REQUIRE(rotated_adp.isApprox(expected_adp, 1e-10));
  }

  SECTION("Inversion") {
    SymmetryOperation inversion("-x,-y,-z");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 rotated_adp = inversion.rotate_adp(adp);

    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(adp)));
    REQUIRE(rotated_adp.isApprox(adp));
  }

  SECTION("Mirror plane perpendicular to x-axis") {
    SymmetryOperation mirror_x("-x,y,z");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 expected_adp(1.0, 2.0, 3.0, -0.1, -0.2, 0.3);
    Vec6 rotated_adp = mirror_x.rotate_adp(adp);

    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(expected_adp)));
    REQUIRE(rotated_adp.isApprox(expected_adp, 1e-10));
  }

  SECTION("Rotation with translation") {
    SymmetryOperation rot_trans("-y,x,z+1/2");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 expected_adp(2.0, 1.0, 3.0, -0.1, -0.3, 0.2);
    Vec6 rotated_adp = rot_trans.rotate_adp(adp);

    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(expected_adp)));
    REQUIRE(rotated_adp.isApprox(expected_adp, 1e-10));
  }

  SECTION("General rotation") {
    SymmetryOperation general_rot("z,x,y");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 expected_adp(3.0, 1.0, 2.0, 0.2, 0.3, 0.1);
    Vec6 rotated_adp = general_rot.rotate_adp(adp);

    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(expected_adp)));
    REQUIRE(rotated_adp.isApprox(expected_adp, 1e-10));
  }

  SECTION("Pure translation") {
    SymmetryOperation translation("x+1/2,y+1/4,z+1/3");
    Vec6 adp(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
    Vec6 rotated_adp = translation.rotate_adp(adp);
    INFO(fmt::format("rotated : {}\n", format_matrix(rotated_adp)));
    INFO(fmt::format("expected: {}\n", format_matrix(adp)));
    REQUIRE(rotated_adp.isApprox(adp));
  }
}

TEST_CASE("UnitCell ADP conversion", "[crystal][unitcell]") {
  using Catch::Approx;
  using occ::Mat3;
  using occ::Mat6N;
  using occ::units::radians;

  SECTION("Triclinic unit cell") {
    // Sample of data from CIF of 5FCINH doi 10.1021/acs.cgd.4c00401
    UnitCell cell(3.6833, 9.6484, 16.3512, radians(76.068), radians(88.936),
                  radians(81.425));

    Mat6N frac_adps(6, 4);
    Mat6N expected(6, 4);
    // clang-format off
    frac_adps << 0.0355,   0.0324,   0.0339,   0.02357,
                 0.01611,  0.01700,  0.02178,  0.01559,
                 0.0212,   0.01354,  0.01362,  0.01127,
                -0.0130,  -0.01223, -0.01379, -0.00727,
                 0.0034,   0.00180,  0.00597,  0.00137,
                -0.00430, -0.00492, -0.00708, -0.00323;

    expected << 0.03274,  0.02976,  0.03107,  0.02224,
                0.01621,  0.01636,  0.02034,  0.01559,
                0.02120,  0.01354,  0.01362,  0.01127,
               -0.01027, -0.00979, -0.00973, -0.00487,
                0.00318,  0.00132,  0.00520,  0.00110,
                0.00083, -0.00171, -0.00392, -0.00053;
    // clang-format on

    INFO(fmt::format("original\n{}\n", format_matrix(frac_adps)));

    Mat6N cart_adps = cell.to_cartesian_adp(frac_adps);
    INFO(fmt::format("expected cartesian\n{}\n", format_matrix(expected)));
    INFO(fmt::format("cartesian\n{}\n", format_matrix(cart_adps)));

    Mat6N back_to_frac = cell.to_fractional_adp(cart_adps);
    INFO(fmt::format("back\n{}\n", format_matrix(back_to_frac)));

    // we're only giving 3 decimal places in the frac adps, and 4 in the
    // expected so the tolerance must be a bit coarse
    REQUIRE(expected.isApprox(cart_adps, 1e-3));
    REQUIRE(back_to_frac.isApprox(frac_adps, 1e-10));
  }
}

TEST_CASE("Atom mapping table", "[crystal][unitcell]") {
  using occ::crystal::SiteMappingTable;
  Crystal crystal = acetic_acid_crystal();
  SiteMappingTable atom_table = SiteMappingTable::build_atom_table(crystal);
  const auto &atoms = crystal.unit_cell_atoms();
  const auto &symops = crystal.symmetry_operations();

  SECTION("Table Size") {
    for (size_t i = 0; i < atom_table.size(); ++i) {
      fmt::print("Atom {}:\n", i);
      auto symops = atom_table.get_symmetry_operations(i);
      for (const auto &[symop, offset] : symops) {
        auto target = atom_table.get_target(i, symop, offset);
        if (target) {
          fmt::print("  {} ({} {} {}) -> Atom {}\n",
                     SymmetryOperation(symop).to_string(), offset.h, offset.k,
                     offset.l, *target);
        }
      }
    }
    CHECK(atom_table.size() == atoms.size());
  }

  SECTION("Identity Mapping") {
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto target =
          atom_table.get_target(i, 16484, {0, 0, 0}); // 16484 is identity
      REQUIRE(target.has_value());
      CHECK(*target == i);
    }
  }

  SECTION("Symmetry Operations") {
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto symops_with_offsets = atom_table.get_symmetry_operations(i);
      CHECK(symops_with_offsets.size() == symops.size());
    }
  }

  SECTION("Neighbor Consistency") {
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto neighbors = atom_table.get_neighbors(i);
      auto symops_with_offsets = atom_table.get_symmetry_operations(i);

      CHECK(neighbors.size() == symops_with_offsets.size());

      for (const auto &[symop_int, offset] : symops_with_offsets) {
        auto target = atom_table.get_target(i, symop_int, offset);
        REQUIRE(target.has_value());
        CHECK_THAT(neighbors, Catch::Matchers::VectorContains(*target));
      }
    }
  }

  SECTION("Edge Consistency") {
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto neighbors = atom_table.get_neighbors(i);
      for (const auto &neighbor : neighbors) {
        auto edges = atom_table.get_edges(i, neighbor);
        CHECK(!edges.empty());
        for (const auto &edge : edges) {
          CHECK(edge.source == i);
          CHECK(edge.target == neighbor);
          auto target = atom_table.get_target(i, edge.symop, edge.offset);
          REQUIRE(target.has_value());
          CHECK(*target == neighbor);
        }
      }
    }
  }

  SECTION("Atom Type Preservation") {
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto symops_with_offsets = atom_table.get_symmetry_operations(i);
      for (const auto &[symop_int, offset] : symops_with_offsets) {
        auto target = atom_table.get_target(i, symop_int, offset);
        REQUIRE(target.has_value());
        CHECK(atoms.atomic_numbers(i) == atoms.atomic_numbers(*target));
      }
    }
  }

  SECTION("Atom position consistency") {
    for (size_t i = 0; i < atoms.size(); ++i) {
      auto symops_with_offsets = atom_table.get_symmetry_operations(i);
      for (const auto &[symop_int, offset] : symops_with_offsets) {
        auto target = atom_table.get_target(i, symop_int, offset);
        REQUIRE(target.has_value());
        occ::Vec3 pos = offset.vector() + atoms.frac_pos.col(*target);
        occ::Vec3 pos_symop =
            SymmetryOperation(symop_int).apply(atoms.frac_pos.col(i));
        REQUIRE(pos.isApprox(pos_symop));
        CHECK(atoms.atomic_numbers(i) == atoms.atomic_numbers(*target));
      }
    }
  }
}

using occ::crystal::DimerIndex;
using occ::crystal::HKL;
using occ::crystal::SiteMappingTable;

TEST_CASE("Molecule mapping table", "[crystal][unitcell]") {
  using occ::crystal::SiteMappingTable;
  Crystal crystal = acetic_acid_crystal();
  SiteMappingTable molecule_table =
      SiteMappingTable::build_molecule_table(crystal);
  const auto &molecules = crystal.unit_cell_molecules();
  const auto &symops = crystal.symmetry_operations();

  SECTION("Table Size") {
    // Print out the molecule mapping table
    for (size_t i = 0; i < molecule_table.size(); ++i) {
      fmt::print("Molecule {}:\n", i);
      auto symops = molecule_table.get_symmetry_operations(i);
      for (const auto &[symop, offset] : symops) {
        auto target = molecule_table.get_target(i, symop, offset);
        if (target) {
          fmt::print("  {} ({} {} {}) -> Molecule {}\n",
                     SymmetryOperation(symop).to_string(), offset.h, offset.k,
                     offset.l, *target);
        }
      }
    }
    CHECK(molecule_table.size() == molecules.size());
  }

  SECTION("Identity Mapping") {
    for (size_t i = 0; i < molecules.size(); ++i) {
      auto target =
          molecule_table.get_target(i, 16484, {0, 0, 0}); // 16484 is identity
      REQUIRE(target.has_value());
      CHECK(*target == i);
    }
  }

  SECTION("Symmetry Operations") {
    for (size_t i = 0; i < molecules.size(); ++i) {
      auto symops_with_offsets = molecule_table.get_symmetry_operations(i);
      CHECK(symops_with_offsets.size() == symops.size());
    }
  }

  SECTION("Neighbor Consistency") {
    for (size_t i = 0; i < molecules.size(); ++i) {
      auto neighbors = molecule_table.get_neighbors(i);
      auto symops_with_offsets = molecule_table.get_symmetry_operations(i);
      CHECK(neighbors.size() == symops_with_offsets.size());
      for (const auto &[symop_int, offset] : symops_with_offsets) {
        auto target = molecule_table.get_target(i, symop_int, offset);
        REQUIRE(target.has_value());
        CHECK_THAT(neighbors, Catch::Matchers::VectorContains(*target));
      }
    }
  }

  SECTION("Edge Consistency") {
    for (size_t i = 0; i < molecules.size(); ++i) {
      auto neighbors = molecule_table.get_neighbors(i);
      for (const auto &neighbor : neighbors) {
        auto edges = molecule_table.get_edges(i, neighbor);
        CHECK(!edges.empty());
        for (const auto &edge : edges) {
          CHECK(edge.source == i);
          CHECK(edge.target == neighbor);
          auto target = molecule_table.get_target(i, edge.symop, edge.offset);
          REQUIRE(target.has_value());
          CHECK(*target == neighbor);
        }
      }
    }
  }

  SECTION("Molecule Type Preservation") {
    for (size_t i = 0; i < molecules.size(); ++i) {
      auto symops_with_offsets = molecule_table.get_symmetry_operations(i);
      for (const auto &[symop_int, offset] : symops_with_offsets) {
        auto target = molecule_table.get_target(i, symop_int, offset);
        REQUIRE(target.has_value());
        CHECK(molecules[i].is_equivalent_to(molecules[*target]));
      }
    }
  }

  SECTION("Centroid Consistency") {
    const double tolerance = 1e-6;
    for (size_t i = 0; i < molecules.size(); ++i) {
      auto symops_with_offsets = molecule_table.get_symmetry_operations(i);
      for (const auto &[symop_int, offset] : symops_with_offsets) {
        auto target = molecule_table.get_target(i, symop_int, offset);
        REQUIRE(target.has_value());

        Vec3 centroid_i = crystal.to_fractional(molecules[i].centroid());
        Vec3 centroid_target =
            crystal.to_fractional(molecules[*target].centroid());

        Vec3 transformed_centroid =
            SymmetryOperation(symop_int).apply(centroid_i);
        transformed_centroid += Vec3(offset.h, offset.k, offset.l);

        // Wrap the transformed centroid back to the unit cell
        for (int j = 0; j < 3; ++j) {
          transformed_centroid[j] -= std::floor(transformed_centroid[j]);
        }

        CHECK((transformed_centroid - centroid_target).norm() < tolerance);
      }
    }
  }
}

using occ::crystal::DimerIndex;
using occ::crystal::DimerMappingTable;
using occ::crystal::SiteIndex;

DimerIndex make_dimer(int a_offset, int a_h, int a_k, int a_l, int b_offset,
                      int b_h, int b_k, int b_l) {
  return DimerIndex{SiteIndex{a_offset, HKL{a_h, a_k, a_l}},
                    SiteIndex{b_offset, HKL{b_h, b_k, b_l}}};
}

TEST_CASE("DimerMappingTable construction and basic properties",
          "[crystal][dimer]") {
  Crystal crystal = acetic_acid_crystal();
  auto dimers = crystal.unit_cell_dimers(3.8); // Assuming this method exists

  SECTION("Construction without inversion") {
    DimerMappingTable table =
        DimerMappingTable::build_dimer_table(crystal, dimers, false);

    REQUIRE(table.unique_dimers().size() == 56);
    REQUIRE(table.symmetry_unique_dimers().size() == 14);
  }

  SECTION("Construction with inversion") {
    DimerMappingTable table =
        DimerMappingTable::build_dimer_table(crystal, dimers, true);

    REQUIRE(table.unique_dimers().size() == 28);
    REQUIRE(table.symmetry_unique_dimers().size() == 7);
  }
}

TEST_CASE("DimerMappingTable symmetry_unique_dimer", "[crystal][dimer]") {
  Crystal crystal = acetic_acid_crystal();
  auto dimers = crystal.unit_cell_dimers(3.8);
  DimerMappingTable table =
      DimerMappingTable::build_dimer_table(crystal, dimers, true);

  SECTION("Known dimer") {
    DimerIndex test_dimer = make_dimer(0, 0, 0, 0, 1, -1, 0, -1);
    DimerIndex expected_unique = make_dimer(0, 0, 0, 0, 1, -1, 0, -1);

    REQUIRE(table.symmetry_unique_dimer(test_dimer) == expected_unique);
  }

  SECTION("Symmetry-related dimer") {
    DimerIndex test_dimer = make_dimer(1, 0, 0, 0, 0, 1, 0, 1);
    DimerIndex expected_unique = make_dimer(0, 0, 0, 0, 1, -1, 0, -1);

    REQUIRE(table.symmetry_unique_dimer(test_dimer) == expected_unique);
  }

  SECTION("Unknown dimer") {
    DimerIndex test_dimer = make_dimer(0, 0, 0, 0, 3, 2, 2, 2);

    REQUIRE(table.symmetry_unique_dimer(test_dimer) == test_dimer);
  }
}

TEST_CASE("DimerMappingTable symmetry_related_dimers", "[crystal][dimer]") {
  Crystal crystal = acetic_acid_crystal();
  auto dimers = crystal.unit_cell_dimers(3.8);
  DimerMappingTable table =
      DimerMappingTable::build_dimer_table(crystal, dimers, false);

  SECTION("Known dimer") {
    DimerIndex test_dimer = make_dimer(0, 0, 0, 0, 1, -1, 0, -1);
    auto related_dimers = table.symmetry_related_dimers(test_dimer);

    REQUIRE(related_dimers.size() == 4);
    REQUIRE(std::find(related_dimers.begin(), related_dimers.end(),
                      make_dimer(0, 0, 0, 0, 1, -1, 0, -1)) !=
            related_dimers.end());
    REQUIRE(std::find(related_dimers.begin(), related_dimers.end(),
                      make_dimer(1, 0, 0, 0, 0, 1, 0, 0)) !=
            related_dimers.end());
  }

  SECTION("Unknown dimer") {
    DimerIndex test_dimer = make_dimer(0, 0, 0, 0, 3, 2, 2, 2);
    auto related_dimers = table.symmetry_related_dimers(test_dimer);

    REQUIRE(related_dimers.size() == 1);
    REQUIRE(related_dimers[0] == test_dimer);
  }
}

TEST_CASE("DimerMappingTable with inversion", "[crystal][dimer]") {
  Crystal crystal = acetic_acid_crystal();
  auto dimers = crystal.unit_cell_dimers(3.8);
  DimerMappingTable table =
      DimerMappingTable::build_dimer_table(crystal, dimers, true);

  SECTION("Inverted dimer") {
    DimerIndex dimer = make_dimer(0, 0, 0, 0, 1, -1, 0, -1);
    DimerIndex inverted_dimer = make_dimer(1, 0, 0, 0, 0, 1, 0, 1);

    REQUIRE(table.symmetry_unique_dimer(dimer) ==
            table.symmetry_unique_dimer(inverted_dimer));
  }

  SECTION("Symmetry-related dimers with inversion") {
    DimerIndex dimer = make_dimer(0, 0, 0, 0, 1, -1, 0, -1);
    auto related_dimers = table.symmetry_related_dimers(dimer);

    REQUIRE(related_dimers.size() == 4);
    REQUIRE(std::find(related_dimers.begin(), related_dimers.end(),
                      make_dimer(0, 0, 0, 0, 1, -1, 0, -1)) !=
            related_dimers.end());
  }
}

TEST_CASE("DimerMappingTable consistency", "[crystal][dimer]") {
  Crystal crystal = acetic_acid_crystal();
  auto dimers = crystal.unit_cell_dimers(3.8);
  DimerMappingTable table_no_inv =
      DimerMappingTable::build_dimer_table(crystal, dimers, false);
  DimerMappingTable table_inv =
      DimerMappingTable::build_dimer_table(crystal, dimers, true);

  SECTION("Symmetry-unique dimers are consistent") {
    REQUIRE(table_no_inv.symmetry_unique_dimers().size() ==
            2 * table_inv.symmetry_unique_dimers().size());

    for (const auto &dimer : table_inv.symmetry_unique_dimers()) {
      const auto &sym = table_no_inv.symmetry_unique_dimers();
      REQUIRE(std::find(sym.begin(), sym.end(), dimer) != sym.end());
    }
  }

  SECTION("All unique dimers map to symmetry-unique dimers") {
    for (const auto &dimer : table_no_inv.unique_dimers()) {
      const auto &sym = table_no_inv.symmetry_unique_dimers();
      REQUIRE(std::find(sym.begin(), sym.end(),
                        table_no_inv.symmetry_unique_dimer(dimer)) !=
              sym.end());
    }

    for (const auto &dimer : table_inv.unique_dimers()) {
      const auto &sym = table_no_inv.symmetry_unique_dimers();
      REQUIRE(std::find(sym.begin(), sym.end(),
                        table_inv.symmetry_unique_dimer(dimer)) != sym.end());
    }
  }
}

auto ibuprofen_asym() {
  const std::vector<std::string> labels = {
      "O1",  "O2",  "C1",  "C2",  "C3",  "C4",  "C5",  "C6",  "C7",
      "C8",  "C9",  "C10", "C11", "C12", "C13", "H1",  "H2",  "H3",
      "H4",  "H5",  "H6",  "H7",  "H8",  "H9",  "H10", "H11", "H12",
      "H13", "H14", "H15", "H16", "H17", "H18"};

  occ::IVec nums(labels.size());
  occ::Mat positions(labels.size(), 3);
  for (size_t i = 0; i < labels.size(); i++) {
    nums(i) = occ::core::Element(labels[i]).atomic_number();
  }

  positions << 0.3792, 0.4968, 0.4148, // O1
      0.4969, 0.3117, 0.4375,          // O2
      0.4162, 0.3483, 0.3962,          // C1
      0.3501, 0.2207, 0.3217,          // C2
      0.3996, 0.1089, 0.2383,          // C3
      0.3038, 0.1238, 0.4203,          // C4
      0.2173, 0.1726, 0.4466,          // C5
      0.1760, 0.0902, 0.5385,          // C6
      0.2203, -0.0484, 0.6065,         // C7
      0.3079, -0.0965, 0.5821,         // C8
      0.3486, -0.0127, 0.4879,         // C9
      0.1741, -0.1385, 0.7045,         // C10
      0.0970, -0.2639, 0.6467,         // C11
      0.0414, -0.3210, 0.7486,         // C12
      0.1373, -0.4152, 0.5836,         // C13
      0.4256, 0.5679, 0.4704,          // H1
      0.2952, 0.2914, 0.2604,          // H2
      0.4572, 0.0401, 0.2957,          // H3
      0.4308, 0.1831, 0.1693,          // H4
      0.3509, 0.0167, 0.1870,          // H5
      0.1819, 0.2809, 0.3955,          // H6
      0.1070, 0.1277, 0.5567,          // H7
      0.3465, -0.1990, 0.6368,         // H8
      0.4178, -0.0546, 0.4737,         // H9
      0.2261, -0.2096, 0.7703,         // H10
      0.1460, -0.0447, 0.7637,         // H11
      0.0511, -0.1938, 0.5723,         // H12
      0.0874, -0.3850, 0.8263,         // H13
      0.0095, -0.2138, 0.7903,         // H14
      -0.0156, -0.4021, 0.7030,        // H15
      0.1805, -0.3744, 0.5143,         // H16
      0.0808, -0.4953, 0.5352,         // H17
      0.1822, -0.4898, 0.6561;         // H18

  return AsymmetricUnit(positions.transpose(), nums, labels);
}

TEST_CASE("Ibuprofen unit cell molecules basic properties",
          "[crystal][ibuprofen]") {
  AsymmetricUnit asym = ibuprofen_asym();
  SpaceGroup sg(14); // P21/c
  UnitCell cell = occ::crystal::monoclinic_cell(14.397, 7.818, 10.506,
                                                occ::units::radians(99.7));
  Crystal ibuprofen(asym, sg, cell);

  SECTION("Basic molecule count") {
    const auto &uc_mols = ibuprofen.unit_cell_molecules();
    REQUIRE(uc_mols.size() == 4); // P21/c should give 4 molecules in unit cell
    REQUIRE(ibuprofen.symmetry_unique_molecules().size() ==
            1); // One unique molecule
  }

  SECTION("Molecule sizes") {
    const auto &uc_mols = ibuprofen.unit_cell_molecules();
    for (const auto &mol : uc_mols) {
      REQUIRE(mol.size() == 33); // Each ibuprofen has 33 atoms
    }
  }
}

TEST_CASE("Ibuprofen gamma point molecule centering", "[crystal][ibuprofen]") {
  AsymmetricUnit asym = ibuprofen_asym();
  SpaceGroup sg(14);
  UnitCell cell = occ::crystal::monoclinic_cell(14.397, 7.818, 10.506,
                                                occ::units::radians(99.7));

  SECTION("Default behavior - no gamma point centering") {
    Crystal ibuprofen(asym, sg, cell);
    ibuprofen.set_gamma_point_unit_cell_molecules(false);
    const auto &uc_mols = ibuprofen.unit_cell_molecules();

    // Check centroids are preserved without enforced centering
    std::vector<Vec3> centroids;
    for (const auto &mol : uc_mols) {
      Vec3 frac_centroid = ibuprofen.to_fractional(mol.centroid());
      centroids.push_back(frac_centroid);
    }

    // Original centroids should be related by symmetry operations
    const auto &symops = ibuprofen.symmetry_operations();
    REQUIRE(centroids.size() == 4);
  }

  SECTION("Gamma point centering enabled") {
    Crystal ibuprofen(asym, sg, cell);
    ibuprofen.set_gamma_point_unit_cell_molecules(true);
    const auto &uc_mols = ibuprofen.unit_cell_molecules();

    // All molecule centroids should be in [0,1) range
    for (const auto &mol : uc_mols) {
      Vec3 frac_centroid = ibuprofen.to_fractional(mol.centroid());
      INFO("Fractional centroid: " << frac_centroid.transpose());

      for (int i = 0; i < 3; i++) {
        REQUIRE(frac_centroid[i] >= 0.0);
        REQUIRE(frac_centroid[i] < 1.0);
      }
    }
  }
}

TEST_CASE("Ibuprofen molecule connectivity preservation",
          "[crystal][ibuprofen]") {
  AsymmetricUnit asym = ibuprofen_asym();
  SpaceGroup sg(14);
  UnitCell cell = occ::crystal::monoclinic_cell(14.397, 7.818, 10.506,
                                                occ::units::radians(99.7));

  SECTION("Connectivity with and without gamma point centering") {
    Crystal ibuprofen1(asym, sg, cell);
    // Get molecules without centering
    ibuprofen1.set_gamma_point_unit_cell_molecules(false);
    const auto mols_without = ibuprofen1.unit_cell_molecules();

    // Get molecules with centering
    Crystal ibuprofen2(asym, sg, cell);
    ibuprofen2.set_gamma_point_unit_cell_molecules(true);
    const auto mols_with = ibuprofen2.unit_cell_molecules();

    REQUIRE(mols_without.size() == mols_with.size());

    // Check that molecule graphs are preserved
    for (size_t i = 0; i < mols_without.size(); i++) {
      const auto &mol1 = mols_without[i];
      const auto &mol2 = mols_with[i];

      // Check atom types match
      REQUIRE(mol1.atomic_numbers() == mol2.atomic_numbers());

      Mat3N pos1 = mol1.positions();
      Mat3N pos2 = mol2.positions();

      for (int j = 0; j < pos1.cols(); j++) {
        for (int k = j + 1; k < pos1.cols(); k++) {
          double d1 = (pos1.col(j) - pos1.col(k)).norm();
          double d2 = (pos2.col(j) - pos2.col(k)).norm();
          REQUIRE(d1 == Catch::Approx(d2).margin(1e-10));
        }
      }
    }
  }
}

TEST_CASE("Ibuprofen dimer generation", "[crystal][ibuprofen]") {
  AsymmetricUnit asym = ibuprofen_asym();
  SpaceGroup sg(14);
  UnitCell cell = occ::crystal::monoclinic_cell(14.397, 7.818, 10.506,
                                                occ::units::radians(99.7));

  SECTION("Dimer count consistency") {
    // Get dimers with and without gamma point centering
    Crystal ibuprofen1(asym, sg, cell);
    ibuprofen1.set_gamma_point_unit_cell_molecules(false);
    auto dimers_without = ibuprofen1.symmetry_unique_dimers(5.0);

    Crystal ibuprofen2(asym, sg, cell);
    ibuprofen2.set_gamma_point_unit_cell_molecules(true);
    auto dimers_with = ibuprofen2.symmetry_unique_dimers(5.0);

    // Number of unique dimers should be same
    REQUIRE(dimers_without.unique_dimers.size() ==
            dimers_with.unique_dimers.size());

    // Check dimer distances match
    for (size_t i = 0; i < dimers_without.unique_dimers.size(); i++) {
      const auto &d1 = dimers_without.unique_dimers[i];
      const auto &d2 = dimers_with.unique_dimers[i];
      REQUIRE(d1.nearest_distance() ==
              Catch::Approx(d2.nearest_distance()).margin(1e-10));
    }
  }
}

TEST_CASE("Ibuprofen dimer generation debug", "[crystal][ibuprofen]") {
  AsymmetricUnit asym = ibuprofen_asym();
  SpaceGroup sg(14);
  UnitCell cell = occ::crystal::monoclinic_cell(14.397, 7.818, 10.506,
                                                occ::units::radians(99.7));

  SECTION("Compare dimer properties") {
    Crystal ibuprofen1(asym, sg, cell);
    ibuprofen1.set_gamma_point_unit_cell_molecules(false);
    auto dimers_without = ibuprofen1.symmetry_unique_dimers(5.0);

    Crystal ibuprofen2(asym, sg, cell);
    ibuprofen2.set_gamma_point_unit_cell_molecules(true);
    auto dimers_with = ibuprofen2.symmetry_unique_dimers(5.0);

    fmt::print("\nWithout gamma point centering ({} dimers):\n",
               dimers_without.unique_dimers.size());
    for (size_t i = 0; i < dimers_without.unique_dimers.size(); i++) {
      const auto &d = dimers_without.unique_dimers[i];
      fmt::print("Dimer {}: dist={:.4f}, symop={}\n", i, d.nearest_distance(),
                 ibuprofen1.dimer_symmetry_string(d));
    }

    fmt::print("\nWith gamma point centering ({} dimers):\n",
               dimers_with.unique_dimers.size());
    for (size_t i = 0; i < dimers_with.unique_dimers.size(); i++) {
      const auto &d = dimers_with.unique_dimers[i];
      fmt::print("Dimer {}: dist={:.4f}, symop={}\n", i, d.nearest_distance(),
                 ibuprofen2.dimer_symmetry_string(d));
    }

    // Print molecule centroids for comparison
    fmt::print("\nMolecule centroids without centering:\n");
    for (const auto &mol : ibuprofen1.unit_cell_molecules()) {
      Vec3 frac_centroid = ibuprofen1.to_fractional(mol.centroid());
      fmt::print("Molecule {}: ({:.4f}, {:.4f}, {:.4f})\n",
                 mol.unit_cell_molecule_idx(), frac_centroid[0],
                 frac_centroid[1], frac_centroid[2]);
    }

    fmt::print("\nMolecule centroids with centering:\n");
    for (const auto &mol : ibuprofen2.unit_cell_molecules()) {
      Vec3 frac_centroid = ibuprofen2.to_fractional(mol.centroid());
      fmt::print("Molecule {}: ({:.4f}, {:.4f}, {:.4f})\n",
                 mol.unit_cell_molecule_idx(), frac_centroid[0],
                 frac_centroid[1], frac_centroid[2]);
    }

    // Compare specific dimer properties
    std::vector<std::pair<double, std::string>> dimer_props_without;
    std::vector<std::pair<double, std::string>> dimer_props_with;

    for (const auto &d : dimers_without.unique_dimers) {
      dimer_props_without.push_back(
          {d.nearest_distance(), ibuprofen1.dimer_symmetry_string(d)});
    }

    for (const auto &d : dimers_with.unique_dimers) {
      dimer_props_with.push_back(
          {d.nearest_distance(), ibuprofen2.dimer_symmetry_string(d)});
    }

    // Sort both sets by distance and symmetry string for comparison
    auto sort_fn = [](const auto &a, const auto &b) {
      if (std::abs(a.first - b.first) < 1e-6) {
        return a.second < b.second;
      }
      return a.first < b.first;
    };

    std::sort(dimer_props_without.begin(), dimer_props_without.end(), sort_fn);
    std::sort(dimer_props_with.begin(), dimer_props_with.end(), sort_fn);

    fmt::print("\nSorted unique properties:\n");
    fmt::print("Without centering:\n");
    for (const auto &[dist, symop] : dimer_props_without) {
      fmt::print("{:.4f} {}\n", dist, symop);
    }
    fmt::print("\nWith centering:\n");
    for (const auto &[dist, symop] : dimer_props_with) {
      fmt::print("{:.4f} {}\n", dist, symop);
    }

    REQUIRE(dimers_without.unique_dimers.size() ==
            dimers_with.unique_dimers.size());
  }
}

TEST_CASE("Cell shift computation", "[crystal]") {
  SECTION("simple positive differences") {
    Vec3 uc_center(1.7, 0.2, 0.8);
    Vec3 asym_center(0.0, 0.0, 0.0);
    SymmetryOperation identity("x,y,z");
    IVec3 shift = Crystal::compute_cell_shift(uc_center, asym_center, identity);
    REQUIRE(shift(0) == 2);
    REQUIRE(shift(1) == 0);
    REQUIRE(shift(2) == 1);
  }

  SECTION("simple negative differences") {
    Vec3 uc_center(-1.7, -0.2, -0.8);
    Vec3 asym_center(0.0, 0.0, 0.0);
    SymmetryOperation identity("x,y,z");
    IVec3 shift = Crystal::compute_cell_shift(uc_center, asym_center, identity);
    REQUIRE(shift(0) == -2);
    REQUIRE(shift(1) == 0);
    REQUIRE(shift(2) == -1);
  }

  SECTION("mixed positive/negative with symmetry") {
    Crystal crystal = acetic_acid_crystal();
    const auto &uc_mols = crystal.unit_cell_molecules();
    const auto &asym_mols = crystal.symmetry_unique_molecules();
    const auto &uc_mol = uc_mols[2];
    Vec3 uc_center = crystal.to_fractional(uc_mol.centroid());
    Vec3 asym_center = crystal.to_fractional(
        asym_mols[uc_mol.asymmetric_molecule_idx()].centroid());
    SymmetryOperation symop(uc_mol.asymmetric_unit_symop()(0));
    IVec3 shift = Crystal::compute_cell_shift(uc_center, asym_center, symop);
    REQUIRE(shift == uc_mol.cell_shift());
  }
}

auto tcyety01_asym() {
  // TCYETY01 - high symmetry cubic crystal (space group I m -3, #204)
  // From Cambridge Structural Database
  const std::vector<std::string> labels = {"C1", "C2", "N1"};

  occ::IVec nums(3);
  nums << 6, 6, 7; // C, C, N

  occ::Mat3N positions(3, 3);
  positions.col(0) << 0.06900, 0.50000, 0.50000; // C1
  positions.col(1) << 0.14770, 0.50000, 0.62490; // C2
  positions.col(2) << 0.21290, 0.50000, 0.72160; // N1

  std::vector<std::string> atom_labels(labels.begin(), labels.end());
  return AsymmetricUnit(positions, nums, atom_labels);
}

inline double rmsd(Eigen::Ref<const Mat3N> ref,
                   Eigen::Ref<const Mat3N> target) {
  return (target - ref).norm();
}

TEST_CASE("TCYETY01 high symmetry crystal atom ordering",
          "[crystal][tcyety01]") {
  // This test case ensures that high symmetry crystals maintain consistent
  // atom ordering across symmetry-related unit cell molecules
  AsymmetricUnit asym = tcyety01_asym();
  SpaceGroup sg(204);                              // I m -3
  UnitCell cell = occ::crystal::cubic_cell(9.736); // cubic unit cell

  Crystal tcyety01(asym, sg, cell);

  const auto &uc_molecules = tcyety01.unit_cell_molecules();
  INFO("Got " << uc_molecules.size() << " unit cell molecules");

  const auto &asym_molecules = tcyety01.symmetry_unique_molecules();
  INFO("Got " << asym_molecules.size() << " symmetry unique molecules");

  SECTION("Symmetry unique molecules") {
    REQUIRE(asym_molecules.size() == 1);
    REQUIRE(asym_molecules[0].size() == 10); // 10 atoms per molecule
  }

  SECTION("Bidirectional transformation mapping") {
    // Test that unit cell molecules can be transformed to/from symmetry unique
    // molecules without requiring permutations (after
    // ensure_uc_asym_molecule_mapping)

    const auto &asym_mol =
        asym_molecules[0]; // Only one symmetry unique molecule
    const auto &symops = tcyety01.symmetry_operations();

    fmt::print("Testing transformations with {} symmetry operations and {} UC "
               "molecules\n",
               symops.size(), uc_molecules.size());

    // Track which UC molecules we've successfully mapped
    std::vector<bool> uc_molecules_mapped(uc_molecules.size(), false);
    int num_requiring_permutation = 0;

    // Test each symmetry operation to see which UC molecule it generates
    for (size_t i = 0; i < symops.size(); i++) {
      const auto &symop = symops[i];

      // Calculate transformation matrix (same logic as calculate_transform)
      Mat3 rotation = tcyety01.unit_cell().direct() * symop.rotation() *
                      tcyety01.unit_cell().inverse();

      // Transform asymmetric molecule
      Mat3N asym_positions = asym_mol.positions();
      Mat3N transformed_positions = rotation * asym_positions;

      // Find which UC molecule this corresponds to
      Vec3 transformed_centroid = transformed_positions.rowwise().mean();

      for (size_t j = 0; j < uc_molecules.size(); j++) {
        if (uc_molecules_mapped[j])
          continue; // Skip already mapped molecules

        const auto &uc_mol = uc_molecules[j];
        Vec3 translation = uc_mol.centroid() - transformed_centroid;
        Mat3N final_transformed = transformed_positions;
        final_transformed.colwise() += translation;

        double forward_rmsd = rmsd(uc_mol.positions(), final_transformed);

        if (forward_rmsd < 1e-3) {
          fmt::print("Symop {} ({}) -> UC molecule {} (RMSD: {:.6e})\n", i,
                     symop.to_string(), j, forward_rmsd);

          // Test reverse transformation
          Mat3 inverse_rotation = rotation.transpose();
          Mat3N reverse_transformed =
              inverse_rotation * (uc_mol.positions().colwise() - translation);
          Vec3 reverse_translation =
              asym_mol.centroid() - reverse_transformed.rowwise().mean();
          reverse_transformed.colwise() += reverse_translation;

          double reverse_rmsd = rmsd(asym_mol.positions(), reverse_transformed);
          fmt::print("  Reverse transform RMSD: {:.6e}\n", reverse_rmsd);

          REQUIRE(reverse_rmsd < 1e-3);
          uc_molecules_mapped[j] = true;
        } else {
          // Check if it would succeed with permutation (this should not be
          // needed after ensure_uc_asym_molecule_mapping)
          auto result = occ::core::try_transformation_with_grouped_permutations(
              uc_mol.asymmetric_unit_idx(), uc_mol.positions(),
              asym_mol.asymmetric_unit_idx(), asym_mol.positions(), rotation);

          if (result.success) {
            // Check if permutation is non-trivial
            bool is_identity = true;
            for (size_t k = 0; k < result.permutation.size(); k++) {
              if (result.permutation[k] != static_cast<int>(k)) {
                is_identity = false;
                break;
              }
            }

            if (!is_identity) {
              fmt::print("WARNING: UC molecule {} still requires permutation "
                         "after ensure_uc_asym_molecule_mapping\n",
                         j);
              fmt::print("  Symop {} ({}) would need permutation: [", i,
                         symop.to_string());
              for (size_t k = 0; k < result.permutation.size(); k++) {
                fmt::print("{}{}", result.permutation[k],
                           k == result.permutation.size() - 1 ? "" : ", ");
              }
              fmt::print("] (RMSD: {:.6e})\n", result.rmsd);
              num_requiring_permutation++;
            }

            uc_molecules_mapped[j] = true;
          }
        }
      }
    }

    // Debug: print which molecules weren't mapped
    fmt::print("\nMapping summary:\n");
    for (size_t j = 0; j < uc_molecules.size(); j++) {
      fmt::print("UC molecule {}: {}\n", j,
                 uc_molecules_mapped[j] ? "mapped" : "NOT MAPPED");
    }

    // Verify that every UC molecule has been successfully mapped
    for (size_t j = 0; j < uc_molecules.size(); j++) {
      INFO("UC molecule " << j
                          << " should have a corresponding symmetry operation");
      REQUIRE(uc_molecules_mapped[j]);
    }

    // Verify that no molecules require permutation
    INFO("Number of molecules requiring permutation: "
         << num_requiring_permutation);
    REQUIRE(num_requiring_permutation == 0);

    fmt::print("Successfully mapped all {} UC molecules without permutations\n",
               uc_molecules.size());
  }
}

TEST_CASE("Hydrogen bond length normalization", "[crystal][normalize]") {
  
  SECTION("Simple organic molecule with C-H, N-H, O-H bonds") {
    // Create a test crystal with known hydrogen positions that are intentionally wrong
    AsymmetricUnit asym;
    asym.atomic_numbers.resize(8);
    asym.atomic_numbers << 6, 1, 1, 1, 7, 1, 8, 1; // CH3-NH-OH
    asym.positions.resize(3, 8);
    
    // Set positions with incorrect H bond lengths (in fractional coordinates)
    // We'll use a 10 Angstrom cubic cell for simplicity
    UnitCell uc(10.0, 10.0, 10.0, 90.0, 90.0, 90.0);
    
    // C at origin (in Angstroms, then convert to fractional)
    asym.positions.col(0) = Vec3(0.0, 0.0, 0.0) / 10.0;
    // H atoms with wrong distances (should be ~1.083 Å for C-H)
    asym.positions.col(1) = Vec3(0.8, 0.0, 0.0) / 10.0;  // Too short (0.8 Å)
    asym.positions.col(2) = Vec3(-0.5, 0.9, 0.0) / 10.0; // Wrong distance
    asym.positions.col(3) = Vec3(-0.5, -0.9, 0.0) / 10.0; // Wrong distance
    
    // N atom at 2 Angstroms from origin
    asym.positions.col(4) = Vec3(2.0, 0.0, 0.0) / 10.0;
    // N-H with wrong distance (should be ~1.009 Å)
    asym.positions.col(5) = Vec3(2.0, 1.2, 0.0) / 10.0; // Too long (1.2 Å)
    
    // O atom at 4 Angstroms from origin
    asym.positions.col(6) = Vec3(4.0, 0.0, 0.0) / 10.0;
    // O-H with wrong distance (should be ~0.983 Å)
    asym.positions.col(7) = Vec3(4.0, 0.7, 0.0) / 10.0; // Too short (0.7 Å)
    
    // Create crystal
    SpaceGroup sg(1); // P1 for simplicity
    Crystal crystal(asym, sg, uc);
    
    // Normalize hydrogen positions
    int normalized = crystal.normalize_hydrogen_bondlengths();
    
    REQUIRE(normalized == 5); // Should normalize 5 hydrogens
    
    // Check bond lengths after normalization
    Mat3N cart_pos = crystal.to_cartesian(crystal.asymmetric_unit().positions);
    
    // Check C-H bonds (indices 1, 2, 3)
    for (int i = 1; i <= 3; ++i) {
      Vec3 ch_bond = cart_pos.col(i) - cart_pos.col(0);
      double length = ch_bond.norm();
      CHECK_THAT(length, Catch::Matchers::WithinAbs(1.083, 0.001));
    }
    
    // Check N-H bond (index 5)
    Vec3 nh_bond = cart_pos.col(5) - cart_pos.col(4);
    CHECK_THAT(nh_bond.norm(), Catch::Matchers::WithinAbs(1.009, 0.001));
    
    // Check O-H bond (index 7)
    Vec3 oh_bond = cart_pos.col(7) - cart_pos.col(6);
    CHECK_THAT(oh_bond.norm(), Catch::Matchers::WithinAbs(0.983, 0.001));
  }
  
  SECTION("Crystal with no hydrogens") {
    // Create crystal with only heavy atoms
    AsymmetricUnit asym;
    asym.atomic_numbers.resize(4);
    asym.atomic_numbers << 6, 7, 8, 16; // C, N, O, S
    asym.positions = Mat3N::Random(3, 4) * 0.5; // Random positions in unit cell
    
    UnitCell uc(10.0, 10.0, 10.0, 90.0, 90.0, 90.0);
    SpaceGroup sg(1);
    Crystal crystal(asym, sg, uc);
    
    int normalized = crystal.normalize_hydrogen_bondlengths();
    REQUIRE(normalized == 0); // No hydrogens to normalize
  }
  
  SECTION("Custom bond lengths") {
    // Test with custom bond length overrides
    AsymmetricUnit asym;
    asym.atomic_numbers.resize(2);
    asym.atomic_numbers << 6, 1; // C-H
    asym.positions.resize(3, 2);
    asym.positions.col(0) = Vec3(0.0, 0.0, 0.0);
    asym.positions.col(1) = Vec3(0.1, 0.0, 0.0); // 1.0 Å in 10 Å cell
    
    UnitCell uc(10.0, 10.0, 10.0, 90.0, 90.0, 90.0);
    SpaceGroup sg(1);
    Crystal crystal(asym, sg, uc);
    
    // Use custom C-H bond length of 1.2 Å
    ankerl::unordered_dense::map<int, double> custom_lengths = {{6, 1.2}};
    crystal.normalize_hydrogen_bondlengths(custom_lengths);
    
    Mat3N cart_pos = crystal.to_cartesian(crystal.asymmetric_unit().positions);
    Vec3 ch_bond = cart_pos.col(1) - cart_pos.col(0);
    CHECK_THAT(ch_bond.norm(), Catch::Matchers::WithinAbs(1.2, 0.001));
  }
  
  SECTION("Preservation of molecular geometry") {
    // Test that normalization preserves bond angles
    AsymmetricUnit asym;
    asym.atomic_numbers.resize(5);
    asym.atomic_numbers << 6, 1, 1, 1, 1; // CH4
    asym.positions.resize(3, 5);
    
    // Tetrahedral geometry with wrong H distances in Cartesian coordinates
    UnitCell uc(10.0, 10.0, 10.0, 90.0, 90.0, 90.0);
    
    Mat3N cart_coords(3, 5);
    cart_coords.col(0) = Vec3(5.0, 5.0, 5.0); // C at center
    
    // Tetrahedral H positions with 1.2 Å bonds (wrong, should be 1.083)
    double bond_length = 1.2;
    double s = bond_length / std::sqrt(3.0);
    cart_coords.col(1) = Vec3(5.0 + s, 5.0 + s, 5.0 + s);      // H1
    cart_coords.col(2) = Vec3(5.0 - s, 5.0 - s, 5.0 + s);      // H2  
    cart_coords.col(3) = Vec3(5.0 - s, 5.0 + s, 5.0 - s);      // H3
    cart_coords.col(4) = Vec3(5.0 + s, 5.0 - s, 5.0 - s);      // H4
    
    // Convert to fractional coordinates
    asym.positions = uc.to_fractional(cart_coords);
    
    SpaceGroup sg(1);
    Crystal crystal(asym, sg, uc);
    
    // Store original angles
    Mat3N cart_before = crystal.to_cartesian(crystal.asymmetric_unit().positions);
    std::vector<double> angles_before;
    for (int i = 1; i < 5; ++i) {
      for (int j = i + 1; j < 5; ++j) {
        Vec3 v1 = cart_before.col(i) - cart_before.col(0);
        Vec3 v2 = cart_before.col(j) - cart_before.col(0);
        double angle = std::acos(v1.normalized().dot(v2.normalized()));
        angles_before.push_back(angle);
      }
    }
    
    // Check initial C-H distances
    for (int i = 1; i < 5; ++i) {
      Vec3 ch_bond = cart_before.col(i) - cart_before.col(0);
      fmt::print("Initial C-H{} distance: {:.4f} Å\n", i, ch_bond.norm());
    }
    
    // Normalize
    int normalized = crystal.normalize_hydrogen_bondlengths();
    fmt::print("Normalized {} hydrogens\n", normalized);
    
    // Check angles are preserved
    Mat3N cart_after = crystal.to_cartesian(crystal.asymmetric_unit().positions);
    size_t angle_idx = 0;
    for (int i = 1; i < 5; ++i) {
      for (int j = i + 1; j < 5; ++j) {
        Vec3 v1 = cart_after.col(i) - cart_after.col(0);
        Vec3 v2 = cart_after.col(j) - cart_after.col(0);
        double angle = std::acos(v1.normalized().dot(v2.normalized()));
        CHECK_THAT(angle, Catch::Matchers::WithinAbs(angles_before[angle_idx], 0.001));
        angle_idx++;
      }
    }
    
    // Check all C-H bonds have correct length
    for (int i = 1; i < 5; ++i) {
      Vec3 ch_bond = cart_after.col(i) - cart_after.col(0);
      CHECK_THAT(ch_bond.norm(), Catch::Matchers::WithinAbs(1.083, 0.001));
    }
  }
  
  SECTION("B-H bonds") {
    // Test normalization of B-H bonds
    AsymmetricUnit asym;
    asym.atomic_numbers.resize(2);
    asym.atomic_numbers << 5, 1; // B-H
    asym.positions.resize(3, 2);
    asym.positions.col(0) = Vec3(0.0, 0.0, 0.0);
    asym.positions.col(1) = Vec3(0.1, 0.0, 0.0); // 1.0 Å in 10 Å cell
    
    UnitCell uc(10.0, 10.0, 10.0, 90.0, 90.0, 90.0);
    SpaceGroup sg(1);
    Crystal crystal(asym, sg, uc);
    
    crystal.normalize_hydrogen_bondlengths();
    
    Mat3N cart_pos = crystal.to_cartesian(crystal.asymmetric_unit().positions);
    Vec3 bh_bond = cart_pos.col(1) - cart_pos.col(0);
    CHECK_THAT(bh_bond.norm(), Catch::Matchers::WithinAbs(1.180, 0.001));
  }
}

// -- subgroups --------------------------------------------------------------

using occ::crystal::MaximalSubgroup;
using occ::crystal::maximal_subgroups;
using occ::crystal::SubgroupSearchParameters;
using occ::crystal::subgroup_paths;
using occ::crystal::SubgroupType;

TEST_CASE("Maximal subgroups of P2_1/c", "[crystal][subgroup]") {
  // The textbook case: P2_1/c (14) has three maximal t-subgroups at index 2 --
  // P-1 (2), P2_1 (4) and Pc (7).
  auto subs = maximal_subgroups(14, SubgroupType::Translationengleiche);
  REQUIRE(subs.size() == 3);

  std::vector<int> numbers;
  for (const auto &s : subs) {
    numbers.push_back(s.subgroup);
    REQUIRE(s.parent == 14);
    REQUIRE(s.index == 2);
    REQUIRE(s.is_translationengleiche());
  }
  std::sort(numbers.begin(), numbers.end());
  REQUIRE(numbers == std::vector<int>{2, 4, 7});

  // k-subgroups exist too, and are a different (larger) family
  auto k = maximal_subgroups(14, SubgroupType::Klassengleiche);
  REQUIRE(k.size() > 0);
  for (const auto &s : k)
    REQUIRE(s.is_klassengleiche());
}

TEST_CASE("SG 97 has its F222 maximal subgroup", "[crystal][subgroup]") {
  // Point group 422 = D4 has three non-conjugate maximal subgroups, so I422
  // must have three maximal t-subgroups: I4 (79), I222 (23) and F222 (22).
  // The upstream table omits F222; we patch it in during generation. This test
  // guards that patch.
  auto subs = maximal_subgroups(97, SubgroupType::Translationengleiche);
  REQUIRE(subs.size() == 3);

  std::vector<int> numbers;
  for (const auto &s : subs)
    numbers.push_back(s.subgroup);
  std::sort(numbers.begin(), numbers.end());
  REQUIRE(numbers == std::vector<int>{22, 23, 79});

  auto f222 = std::find_if(subs.begin(), subs.end(), [](const MaximalSubgroup &s) {
    return s.subgroup == 22;
  });
  REQUIRE(f222 != subs.end());
  REQUIRE(f222->index == 2);
  // a' = a - b, b' = a + b, c' = c, no origin shift
  occ::Mat3 expected;
  expected << 1, 1, 0, -1, 1, 0, 0, 0, 1;
  REQUIRE(all_close(f222->basis_transform, expected));
  REQUIRE(f222->origin_shift.isZero());
}

TEST_CASE("Maximal subgroup transformations are consistent",
          "[crystal][subgroup]") {
  // The index relation, counting symmetry operations per unit volume:
  //     n_G * det(P) == n_H * index
  // Note |H| * index == |G| is NOT valid: for a centred parent the
  // transformation can go to a primitive cell (det P = 1/2), and for a
  // klassengleiche relation the cell grows (det P = index).
  int checked = 0;
  for (int sg = 1; sg <= 230; sg++) {
    const double n_g = SpaceGroup(sg).symmetry_operations().size();
    for (const auto &sub : maximal_subgroups(sg)) {
      const double n_h = SpaceGroup(sub.subgroup).symmetry_operations().size();
      const double det = sub.basis_transform.determinant();
      REQUIRE(n_g * det == Catch::Approx(n_h * sub.index).margin(1e-6));
      checked++;
    }
  }
  REQUIRE(checked == 8868);
}

TEST_CASE("det(P) is not the subgroup index", "[crystal][subgroup]") {
  // Both groups are given in their conventional cells, so
  //     det(P) = index * (centring of H) / (centring of G)
  // P2 (2 ops, primitive) has a klassengleiche subgroup C2 (4 ops, C-centred)
  // at index 2, whose transformation has det(P) = 4, not 2. 712 of the 7764
  // klassengleiche edges have det(P) != index, so anything relying on
  // det(P) == index, or on |H| * index == |G|, is wrong.
  auto subs = maximal_subgroups(3, SubgroupType::Klassengleiche); // P2
  auto c2 = std::find_if(subs.begin(), subs.end(),
                         [](const MaximalSubgroup &s) { return s.subgroup == 5; });
  REQUIRE(c2 != subs.end());
  REQUIRE(c2->index == 2);
  REQUIRE(c2->basis_transform.determinant() == Catch::Approx(4.0));

  const double n_g = SpaceGroup(3).symmetry_operations().size();
  const double n_h = SpaceGroup(5).symmetry_operations().size();
  REQUIRE(n_g * c2->basis_transform.determinant() ==
          Catch::Approx(n_h * c2->index));
}

TEST_CASE("Maximal subgroup rotations lie in the parent",
          "[crystal][subgroup]") {
  // Every rotation of H, mapped back into the parent basis by P R P^-1, must be
  // a rotation of G.
  //
  // The SpaceGroup objects must be named locals. `SpaceGroup(sg)` is a temporary
  // and symmetry_operations() hands back a reference *into* it: binding that to
  // a reference does not extend the temporary's lifetime (extension applies only
  // to a temporary bound directly to the reference, not to one whose member a
  // function returns), and neither does a range-for until C++23. Both spellings
  // left a dangling reference -- benign on one platform, a failure on another.
  for (int sg : {2, 14, 19, 33, 62, 97, 148, 167, 194, 225, 227}) {
    const SpaceGroup parent(sg);
    const auto &parent_ops = parent.symmetry_operations();
    for (const auto &sub : maximal_subgroups(sg)) {
      const occ::Mat3 p = sub.basis_transform;
      const occ::Mat3 p_inv = p.inverse();
      const SpaceGroup child(sub.subgroup);
      for (const auto &op : child.symmetry_operations()) {
        occ::Mat3 mapped = p * op.rotation() * p_inv;
        // must be integral
        occ::Mat3 rounded = mapped.array().round();
        REQUIRE(all_close(mapped, rounded, 1e-6, 1e-6));
        // and must be a rotation of the parent
        bool found = false;
        for (const auto &parent_op : parent_ops) {
          if (all_close(parent_op.rotation(), rounded, 1e-6, 1e-6)) {
            found = true;
            break;
          }
        }
        REQUIRE(found);
      }
    }
  }
}

TEST_CASE("Subgroup graph traversal composes transformations",
          "[crystal][subgroup]") {
  SubgroupSearchParameters params;
  params.max_index = 4;
  params.max_depth = 2;
  params.klassengleiche = false; // t-subgroups only, so the lattice is kept

  auto paths = subgroup_paths(14, params); // P2_1/c
  REQUIRE(paths.size() > 0);

  // every path must be reachable, and its index the product of its steps
  for (const auto &path : paths) {
    REQUIRE(path.depth() >= 1);
    REQUIRE(path.depth() <= 2);
    REQUIRE(path.index <= 4);
    int product = 1;
    occ::Mat3 basis = occ::Mat3::Identity();
    for (const auto &step : path.steps) {
      product *= step.index;
      basis = basis * step.basis_transform;
    }
    REQUIRE(path.index == product);
    REQUIRE(all_close(path.basis_transform, basis));
    REQUIRE(path.is_translationengleiche());
  }

  // depth 1 reproduces the maximal subgroups
  int at_index_2 = 0;
  for (const auto &path : paths)
    if (path.index == 2)
      at_index_2++;
  REQUIRE(at_index_2 == 3); // P-1, P2_1, Pc

  // P2_1/c descends to P1 at index 4 by three different routes -- via P-1, via
  // P2_1 and via Pc. These are paths, not distinct subgroups: P1 has no origin
  // constraint, so all three are really the same subgroup reached differently.
  // The route is meaningful, so all three are reported.
  int reaches_p1 = 0;
  for (const auto &p : paths)
    if (p.subgroup == 1 && p.index == 4)
      reaches_p1++;
  REQUIRE(reaches_p1 == 3);

  // results are sorted by (index, subgroup)
  for (size_t i = 1; i < paths.size(); i++)
    REQUIRE(paths[i - 1].index <= paths[i].index);
}

TEST_CASE("Subgroup search parameters are respected", "[crystal][subgroup]") {
  SubgroupSearchParameters t_only;
  t_only.klassengleiche = false;
  t_only.max_index = 2;
  t_only.max_depth = 1;
  auto t = subgroup_paths(14, t_only);
  REQUIRE(t.size() == 3);

  SubgroupSearchParameters k_only;
  k_only.translationengleiche = false;
  k_only.max_index = 2;
  k_only.max_depth = 1;
  auto k = subgroup_paths(14, k_only);
  REQUIRE(k.size() > 0);
  for (const auto &path : k)
    REQUIRE_FALSE(path.is_translationengleiche());

  // P1 has no t-subgroups (its point group is trivial) but it does have
  // klassengleiche ones -- every sublattice of the translation lattice.
  SubgroupSearchParameters p1_t;
  p1_t.klassengleiche = false;
  REQUIRE(subgroup_paths(1, p1_t).empty());

  SubgroupSearchParameters p1_k;
  p1_k.translationengleiche = false;
  p1_k.max_index = 3;
  p1_k.max_depth = 1;
  auto p1 = subgroup_paths(1, p1_k);
  REQUIRE(p1.size() > 0);
  for (const auto &path : p1)
    REQUIRE(path.subgroup == 1); // a sublattice of P1 is still P1
}

TEST_CASE("Subgroup lookup rejects invalid space groups",
          "[crystal][subgroup]") {
  REQUIRE_THROWS_AS(maximal_subgroups(0), std::out_of_range);
  REQUIRE_THROWS_AS(maximal_subgroups(231), std::out_of_range);
  REQUIRE_NOTHROW(maximal_subgroups(1));
  REQUIRE_NOTHROW(maximal_subgroups(230));
}

TEST_CASE("to_subgroup preserves the structure", "[crystal][subgroup]") {
  // Descending into a subgroup re-describes the crystal, it does not change it.
  // The cell volume scales by det(P), the unit cell holds det(P) times as many
  // atoms, and the asymmetric unit grows because orbits the parent held together
  // split under the smaller group.
  using occ::crystal::SubgroupTransform;
  using occ::crystal::to_subgroup;

  Crystal parent = acetic_acid_crystal(); // Pna2_1 (33), Z = 4
  const double parent_volume = parent.volume();
  const size_t parent_uc_atoms = parent.unit_cell_atoms().size();
  const size_t parent_asym_atoms = parent.asymmetric_unit().size();
  REQUIRE(parent.space_group().number() == 33);

  for (const auto &sub : maximal_subgroups(33)) {
    INFO("subgroup " << sub.subgroup << " index " << sub.index << " "
                     << sub.to_string());
    Crystal child = to_subgroup(parent, SubgroupTransform(sub));
    const double det = sub.basis_transform.determinant();

    REQUIRE(child.space_group().number() == sub.subgroup);
    REQUIRE(child.volume() == Catch::Approx(parent_volume * det).epsilon(1e-9));
    REQUIRE(child.unit_cell_atoms().size() ==
            std::llround(parent_uc_atoms * det));

    // the same atoms are still there, in the same numbers
    REQUIRE(child.asymmetric_unit().size() > 0);
    REQUIRE(child.unit_cell_atoms().atomic_numbers.sum() ==
            std::llround(parent.unit_cell_atoms().atomic_numbers.sum() * det));
  }

  // P2_1 (4) and Pc (7) are index-2 t-subgroups of Pna2_1: same cell, but the
  // asymmetric unit doubles because the orbit splits.
  for (int target : {4, 7}) {
    auto subs = maximal_subgroups(33, SubgroupType::Translationengleiche);
    auto it = std::find_if(subs.begin(), subs.end(),
                           [target](const MaximalSubgroup &s) {
                             return s.subgroup == target;
                           });
    REQUIRE(it != subs.end());
    Crystal child = to_subgroup(parent, SubgroupTransform(*it));
    REQUIRE(child.volume() == Catch::Approx(parent_volume));
    REQUIRE(child.asymmetric_unit().size() == 2 * parent_asym_atoms);
    REQUIRE(child.unit_cell_atoms().size() == parent_uc_atoms);
  }
}

TEST_CASE("to_subgroup preserves cartesian geometry", "[crystal][subgroup]") {
  // The strongest check: every atom of the parent unit cell must still be an
  // atom of the child, at the same place in space (up to the origin shift and
  // lattice translations).
  using occ::crystal::SubgroupTransform;
  using occ::crystal::to_subgroup;

  Crystal parent = acetic_acid_crystal();

  for (const auto &sub : maximal_subgroups(33)) {
    INFO("subgroup " << sub.subgroup << " " << sub.to_string());
    Crystal child = to_subgroup(parent, SubgroupTransform(sub));

    // the origin moved by A * p, in cartesian
    const occ::Vec3 origin =
        parent.unit_cell().direct() * sub.origin_shift;

    const auto &child_atoms = child.unit_cell_atoms();
    const auto &parent_atoms = parent.unit_cell_atoms();

    for (Eigen::Index i = 0; i < parent_atoms.size(); i++) {
      const occ::Vec3 target =
          parent.unit_cell().to_cartesian(parent_atoms.frac_pos.col(i)) - origin;

      // find it among the child's atoms, allowing a child lattice translation
      bool found = false;
      for (Eigen::Index j = 0; j < child_atoms.size() && !found; j++) {
        if (child_atoms.atomic_numbers(j) != parent_atoms.atomic_numbers(i))
          continue;
        occ::Vec3 delta =
            child.unit_cell().to_fractional(
                child.unit_cell().to_cartesian(child_atoms.frac_pos.col(j)) -
                target);
        for (int k = 0; k < 3; k++)
          delta(k) -= std::round(delta(k));
        if (child.unit_cell().to_cartesian(delta).norm() < 1e-6)
          found = true;
      }
      REQUIRE(found);
    }
  }
}

TEST_CASE("to_subgroup handles klassengleiche supercells",
          "[crystal][subgroup]") {
  using occ::crystal::SubgroupTransform;
  using occ::crystal::to_subgroup;

  Crystal parent = acetic_acid_crystal();
  auto k = maximal_subgroups(33, SubgroupType::Klassengleiche);
  REQUIRE(k.size() > 0);

  int supercells = 0;
  for (const auto &sub : k) {
    const double det = sub.basis_transform.determinant();
    if (det < 1.5)
      continue; // not a cell enlargement
    Crystal child = to_subgroup(parent, SubgroupTransform(sub));
    REQUIRE(child.volume() == Catch::Approx(parent.volume() * det));
    REQUIRE(child.unit_cell_atoms().size() ==
            std::llround(parent.unit_cell_atoms().size() * det));
    supercells++;
  }
  REQUIRE(supercells > 0);
}

// Benzene phase I: Pbca, Z = 4, Z' = 1/2. The molecule sits on an inversion
// centre, so the asymmetric unit holds only half of it (3 C + 3 H).
auto benzene_crystal() {
  const std::vector<std::string> labels = {"C1", "C2", "C3", "H1", "H2", "H3"};
  occ::IVec nums(6);
  nums << 6, 6, 6, 1, 1, 1;
  occ::Mat positions(6, 3);
  positions << -0.05690, 0.13870, -0.00540,
               -0.13350, 0.04600,  0.12640,
                0.07740, 0.09250, -0.12950,
               -0.09760, 0.24470, -0.01770,
               -0.24090, 0.07940,  0.22180,
                0.13710, 0.16310, -0.23120;
  AsymmetricUnit asym(positions.transpose(), nums, labels);
  return Crystal(asym, SpaceGroup(61),
                 occ::crystal::orthorhombic_cell(7.440, 9.550, 6.920));
}

TEST_CASE("Z' of benzene in Pbca is 1/2", "[crystal][subgroup][zprime]") {
  using occ::crystal::has_whole_molecule_asymmetric_unit;
  using occ::crystal::z_prime;

  Crystal benzene = benzene_crystal();
  REQUIRE(benzene.space_group().number() == 61);
  REQUIRE(benzene.space_group().symmetry_operations().size() == 8);
  REQUIRE(benzene.unit_cell_molecules().size() == 4);   // Z = 4
  REQUIRE(z_prime(benzene) == Catch::Approx(0.5));      // Z' = 4/8

  // the asymmetric unit is half a molecule, so it is not chemically meaningful
  REQUIRE(benzene.asymmetric_unit().size() == 6);
  REQUIRE(benzene.symmetry_unique_molecules().size() == 1);
  REQUIRE(benzene.symmetry_unique_molecules()[0].size() == 12);
  REQUIRE_FALSE(has_whole_molecule_asymmetric_unit(benzene));
}

TEST_CASE("Find the subgroup giving benzene Z' = 1",
          "[crystal][subgroup][zprime]") {
  using occ::crystal::find_subgroup_for_z_prime;
  using occ::crystal::has_whole_molecule_asymmetric_unit;
  using occ::crystal::to_subgroup;
  using occ::crystal::z_prime;
  using occ::crystal::ZPrimeSearchParameters;

  Crystal benzene = benzene_crystal();

  ZPrimeSearchParameters params; // target Z' = 1, whole molecules, t-subgroups
  auto transform = find_subgroup_for_z_prime(benzene, params);
  REQUIRE(transform.has_value());

  Crystal child = to_subgroup(benzene, *transform);

  // Z' = 1 with the whole molecule as the asymmetric unit
  REQUIRE(z_prime(child) == Catch::Approx(1.0));
  REQUIRE(has_whole_molecule_asymmetric_unit(child));
  REQUIRE(child.asymmetric_unit().size() == 12); // a whole benzene
  REQUIRE(child.symmetry_unique_molecules().size() == 1);
  REQUIRE(child.symmetry_unique_molecules()[0].size() == 12);

  // and the structure itself is untouched
  REQUIRE(child.volume() == Catch::Approx(benzene.volume()));
  REQUIRE(child.unit_cell_molecules().size() == 4); // still Z = 4
  REQUIRE(child.unit_cell_atoms().size() ==
          benzene.unit_cell_atoms().size());

  // the subgroup must have dropped the inversion centre the molecule sat on
  const auto &ops = child.space_group().symmetry_operations();
  REQUIRE(std::none_of(ops.begin(), ops.end(),
                       [](const SymmetryOperation &op) {
                         return op.rotation().isApprox(-occ::Mat3::Identity());
                       }));
}

TEST_CASE("Space group standard settings", "[crystal][subgroup][setting]") {
  // P2_1/c, P2_1/a and P2_1/n are all space group 14; only the first is the
  // standard setting, and the subgroup tables are written for the standard.
  REQUIRE(SpaceGroup(14).is_standard_setting());
  REQUIRE(SpaceGroup("P 1 21/c 1").is_standard_setting());
  REQUIRE_FALSE(SpaceGroup("P 1 21/a 1").is_standard_setting());
  REQUIRE_FALSE(SpaceGroup("P 1 21/n 1").is_standard_setting());

  REQUIRE(SpaceGroup("P 1 21/a 1").standard_setting().number() == 14);
  REQUIRE(SpaceGroup("P 1 21/a 1").standard_setting().is_standard_setting());

  // For the 24 groups with two origin choices, SpaceGroup(number) gives origin
  // choice 1 but the ITA standard -- the one the tables use -- is choice 2.
  REQUIRE_FALSE(SpaceGroup(48).is_standard_setting()); // P n n n
  REQUIRE(SpaceGroup(48).standard_setting().is_standard_setting());
  REQUIRE(SpaceGroup(48).standard_setting().number() == 48);
  REQUIRE_FALSE(SpaceGroup(70).is_standard_setting()); // F d d d

  // the standard setting is its own standard setting
  auto identity = SpaceGroup(14).standard_setting_transform();
  REQUIRE(all_close(identity.first, occ::Mat3::Identity()));
  REQUIRE(identity.second.isZero());
}

TEST_CASE("to_standard_setting preserves the structure",
          "[crystal][subgroup][setting]") {
  using occ::crystal::to_standard_setting;

  // build acetic acid's asymmetric unit in a non-standard setting of SG 14
  const std::vector<std::string> labels = {"C1", "O1"};
  occ::IVec nums(2);
  nums << 6, 8;
  occ::Mat3N pos(3, 2);
  pos << 0.1, 0.3, 0.2, 0.4, 0.15, 0.35;
  Crystal alt(AsymmetricUnit(pos, nums, labels), SpaceGroup("P 1 21/n 1"),
              occ::crystal::monoclinic_cell(8.0, 6.0, 10.0, radians(95.0)));
  REQUIRE_FALSE(alt.space_group().is_standard_setting());

  Crystal standard = to_standard_setting(alt);
  REQUIRE(standard.space_group().number() == 14);
  REQUIRE(standard.space_group().is_standard_setting());

  // same structure: same number of atoms, same volume, same cartesian geometry
  REQUIRE(standard.volume() == Catch::Approx(alt.volume()));
  REQUIRE(standard.unit_cell_atoms().size() == alt.unit_cell_atoms().size());

  for (Eigen::Index i = 0; i < alt.unit_cell_atoms().size(); i++) {
    const occ::Vec3 target = alt.unit_cell().to_cartesian(
        alt.unit_cell_atoms().frac_pos.col(i));
    bool found = false;
    for (Eigen::Index j = 0; j < standard.unit_cell_atoms().size() && !found;
         j++) {
      if (standard.unit_cell_atoms().atomic_numbers(j) !=
          alt.unit_cell_atoms().atomic_numbers(i))
        continue;
      occ::Vec3 delta = standard.unit_cell().to_fractional(
          standard.unit_cell().to_cartesian(
              standard.unit_cell_atoms().frac_pos.col(j)) -
          target);
      for (int k = 0; k < 3; k++)
        delta(k) -= std::round(delta(k));
      if (standard.unit_cell().to_cartesian(delta).norm() < 1e-6)
        found = true;
    }
    REQUIRE(found);
  }

  // already standard -> unchanged
  Crystal already = to_standard_setting(acetic_acid_crystal());
  REQUIRE(already.space_group().number() == 33);
}

TEST_CASE("Unit cell atoms carry occupancy", "[crystal][occupancy]") {
  Crystal c = acetic_acid_crystal();
  c.asymmetric_unit().occupations.setConstant(1.0);
  c.asymmetric_unit().occupations(0) = 0.25; // C1 is partially occupied

  // fractional occupancies must survive the trip through the region, not get
  // truncated to an integer
  const auto &atoms = c.unit_cell_atoms();
  REQUIRE(atoms.occupation.size() == static_cast<Eigen::Index>(atoms.size()));

  int partial = 0;
  for (Eigen::Index i = 0; i < atoms.size(); i++) {
    if (atoms.asym_idx(i) == 0) {
      REQUIRE(atoms.occupation(i) == Catch::Approx(0.25));
      partial++;
    } else {
      REQUIRE(atoms.occupation(i) == Catch::Approx(1.0));
    }
  }
  REQUIRE(partial == 4); // Pna2_1 has 4 general positions
}

TEST_CASE("Occupancy scales the structure factor", "[crystal][occupancy][powder]") {
  // One carbon at the origin in P1: F = occ * f_C(s), so |F|^2 goes as occ^2.
  auto single_carbon = [](double occupancy) {
    occ::IVec nums(1);
    nums(0) = 6;
    occ::Mat3N pos(3, 1);
    pos << 0.0, 0.0, 0.0;
    AsymmetricUnit asym(pos, nums, {"C1"});
    asym.occupations(0) = occupancy;
    return Crystal(asym, SpaceGroup(1), occ::crystal::cubic_cell(5.0));
  };

  std::vector<occ::crystal::PowderPeak> refl(1);
  refl[0].hkl = HKL{1, 0, 0};

  auto f_of = [&](double occupancy) {
    Crystal c = single_carbon(occupancy);
    refl[0].d = occ::crystal::d_spacing(refl[0].hkl, c.unit_cell());
    return std::abs(occ::crystal::structure_factors(c, refl)(0));
  };

  const double full = f_of(1.0);
  REQUIRE(full > 1.0);
  REQUIRE(f_of(0.5) == Catch::Approx(0.5 * full));
  REQUIRE(f_of(0.25) == Catch::Approx(0.25 * full));
  REQUIRE(f_of(0.0) == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("Partial occupancy changes powder intensities",
          "[crystal][occupancy][powder]") {
  Crystal full = acetic_acid_crystal();
  Crystal depleted = acetic_acid_crystal();
  // halve the occupancy of both oxygens
  depleted.asymmetric_unit().occupations(6) = 0.5;
  depleted.asymmetric_unit().occupations(7) = 0.5;

  auto a = occ::crystal::compute_powder_pattern(full, {});
  auto b = occ::crystal::compute_powder_pattern(depleted, {});

  // same reflections at the same angles ...
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); i++) {
    REQUIRE(a.peaks()[i].hkl == b.peaks()[i].hkl);
    REQUIRE(a.peaks()[i].two_theta ==
            Catch::Approx(b.peaks()[i].two_theta));
  }

  // ... but different intensities: removing scatterers must change |F|^2
  bool any_different = false;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::abs(a.peaks()[i].f_squared - b.peaks()[i].f_squared) > 1e-6)
      any_different = true;
  }
  REQUIRE(any_different);
}

TEST_CASE("AsymmetricUnit enforces its own invariant",
          "[crystal][asymmetric_unit]") {
  // The members are public, so code can build an AsymmetricUnit by
  // default-constructing it and resizing only what it cares about. That used to
  // leave occupations, charges, adps and labels empty, and consumers indexed
  // out of bounds. occupations was simply the first field to be read.
  AsymmetricUnit asym;
  asym.atomic_numbers.resize(3);
  asym.atomic_numbers << 6, 8, 1;
  asym.positions.resize(3, 3);
  asym.positions << 0.0, 0.1, 0.2, 0.0, 0.1, 0.2, 0.0, 0.1, 0.2;

  REQUIRE_FALSE(asym.is_consistent());
  REQUIRE(asym.occupations.size() == 0);
  REQUIRE(asym.charges.size() == 0);
  REQUIRE(asym.adps.cols() == 0);
  REQUIRE(asym.labels.empty());

  asym.ensure_consistent();

  REQUIRE(asym.is_consistent());
  REQUIRE(asym.occupations.size() == 3);
  REQUIRE(asym.charges.size() == 3);
  REQUIRE(asym.adps.cols() == 3);
  REQUIRE(asym.labels.size() == 3);
  // neutral defaults
  REQUIRE(asym.occupations.isApproxToConstant(1.0));
  REQUIRE(asym.charges.isZero());
  REQUIRE(asym.adps.isZero());

  // idempotent, and it must not clobber data that is already present
  asym.occupations(1) = 0.5;
  asym.charges(2) = -1.0;
  asym.ensure_consistent();
  REQUIRE(asym.occupations(1) == Catch::Approx(0.5));
  REQUIRE(asym.charges(2) == Catch::Approx(-1.0));
}

TEST_CASE("AsymmetricUnit::resize sizes every member",
          "[crystal][asymmetric_unit]") {
  AsymmetricUnit asym;
  asym.resize(4);
  REQUIRE(asym.positions.cols() == 4);
  REQUIRE(asym.atomic_numbers.size() == 4);
  REQUIRE(asym.occupations.size() == 4);
  REQUIRE(asym.charges.size() == 4);
  REQUIRE(asym.adps.cols() == 4);
  REQUIRE(asym.occupations.isApproxToConstant(1.0));
  REQUIRE(asym.charges.isZero());
}

TEST_CASE("Crystal repairs an inconsistent asymmetric unit",
          "[crystal][asymmetric_unit]") {
  // The Crystal constructor is the choke point: whatever shape the asymmetric
  // unit arrives in, the crystal must be usable.
  AsymmetricUnit asym;
  asym.atomic_numbers.resize(2);
  asym.atomic_numbers << 6, 8;
  asym.positions.resize(3, 2);
  asym.positions << 0.1, 0.3, 0.2, 0.4, 0.15, 0.35;
  REQUIRE_FALSE(asym.is_consistent());

  Crystal c(asym, SpaceGroup(1), occ::crystal::cubic_cell(6.0));
  REQUIRE(c.asymmetric_unit().is_consistent());
  REQUIRE(c.asymmetric_unit().charges.size() == 2);
  REQUIRE(c.asymmetric_unit().labels.size() == 2);

  // and everything downstream works rather than reading off the end
  REQUIRE(c.unit_cell_atoms().size() == 2);
  REQUIRE(c.unit_cell_atoms().occupation.isApproxToConstant(1.0));
  auto pattern = occ::crystal::compute_powder_pattern(c, {});
  REQUIRE(pattern.size() > 0);
}

TEST_CASE("find_subgroup_for_z_prime on a crystal that already qualifies",
          "[crystal][subgroup][zprime]") {
  // Regression: the early-return path used to hand back a default-constructed
  // SubgroupTransform, whose subgroup field defaulted to 1 (P1). Feeding that
  // to to_subgroup -- the documented usage -- destroyed the symmetry it was
  // asked to preserve, turning a perfectly good Z' = 1 structure into P1.
  using occ::crystal::find_subgroup_for_z_prime;
  using occ::crystal::to_subgroup;
  using occ::crystal::z_prime;
  using occ::crystal::ZPrimeSearchParameters;
  using occ::crystal::SubgroupTransform;

  Crystal acetic = acetic_acid_crystal(); // Pna2_1, Z' = 1, whole molecules
  REQUIRE(z_prime(acetic) == Catch::Approx(1.0));
  REQUIRE(occ::crystal::has_whole_molecule_asymmetric_unit(acetic));

  auto transform = find_subgroup_for_z_prime(acetic, ZPrimeSearchParameters{});
  REQUIRE(transform.has_value());

  // it must point at the crystal's own space group, not P1
  REQUIRE(transform->subgroup == 33);

  // and applying it must be a no-op, not a descent to P1
  Crystal child = to_subgroup(acetic, *transform);
  REQUIRE(child.space_group().number() == 33);
  REQUIRE(z_prime(child) == Catch::Approx(1.0));
  REQUIRE(child.asymmetric_unit().size() == acetic.asymmetric_unit().size());
  REQUIRE(child.volume() == Catch::Approx(acetic.volume()));

  // a default-constructed transform has no target and must fail loudly
  REQUIRE_THROWS_AS(to_subgroup(acetic, SubgroupTransform{}),
                    std::invalid_argument);
}

TEST_CASE("Powder profile does not fold peaks below the window into bin 0",
          "[crystal][powder]") {
  // Regression: the bin index was computed with static_cast<int>, which
  // truncates toward zero, so a peak just below the window mapped to bin 0
  // rather than -1 and the `bin < 0` guard never fired. Every peak below the
  // requested range was piled onto the first bin, fabricating a huge peak at
  // the left edge. Profiling a sub-range of a pattern is a normal thing to do.
  Crystal c = acetic_acid_crystal();
  auto pattern = occ::crystal::compute_powder_pattern(c, {}); // 5-50 degrees

  double below_20 = 0.0, in_20_30 = 0.0;
  for (const auto &peak : pattern.peaks()) {
    if (peak.two_theta < 20.0)
      below_20 += peak.intensity;
    else if (peak.two_theta < 30.0)
      in_20_30 += peak.intensity;
  }
  REQUIRE(below_20 > 0.0); // there is intensity below the window to leak in

  auto [x, y] = pattern.profile(20.0, 30.0, 10, 0.0);
  // Exactly the in-window intensity, and nothing more. Before the fix this sum
  // was inflated by `below_20`, all of it dumped into the first bin.
  REQUIRE(y.sum() == Catch::Approx(in_20_30));
  REQUIRE(y.sum() < in_20_30 + below_20);
}

TEST_CASE("Debye-Waller attenuates high-angle reflections",
          "[crystal][powder][adp]") {
  // Neglecting the temperature factor overestimates |F|^2, and badly: the
  // attenuation is exp(-B s^2), so it grows with scattering angle.
  Crystal c = acetic_acid_crystal();
  c.asymmetric_unit().adps.setZero();
  c.asymmetric_unit().adps.row(0).setConstant(0.05); // U11
  c.asymmetric_unit().adps.row(1).setConstant(0.05); // U22
  c.asymmetric_unit().adps.row(2).setConstant(0.05); // U33  (isotropic, U=0.05)

  occ::crystal::PowderPatternSettings with_dw;
  with_dw.two_theta_max = 90.0;
  with_dw.debye_waller = true;
  occ::crystal::PowderPatternSettings without_dw = with_dw;
  without_dw.debye_waller = false;

  auto a = occ::crystal::compute_powder_pattern(c, with_dw);
  auto b = occ::crystal::compute_powder_pattern(c, without_dw);
  REQUIRE(a.size() == b.size());

  // isotropic U: |F|^2 is scaled by exp(-2 B s^2), B = 8 pi^2 U
  const double B = 8.0 * occ::units::PI * occ::units::PI * 0.05;
  bool checked_high_angle = false;
  for (size_t i = 0; i < a.size(); i++) {
    REQUIRE(a.peaks()[i].hkl == b.peaks()[i].hkl);
    const double s2 = 1.0 / (4.0 * a.peaks()[i].d * a.peaks()[i].d);
    const double expected = std::exp(-2.0 * B * s2);
    REQUIRE(a.peaks()[i].f_squared / b.peaks()[i].f_squared ==
            Catch::Approx(expected).epsilon(1e-6));
    // attenuation must be substantial at high angle, not a rounding effect
    if (a.peaks()[i].two_theta > 70.0) {
      REQUIRE(expected < 0.75);
      checked_high_angle = true;
    }
  }
  REQUIRE(checked_high_angle);

  // and it must be inert when there are no ADPs
  Crystal plain = acetic_acid_crystal();
  auto p1 = occ::crystal::compute_powder_pattern(plain, with_dw);
  auto p2 = occ::crystal::compute_powder_pattern(plain, without_dw);
  for (size_t i = 0; i < p1.size(); i++)
    REQUIRE(p1.peaks()[i].f_squared ==
            Catch::Approx(p2.peaks()[i].f_squared));
}

TEST_CASE("Coincident reflections are merged into one peak",
          "[crystal][powder]") {
  // Silicon (Fd-3m): (333) and (511) have the same d-spacing and are one
  // observed peak at 2*theta = 94.95 degrees. Reporting them separately
  // understates it.
  occ::IVec nums(1);
  nums(0) = 14;
  occ::Mat3N pos(3, 1);
  pos << 0.125, 0.125, 0.125;
  Crystal si(AsymmetricUnit(pos, nums, {"Si1"}), SpaceGroup("F d -3 m"),
             occ::crystal::cubic_cell(5.4309));

  occ::crystal::PowderPatternSettings settings;
  settings.two_theta_max = 100.0;
  auto pattern = occ::crystal::compute_powder_pattern(si, settings);

  // 2*theta must be strictly increasing: no two peaks at the same angle
  for (size_t i = 1; i < pattern.size(); i++)
    REQUIRE(pattern.peaks()[i].two_theta >
            pattern.peaks()[i - 1].two_theta + 1e-9);

  // (333) has multiplicity 8 and (511) 24; merged they are one peak of 32
  auto it = std::find_if(pattern.peaks().begin(), pattern.peaks().end(),
                         [](const occ::crystal::PowderPeak &p) {
                           return p.multiplicity == 32;
                         });
  REQUIRE(it != pattern.peaks().end());
  REQUIRE(it->two_theta > 94.0);
  REQUIRE(it->two_theta < 96.0);
  // intensity == multiplicity * f_squared * Lp must still hold after merging
  const double lp = occ::crystal::lorentz_polarization(
      occ::units::radians(it->two_theta));
  REQUIRE(it->intensity ==
          Catch::Approx(it->multiplicity * it->f_squared * lp));
}

TEST_CASE("Powder settings are validated", "[crystal][powder]") {
  Crystal c = acetic_acid_crystal();
  using occ::crystal::compute_powder_pattern;
  using occ::crystal::PowderPatternSettings;

  auto bad = [](auto fn) {
    PowderPatternSettings s;
    fn(s);
    return s;
  };

  // the Lorentz factor diverges as 1/theta^2, so a range starting at zero lets
  // the lowest-angle reflection swamp everything
  REQUIRE_THROWS_AS(
      compute_powder_pattern(
          c, bad([](auto &s) { s.two_theta_min = 0.0; })),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      compute_powder_pattern(
          c, bad([](auto &s) { s.two_theta_min = -5.0; })),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      compute_powder_pattern(
          c, bad([](auto &s) { s.two_theta_max = 180.0; })),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      compute_powder_pattern(c, bad([](auto &s) { s.wavelength = 0.0; })),
      std::invalid_argument);

  // a wavelength in nanometres rather than Angstroms asks for an astronomical
  // number of reflections -- refuse rather than try to allocate it
  REQUIRE_THROWS_AS(
      compute_powder_pattern(c, bad([](auto &s) { s.wavelength = 0.0154; })),
      std::invalid_argument);
}

TEST_CASE("Laue multiplicities account for every reflection",
          "[crystal][powder]") {
  // The real check on the symmetry reduction: the multiplicities of the unique
  // reflections must add up to the total number of hkl in the resolution
  // sphere. Covers centred, hexagonal, cubic and triclinic lattices, none of
  // which the rest of the powder tests touch.
  struct Case {
    const char *symbol;
    UnitCell cell;
  };
  const std::vector<Case> cases{
      {"P 1", occ::crystal::triclinic_cell(5.0, 7.0, 9.0, radians(95.0),
                                           radians(102.0), radians(115.0))},
      {"P -1", occ::crystal::triclinic_cell(5.0, 7.0, 9.0, radians(80.0),
                                            radians(85.0), radians(100.0))},
      {"P 1 21/c 1", occ::crystal::monoclinic_cell(8.0, 6.0, 10.0,
                                                   radians(97.0))},
      {"P n a 21", occ::crystal::orthorhombic_cell(13.3, 4.1, 5.8)},
      {"F d -3 m", occ::crystal::cubic_cell(5.43)},
      {"P 63/m m c", occ::crystal::hexagonal_cell(3.21, 5.21)},
      {"R -3 c", occ::crystal::hexagonal_cell(4.99, 17.06)},
  };

  const double d_min = 1.2;
  for (const auto &c : cases) {
    INFO("space group " << c.symbol);
    occ::IVec nums(1);
    nums(0) = 6;
    occ::Mat3N pos = occ::Mat3N::Zero(3, 1);
    Crystal crystal(AsymmetricUnit(pos, nums, {"C1"}), SpaceGroup(c.symbol),
                    c.cell);

    auto refl = occ::crystal::unique_reflections(crystal, d_min);
    long from_multiplicity = 0;
    for (const auto &r : refl)
      from_multiplicity += r.multiplicity;

    // brute force: every hkl in the sphere
    const HKL limits = c.cell.hkl_limits(d_min);
    long counted = 0;
    for (int h = -limits.h; h <= limits.h; h++)
      for (int k = -limits.k; k <= limits.k; k++)
        for (int l = -limits.l; l <= limits.l; l++) {
          if (h == 0 && k == 0 && l == 0)
            continue;
          if (occ::crystal::d_spacing(HKL{h, k, l}, c.cell) >= d_min)
            counted++;
        }
    REQUIRE(from_multiplicity == counted);
  }
}

TEST_CASE("standard_setting carries the symmetry operations",
          "[crystal][subgroup][setting]") {
  // Regression: update_from_sgdata() rebuilt the symbol, short name and number
  // but not the symmetry operations, so standard_setting() -- which swaps the
  // gemmi pointer and calls it -- returned an object with the right name and a
  // symop list of just the identity. to_subgroup() then "reduced" the orbit
  // under a group of one element, so the asymmetric unit came back as the whole
  // unit cell and the safety check could never fire.
  //
  // These are the 24 groups where SpaceGroup(number) is not the ITA reference
  // setting (two origin choices), i.e. exactly the ones that took this path.
  const std::vector<int> origin_choice_groups{
      48,  50,  59,  68,  70,  85,  86,  88,  125, 126, 129, 130,
      133, 134, 137, 138, 141, 142, 201, 203, 222, 224, 227, 228};

  for (int n : origin_choice_groups) {
    INFO("space group " << n);
    SpaceGroup sg(n);
    REQUIRE_FALSE(sg.is_standard_setting());

    SpaceGroup standard = sg.standard_setting();
    REQUIRE(standard.is_standard_setting());
    REQUIRE(standard.number() == n);
    // the two settings describe the same group, so the order must match --
    // and must certainly not be 1
    REQUIRE(standard.symmetry_operations().size() > 1);
    REQUIRE(standard.symmetry_operations().size() ==
            sg.symmetry_operations().size());
  }

  // and every group's standard setting must have the right order
  for (int n = 1; n <= 230; n++) {
    INFO("space group " << n);
    SpaceGroup sg(n);
    REQUIRE(sg.standard_setting().symmetry_operations().size() ==
            sg.symmetry_operations().size());
  }
}

TEST_CASE("Molecular asymmetric unit keeps molecules whole",
          "[crystal][subgroup][zprime]") {
  // The asymmetric unit is a choice. Picking one representative per orbit in
  // whatever order the atoms happen to come in is valid, but it can scatter a
  // molecule across symmetry images -- so "Z' = 1 with the whole molecule in the
  // asymmetric unit" was luck rather than construction. Walking the atoms
  // molecule by molecule makes it a construction.
  using occ::crystal::find_subgroup_for_z_prime;
  using occ::crystal::has_whole_molecule_asymmetric_unit;
  using occ::crystal::to_subgroup;
  using occ::crystal::with_grouped_asymmetric_unit;
  using occ::crystal::with_molecular_asymmetric_unit;
  using occ::crystal::z_prime;
  using occ::crystal::ZPrimeSearchParameters;

  Crystal benzene = benzene_crystal(); // Pbca, Z' = 1/2

  auto transform = find_subgroup_for_z_prime(benzene, ZPrimeSearchParameters{});
  REQUIRE(transform.has_value());

  // to_subgroup is molecule-aware by default, so the contract holds without the
  // caller having to know anything
  Crystal child = to_subgroup(benzene, *transform);
  REQUIRE(z_prime(child) == Catch::Approx(1.0));
  REQUIRE(has_whole_molecule_asymmetric_unit(child));
  REQUIRE(child.asymmetric_unit().size() == 12);

  // the atom-wise choice is equally valid symmetry, and generates the same
  // unit cell -- it just isn't chemically useful
  Crystal atomwise = to_subgroup(benzene, *transform, 1e-4, false);
  REQUIRE(atomwise.space_group().number() == child.space_group().number());
  REQUIRE(atomwise.unit_cell_atoms().size() ==
          child.unit_cell_atoms().size());
  REQUIRE(atomwise.volume() == Catch::Approx(child.volume()));

  // and it can be repaired after the fact
  Crystal repaired = with_molecular_asymmetric_unit(atomwise);
  REQUIRE(has_whole_molecule_asymmetric_unit(repaired));
  REQUIRE(repaired.unit_cell_atoms().size() ==
          atomwise.unit_cell_atoms().size());
  REQUIRE(repaired.volume() == Catch::Approx(atomwise.volume()));

  // the general form: group by anything. Grouping every atom together asks for
  // as few asymmetric unit "fragments" as possible, which must still generate
  // exactly the same unit cell.
  occ::IVec one_group = occ::IVec::Zero(child.unit_cell_atoms().size());
  Crystal grouped = with_grouped_asymmetric_unit(child, one_group);
  REQUIRE(grouped.unit_cell_atoms().size() == child.unit_cell_atoms().size());

  // a mis-sized grouping is a programming error, not something to guess at
  occ::IVec wrong = occ::IVec::Zero(3);
  REQUIRE_THROWS_AS(with_grouped_asymmetric_unit(child, wrong),
                    std::invalid_argument);
}

TEST_CASE("Subgroup transforms survive a large supercell",
          "[crystal][subgroup]") {
  // The site matching used to be an all-pairs scan, quadratic in the number of
  // atoms, and the unit cell merge used a *fractional* tolerance whose physical
  // size grew with the cell -- so a supercell both took forever and silently
  // merged distinct atoms. Both are now gridded and the tolerance is a real
  // distance.
  using occ::crystal::maximal_subgroups;
  using occ::crystal::SubgroupTransform;
  using occ::crystal::SubgroupType;
  using occ::crystal::to_subgroup;

  Crystal benzene = benzene_crystal();
  const size_t n0 = benzene.unit_cell_atoms().size();

  // the largest klassengleiche supercell of Pbca that stays in Pbca.
  // Copy it: maximal_subgroups(n, type) returns the vector by value, so a
  // pointer into it dangles the moment the temporary dies.
  MaximalSubgroup biggest;
  double best_det = 0.0;
  for (const auto &s : maximal_subgroups(61, SubgroupType::Klassengleiche)) {
    const double det = s.basis_transform.determinant();
    if (s.subgroup == 61 && det > best_det) {
      biggest = s;
      best_det = det;
    }
  }
  REQUIRE(biggest.subgroup == 61);
  REQUIRE(best_det > 1.0);

  // two descents: 48 -> 336 -> 2352 atoms
  Crystal c = to_subgroup(benzene, SubgroupTransform(biggest));
  REQUIRE(c.unit_cell_atoms().size() ==
          static_cast<size_t>(std::llround(n0 * best_det)));

  Crystal c2 = to_subgroup(c, SubgroupTransform(biggest));
  REQUIRE(c2.unit_cell_atoms().size() ==
          static_cast<size_t>(std::llround(n0 * best_det * best_det)));
  REQUIRE(c2.volume() ==
          Catch::Approx(benzene.volume() * best_det * best_det));

  // no atoms lost or duplicated by the merge, at any size
  REQUIRE(c2.unit_cell_atoms().atomic_numbers.sum() ==
          std::llround(benzene.unit_cell_atoms().atomic_numbers.sum() *
                       best_det * best_det));
}

// Friedel pairs and the d-ordering
//
// 1/d^2 = h^T G* h is a quadratic form in the indices, so it is invariant
// under h -> -h whatever the metric: (hkl) and (-h-k-l) always share a
// d-spacing. Whether they are the *same face* is a point-group question, and
// the two answers disagree for the 21 non-centrosymmetric point groups. That
// mismatch is why a d-ordered surface list cannot be truncated on a count
// without risking an asymmetric Wulff construction.

TEST_CASE("Friedel mates are one form only when the group is centrosymmetric",
          "[crystal][surface][friedel]") {
  auto cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);

  SECTION("polar Pna2_1 keeps them distinct") {
    // mm2: every rotation preserves l, so (h k l) and (h k -l) are separate
    // forms. This is hemimorphism, and it is physical.
    Crystal polar(acetic_asym(), SpaceGroup(33), cell);
    REQUIRE_FALSE(occ::crystal::friedel_mate_is_equivalent(polar, {3, 0, 1}));
    REQUIRE_FALSE(occ::crystal::friedel_mate_is_equivalent(polar, {0, 0, 1}));
    // In the ab plane the 2-fold along c does map h to -h.
    REQUIRE(occ::crystal::friedel_mate_is_equivalent(polar, {1, 1, 0}));
  }

  SECTION("centrosymmetric P2_1/c merges them") {
    Crystal centro(acetic_asym(), SpaceGroup(14), cell);
    for (const auto &hkl : std::vector<occ::crystal::HKL>{
             {3, 0, 1}, {0, 0, 1}, {1, 1, 0}, {2, 1, -3}}) {
      INFO(fmt::format("({} {} {})", hkl.h, hkl.k, hkl.l));
      REQUIRE(occ::crystal::friedel_mate_is_equivalent(centro, hkl));
    }
  }
}

TEST_CASE("A Friedel pair shares its d-spacing and its Laue orbit",
          "[crystal][surface][friedel]") {
  auto cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);
  Crystal polar(acetic_asym(), SpaceGroup(33), cell);

  occ::crystal::CrystalSurfaceGenerationParameters params;
  params.d_min = 0.1;
  params.unique = true;
  params.reduced = true;
  auto surfaces = occ::crystal::generate_surfaces(polar, params);
  REQUIRE(surfaces.size() > 4);

  // Every non-centrosymmetric representative must have its mate present, at
  // the same spacing. A count-based cut between the two is what skews the
  // Wulff construction.
  size_t pairs = 0;
  for (size_t i = 0; i < surfaces.size(); i++) {
    if (occ::crystal::friedel_mate_is_equivalent(polar, surfaces[i].hkl()))
      continue;
    auto group = occ::crystal::laue_orbit_partners(polar, surfaces, i);
    REQUIRE(group.size() == 2);
    REQUIRE(group[0] == i);
    const auto a = surfaces[group[0]].hkl();
    const auto b = surfaces[group[1]].hkl();
    INFO(fmt::format("({} {} {}) vs ({} {} {})", a.h, a.k, a.l, b.h, b.k, b.l));
    REQUIRE(surfaces[group[0]].d() == Catch::Approx(surfaces[group[1]].d()));
    pairs++;
  }
  REQUIRE(pairs > 0);

  // Centrosymmetric groups have no such pairing to preserve.
  Crystal centro(acetic_asym(), SpaceGroup(14), cell);
  auto centro_surfaces = occ::crystal::generate_surfaces(centro, params);
  for (size_t i = 0; i < centro_surfaces.size(); i++)
    REQUIRE(occ::crystal::laue_orbit_partners(centro, centro_surfaces, i)
                .size() == 1);
}

TEST_CASE("Face images are the distinct R^-T hkl over the point group",
          "[crystal][surface]") {
  using occ::crystal::HKL;
  auto cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);
  auto sorted_images = [](const Crystal &c, const HKL &hkl) {
    std::vector<HKL> images;
    for (const auto &[image, symop] : occ::crystal::face_images(c, hkl))
      images.push_back(image);
    std::sort(images.begin(), images.end());
    return images;
  };

  SECTION("polar Pna2_1") {
    // mm2: a general face has four images; a face on the polar axis has only
    // itself, since its Friedel mate is another form.
    Crystal polar(acetic_asym(), SpaceGroup(33), cell);
    REQUIRE(sorted_images(polar, {1, 1, 1}) ==
            std::vector<HKL>{{-1, -1, 1}, {-1, 1, 1}, {1, -1, 1}, {1, 1, 1}});
    REQUIRE(sorted_images(polar, {0, 0, 1}) == std::vector<HKL>{{0, 0, 1}});
    REQUIRE(sorted_images(polar, {1, 0, 0}) ==
            std::vector<HKL>{{-1, 0, 0}, {1, 0, 0}});
  }

  SECTION("centrosymmetric P2_1/c") {
    // The mirror leaves every (h 0 l) face in place, so such a face has two
    // images, not four.
    Crystal centro(acetic_asym(), SpaceGroup(14), cell);
    REQUIRE(sorted_images(centro, {1, 0, -1}) ==
            std::vector<HKL>{{-1, 0, 1}, {1, 0, -1}});
    const auto images = occ::crystal::face_images(centro, {2, 1, -3});
    REQUIRE(images.size() == 4);
    for (const auto &[image, symop] : images) {
      const occ::Vec3 expected =
          symop.rotation().inverse().transpose() * occ::Vec3(2, 1, -3);
      REQUIRE(occ::Vec3(image.h, image.k, image.l).isApprox(expected));
    }
  }
}

// Two molecules half a cell apart in plane, but with their (0 0 1) centroid
// depths only 0.007 angstrom apart, so the cut between them lies far closer to
// both centroids than the fixed 1e-3 of the slab depth that the molecule and
// neighbour windows were once offset by.
auto near_degenerate_layers_crystal() {
  const std::vector<std::string> labels = {"Ne1", "Ne2"};
  occ::IVec nums(labels.size());
  occ::Mat positions(labels.size(), 3);
  for (size_t i = 0; i < labels.size(); i++) {
    nums(i) = occ::core::Element(labels[i]).atomic_number();
  }
  positions << 0.0, 0.0, 0.000, 0.5, 0.5, 0.001;
  AsymmetricUnit asym(positions.transpose(), nums, labels);
  return Crystal(asym, SpaceGroup(1),
                 occ::crystal::orthorhombic_cell(8.0, 8.0, 7.0));
}

TEST_CASE("A cut severs the same interactions at both slab boundaries",
          "[crystal][surface][cut]") {
  // The slab is a whole number of interplanar spacings deep, so a lattice
  // translation carries its lower boundary onto its upper one. Every
  // interaction severed above the slab therefore pairs with one severed below
  // it, whatever the symmetry of the crystal or the depth of the cut.
  Crystal c = near_degenerate_layers_crystal();
  const auto dimers = c.unit_cell_dimers(10.0);

  Mat3N centroids(3, c.unit_cell_molecules().size());
  {
    int i = 0;
    for (const auto &mol : c.unit_cell_molecules()) {
      centroids.col(i) = mol.centroid();
      i++;
    }
  }
  REQUIRE(centroids.cols() == 2);

  Surface surf(HKL{0, 0, 1}, c);
  const auto cuts = surf.possible_cuts(centroids);
  REQUIRE(cuts.size() == 2);

  auto total = [](const occ::crystal::SurfaceCutResult::DimerCounts &counts) {
    int n = 0;
    for (const auto &neighbours : counts) {
      for (int count : neighbours) {
        n += count;
      }
    }
    return n;
  };

  int severing_cuts = 0;
  for (double cut : cuts) {
    const auto result = surf.count_crystal_dimers_cut_by_surface(dimers, cut);
    REQUIRE(total(result.above) == total(result.below));
    // every neighbour is binned exactly once
    REQUIRE(total(result.above) + total(result.below) + total(result.slab) ==
            total(result.bulk));
    if (total(result.above) > 0) {
      severing_cuts++;
    }
  }
  // the cut between the near-degenerate pair is the one at risk, and it does
  // sever interactions rather than trivially satisfying the equality at zero
  REQUIRE(severing_cuts == 2);
}

TEST_CASE("Primitive supercell", "[crystal][supercell]") {
  AsymmetricUnit asym = acetic_asym();
  SpaceGroup sg(33);
  UnitCell cell = occ::crystal::orthorhombic_cell(13.31, 4.1, 5.75);
  Crystal acetic(asym, sg, cell);

  const HKL multiples{2, 3, 1};
  Crystal supercell = Crystal::create_primitive_supercell(acetic, multiples);

  CHECK(supercell.space_group().number() == 1);
  CHECK_THAT(supercell.unit_cell().a(),
             Catch::Matchers::WithinRel(2 * cell.a(), 1e-12));
  CHECK_THAT(supercell.unit_cell().b(),
             Catch::Matchers::WithinRel(3 * cell.b(), 1e-12));
  CHECK_THAT(supercell.unit_cell().c(),
             Catch::Matchers::WithinRel(cell.c(), 1e-12));

  // The whole point of a supercell: six times the volume holding six times the
  // atoms. Fractional coordinates are relative to the cell they are quoted in,
  // and forgetting to divide them down piles every image onto the first cell.
  const size_t copies = multiples.h * multiples.k * multiples.l;
  CHECK(supercell.unit_cell_atoms().size() ==
        copies * acetic.unit_cell_atoms().size());
  CHECK(supercell.unit_cell_molecules().size() ==
        copies * acetic.unit_cell_molecules().size());

  // Every atom of the supercell sits on an atom of the original lattice.
  const Mat3N original = acetic.to_cartesian(acetic.unit_cell_atoms().frac_pos);
  const Mat3N images =
      supercell.to_cartesian(supercell.unit_cell_atoms().frac_pos);
  for (int i = 0; i < images.cols(); i++) {
    // Reduce back into the original cell before comparing
    Vec3 fractional = acetic.to_fractional(Vec3(images.col(i)));
    fractional = fractional.array() - fractional.array().floor();
    const Vec3 position = acetic.to_cartesian(fractional);
    double closest = std::numeric_limits<double>::max();
    for (int j = 0; j < original.cols(); j++)
      closest = std::min(closest, (original.col(j) - position).norm());
    INFO("supercell atom " << i);
    CHECK(closest < 1e-8);
  }

  CHECK_THROWS(Crystal::create_primitive_supercell(acetic, {0, 1, 1}));
}

TEST_CASE("A cell without its space group's symmetry is caught",
          "[spacegroup][cell]") {
  using occ::units::radians;
  const occ::crystal::SpaceGroup tetragonal("P 43 21 2");
  const occ::crystal::UnitCell square(9.0, 9.0, 12.0, radians(90.0),
                                      radians(90.0), radians(90.0));
  const occ::crystal::UnitCell oblong(9.0, 9.9, 12.0, radians(90.0),
                                      radians(90.0), radians(90.0));
  REQUIRE(occ::crystal::cell_symmetry_mismatch(tetragonal, square) < 1e-12);
  // a != b: the four-fold swaps them, off by (b² - a²) / c²
  REQUIRE(occ::crystal::cell_symmetry_mismatch(tetragonal, oblong) ==
          Catch::Approx((9.9 * 9.9 - 81.0) / 144.0));
  REQUIRE_FALSE(occ::crystal::check_cell_symmetry(tetragonal, oblong, "test"));
  // P1 fits any cell
  REQUIRE(occ::crystal::check_cell_symmetry(occ::crystal::SpaceGroup(1), oblong,
                                            "test"));
}

TEST_CASE("Elements without bonds split calcite into its ions",
          "[crystal][bonds]") {
  using occ::units::radians;
  occ::IVec numbers(3);
  numbers << 20, 6, 8;
  occ::Mat3N frac(3, 3);
  frac << 0.0, 0.0, 0.2578, //
      0.0, 0.0, 0.0,        //
      0.0, 0.25, 0.25;
  const occ::crystal::AsymmetricUnit asym(frac, numbers, {"Ca1", "C1", "O1"});
  const occ::crystal::UnitCell cell(4.9896, 4.9896, 17.061, radians(90.0),
                                    radians(90.0), radians(120.0));
  const occ::crystal::SpaceGroup group("R -3 c:H");

  // by default Ca-O counts as a bond: one framework
  const occ::crystal::Crystal framework(asym, group, cell);
  REQUIRE(framework.unit_cell_molecules().size() < 12);

  occ::core::elements_without_bonds = {20};
  const occ::crystal::Crystal ionic(asym, group, cell);
  const auto molecules = ionic.unit_cell_molecules();
  // the same criterion the viewer and COMPACK use
  const bool ca_o_excluded = occ::core::covalently_bonded(20, 8, 2.36);
  occ::core::elements_without_bonds.clear();
  REQUIRE_FALSE(ca_o_excluded);
  REQUIRE(occ::core::covalently_bonded(20, 8, 2.36));
  // six Ca2+ and six CO3^2- in the hexagonal cell
  REQUIRE(molecules.size() == 12);
  int carbonates = 0;
  for (const auto &m : molecules)
    carbonates += m.size() == 4;
  REQUIRE(carbonates == 6);
}
