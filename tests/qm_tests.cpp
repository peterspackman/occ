#include <Eigen/Geometry>
#include <fmt/core.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <fstream>
#include <occ/core/format_matrix.h>
#include <occ/core/linear_algebra.h>
#include <occ/core/units.h>
#include <occ/core/util.h>
#include <occ/gto/gto.h>
#include <occ/gto/rotation.h>
#include <occ/qm/gradients.h>
#include <occ/qm/expectation.h>
#include <occ/qm/hf.h>
#include <occ/qm/integral_engine.h>
#include <occ/qm/integral_engine_df.h>
#include <occ/qm/localization.h>
#include <occ/qm/mo.h>
#include <occ/qm/split_ri_j.h>
#include <occ/qm/auto_aux_basis.h>
#include <occ/core/data_directory.h>
#include <occ/driver/acceleration.h>
#include <occ/driver/method_parser.h>
#include <occ/qm/fitting_basis.h>
#include <occ/qm/correlation/df_integrals.h>
#include <occ/qm/correlation/mo_integral_engine.h>
#include <occ/qm/oniom.h>
#include <occ/qm/partitioning.h>
#include <occ/qm/scf.h>
#include <occ/gto/shell.h>
#include <occ/qm/spinorbital.h>
#include <vector>
#include <numbers>

using Catch::Matchers::WithinAbs;
using occ::format_matrix;
using occ::Mat;
using occ::Mat3;
using occ::qm::HartreeFock;
using occ::qm::MolecularOrbitals;
using occ::qm::SpinorbitalKind;
using occ::util::all_close;

// Basis

TEST_CASE("AOBasis set pure spherical") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
  basis.set_pure(true);
  for (const auto &sh : basis.shells()) {
    fmt::print("{: 12.4f}\n", sh);
  }
}

TEST_CASE("AOBasis load") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(atoms, "6-31G");
  for (const auto &sh : basis.shells()) {
    fmt::print("{: 12.4f}\n", sh);
  }
}

// Density Fitting

TEST_CASE("Density Fitting H2O/6-31G J/K matrices") {
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.39839733}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  basis.set_pure(false);
  auto hf = HartreeFock(basis);
  hf.set_density_fitting_basis("def2-universal-jkfit");

  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::Restricted;

  mo.C = occ::Mat(2, 2);
  mo.C << 0.54884228, 1.21245192, 0.54884228, -1.21245192;

  occ::qm::MolecularOrbitals mo_u;
  mo_u.kind = occ::qm::SpinorbitalKind::Unrestricted;

  mo_u.C = occ::Mat(4, 2);
  occ::qm::block::a(mo_u.C) << 0.54884228, 1.21245192, 0.54884228, -1.21245192;
  occ::qm::block::b(mo_u.C) << 0.54884228, 1.21245192, 0.54884228, -1.21245192;
  mo_u.C.array() *= 0.5;
  mo_u.update_density_matrix();

  mo.Cocc = mo.C.leftCols(1);
  mo.D = mo.Cocc * mo.Cocc.transpose();
  fmt::print("D:\n{}\n", format_matrix(mo.D));

  occ::Mat Fexact(2, 2);
  Fexact << 1.50976125, 0.7301775, 0.7301775, 1.50976125;

  occ::Mat Jexact(2, 2);
  Jexact << 1.34575531, 0.89426314, 0.89426314, 1.34575531;

  occ::Mat Kexact(2, 2);
  Kexact << 1.18164378, 1.05837468, 1.05837468, 1.18164378;

  occ::qm::JKPair jk_approx = hf.compute_JK(mo);
  occ::Mat F = 2 * (jk_approx.J - jk_approx.K);
  fmt::print("Fexact\n{}\n", format_matrix(Fexact));
  fmt::print("Fapprox\n{}\n", format_matrix(F));

  fmt::print("Jexact\n{}\n", format_matrix(Jexact));
  fmt::print("Japprox\n{}\n", format_matrix(jk_approx.J));

  fmt::print("Kexact\n{}\n", format_matrix(Kexact));
  fmt::print("Kapprox\n{}\n", format_matrix(2 * jk_approx.K));
}

TEST_CASE("Split-RI-J H2/STO-3G", "[split-ri-j]") {
  // Test Split-RI-J Coulomb matrix computation using MMD
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.39839733}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  basis.set_pure(false);

  // Load auxiliary basis
  auto aux_basis = occ::gto::AOBasis::load(atoms, "def2-universal-jkfit");
  aux_basis.set_kind(basis.kind());

  // Create IntegralEngine to get shellpairs and Schwarz matrix
  occ::qm::IntegralEngine engine(basis);

  // Create Split-RI-J engine with Schwarz screening
  occ::qm::SplitRIJ split_rij(basis, aux_basis, engine.shellpairs(), engine.schwarz());

  // Create a simple density matrix
  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::Restricted;
  mo.C = occ::Mat(2, 2);
  mo.C << 0.54884228, 1.21245192, 0.54884228, -1.21245192;
  mo.Cocc = mo.C.leftCols(1);
  mo.D = mo.Cocc * mo.Cocc.transpose();

  // Compute J using Split-RI-J
  occ::Mat J_split = split_rij.coulomb(mo);

  // Expected J from exact or DF calculation
  occ::Mat Jexact(2, 2);
  Jexact << 1.34575531, 0.89426314, 0.89426314, 1.34575531;

  fmt::print("Split-RI-J test:\n");
  fmt::print("J expected:\n{}\n", format_matrix(Jexact));
  fmt::print("J (Split-RI-J):\n{}\n", format_matrix(J_split));

  // Show element-wise ratios
  occ::Mat ratio = J_split.array() / Jexact.array();
  fmt::print("Ratio (J_split / J_expected):\n{}\n", format_matrix(ratio));
  fmt::print("Mean ratio: {:.6e}\n", ratio.mean());

  // Check agreement with expected (within DF approximation error)
  double max_diff = (J_split - Jexact).cwiseAbs().maxCoeff();
  fmt::print("Max |J_split - J_expected|: {:.6e}\n", max_diff);
  REQUIRE(max_diff < 1e-3);  // DF approximation tolerance
}

TEST_CASE("IntegralEngineDF CoulombMethod comparison", "[df][split-ri-j]") {
  // Test that Traditional and SplitRIJ methods give the same result
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.39839733}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  basis.set_pure(false);

  // Load auxiliary basis
  auto aux_basis = occ::gto::AOBasis::load(atoms, "def2-universal-jkfit");
  aux_basis.set_kind(basis.kind());

  // Create IntegralEngineDF
  occ::qm::IntegralEngineDF df_engine(atoms, basis.shells(), aux_basis.shells());

  // Create MolecularOrbitals
  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::Restricted;
  mo.C = occ::Mat(2, 2);
  mo.C << 0.54884228, 1.21245192, 0.54884228, -1.21245192;
  mo.Cocc = mo.C.leftCols(1);
  mo.D = mo.Cocc * mo.Cocc.transpose();

  // Compute J using Traditional method
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::Traditional);
  occ::Mat J_traditional = df_engine.coulomb(mo);

  // Compute J using SplitRIJ method
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::SplitRIJ);
  occ::Mat J_split = df_engine.coulomb(mo);

  fmt::print("\nIntegralEngineDF CoulombMethod comparison test:\n");
  fmt::print("J (Traditional):\n{}\n", format_matrix(J_traditional));
  fmt::print("J (SplitRIJ):\n{}\n", format_matrix(J_split));

  // Show element-wise ratios
  occ::Mat ratio = J_split.array() / J_traditional.array();
  fmt::print("Ratio (SplitRIJ / Traditional):\n{}\n", format_matrix(ratio));
  fmt::print("Mean ratio: {:.6e}\n", ratio.mean());

  // Check agreement between methods
  double max_diff = (J_split - J_traditional).cwiseAbs().maxCoeff();
  fmt::print("Max |SplitRIJ - Traditional|: {:.6e}\n", max_diff);
  REQUIRE(max_diff < 1e-6);  // Should match very closely
}

TEST_CASE("Split-RI-J spherical basis H2O/def2-SVP", "[split-ri-j][spherical]") {
  // Test Split-RI-J with spherical (pure) AO and aux basis
  std::vector<occ::core::Atom> atoms{
      {8, 0.0000000, 0.0000000, 0.1173470},
      {1, 0.0000000, 0.7572150, -0.4693880},
      {1, 0.0000000, -0.7572150, -0.4693880}
  };

  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");
  basis.set_pure(true);  // Use spherical harmonics for AO basis

  auto aux_basis = occ::gto::AOBasis::load(atoms, "def2-universal-jkfit");
  aux_basis.set_kind(basis.kind());  // Match aux basis to AO basis

  const size_t nbf = basis.nbf();
  fmt::print("\nSpherical basis test: H2O/def2-SVP\n");
  fmt::print("  AO basis: {} functions (spherical)\n", nbf);
  fmt::print("  Aux basis: {} functions\n", aux_basis.nbf());

  // Create IntegralEngine for shellpairs and Schwarz
  occ::qm::IntegralEngine engine(basis);

  // Create Split-RI-J engine
  occ::qm::SplitRIJ split_rij(basis, aux_basis, engine.shellpairs(), engine.schwarz());

  // Create density matrix
  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::Restricted;
  mo.D = occ::Mat::Identity(nbf, nbf) * 0.1;

  // Compute J using Split-RI-J
  occ::Mat J_split = split_rij.coulomb(mo);

  // Compute J using traditional DF for comparison
  occ::qm::IntegralEngineDF df_engine(atoms, basis.shells(), aux_basis.shells());
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::Traditional);
  occ::Mat J_traditional = df_engine.coulomb(mo);

  double max_diff = (J_split - J_traditional).cwiseAbs().maxCoeff();
  fmt::print("  Max |Split-RI-J - Traditional|: {:.6e}\n", max_diff);

  REQUIRE(max_diff < 1e-6);  // Should match closely
}

TEST_CASE("Split-RI-J Unrestricted Li/def2-SVP", "[split-ri-j][unrestricted]") {
  // Test Split-RI-J with Unrestricted spinorbital kind
  // Li atom: 3 electrons, 2 alpha, 1 beta (doublet)
  std::vector<occ::core::Atom> atoms{{3, 0.0, 0.0, 0.0}};

  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");
  basis.set_pure(true);

  auto aux_basis = occ::gto::AOBasis::load(atoms, "def2-universal-jkfit");
  aux_basis.set_kind(basis.kind());

  const size_t nbf = basis.nbf();
  fmt::print("\nUnrestricted Split-RI-J test: Li/def2-SVP\n");
  fmt::print("  AO basis: {} functions\n", nbf);
  fmt::print("  Aux basis: {} functions\n", aux_basis.nbf());

  // Create Unrestricted MolecularOrbitals
  // For Unrestricted: D has shape (2*nbf, nbf) where top is D_alpha, bottom is D_beta
  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::Unrestricted;

  // Create simple density matrices (identity-like for testing)
  // D_alpha and D_beta should be different to test unrestricted path
  Mat D_alpha = occ::Mat::Identity(nbf, nbf) * 0.15;
  Mat D_beta = occ::Mat::Identity(nbf, nbf) * 0.05;

  // Construct the combined D matrix for Unrestricted
  mo.D = occ::Mat(2 * nbf, nbf);
  occ::qm::block::a(mo.D) = D_alpha;
  occ::qm::block::b(mo.D) = D_beta;

  // Create IntegralEngineDF and test both methods
  occ::qm::IntegralEngineDF df_engine(atoms, basis.shells(), aux_basis.shells());

  // Compute J using Traditional method
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::Traditional);
  occ::Mat J_traditional = df_engine.coulomb(mo);

  // Compute J using Split-RI-J method
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::SplitRIJ);
  occ::Mat J_split = df_engine.coulomb(mo);

  fmt::print("  J_traditional shape: ({}, {})\n", J_traditional.rows(), J_traditional.cols());
  fmt::print("  J_split shape: ({}, {})\n", J_split.rows(), J_split.cols());

  // For Unrestricted, J should have shape (2*nbf, nbf)
  REQUIRE(J_traditional.rows() == 2 * nbf);
  REQUIRE(J_traditional.cols() == nbf);
  REQUIRE(J_split.rows() == 2 * nbf);
  REQUIRE(J_split.cols() == nbf);

  // Both alpha and beta blocks should be the same J (since Coulomb depends on total density)
  double max_diff = (J_split - J_traditional).cwiseAbs().maxCoeff();
  fmt::print("  Max |Split-RI-J - Traditional|: {:.6e}\n", max_diff);

  REQUIRE(max_diff < 1e-6);

  // Verify alpha and beta blocks are equal (physics check)
  occ::Mat J_alpha = occ::qm::block::a(J_split);
  occ::Mat J_beta = occ::qm::block::b(J_split);
  double alpha_beta_diff = (J_alpha - J_beta).cwiseAbs().maxCoeff();
  fmt::print("  Max |J_alpha - J_beta|: {:.6e}\n", alpha_beta_diff);
  REQUIRE(alpha_beta_diff < 1e-12);  // Should be exactly equal
}

TEST_CASE("Split-RI-J General H2/def2-SVP", "[split-ri-j][general]") {
  // Test Split-RI-J with General (GHF) spinorbital kind
  std::vector<occ::core::Atom> atoms{
      {1, 0.0, 0.0, 0.0},
      {1, 0.0, 0.0, 1.4}  // ~0.74 Angstrom bond
  };

  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");
  basis.set_pure(true);

  auto aux_basis = occ::gto::AOBasis::load(atoms, "def2-universal-jkfit");
  aux_basis.set_kind(basis.kind());

  const size_t nbf = basis.nbf();
  fmt::print("\nGeneral Split-RI-J test: H2/def2-SVP\n");
  fmt::print("  AO basis: {} functions\n", nbf);
  fmt::print("  Aux basis: {} functions\n", aux_basis.nbf());

  // Create General MolecularOrbitals
  // For General: D has shape (2*nbf, 2*nbf)
  // Layout: [aa ab; ba bb] but for Coulomb only aa+bb matters
  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::General;

  // Create simple density matrix for testing
  // D_aa and D_bb should contribute, D_ab and D_ba should be zero for physical density
  mo.D = occ::Mat::Zero(2 * nbf, 2 * nbf);
  occ::qm::block::aa(mo.D) = occ::Mat::Identity(nbf, nbf) * 0.1;
  occ::qm::block::bb(mo.D) = occ::Mat::Identity(nbf, nbf) * 0.1;
  // ab and ba blocks remain zero

  // Create IntegralEngineDF and test both methods
  occ::qm::IntegralEngineDF df_engine(atoms, basis.shells(), aux_basis.shells());

  // Compute J using Traditional method
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::Traditional);
  occ::Mat J_traditional = df_engine.coulomb(mo);

  // Compute J using Split-RI-J method
  df_engine.set_coulomb_method(occ::qm::CoulombMethod::SplitRIJ);
  occ::Mat J_split = df_engine.coulomb(mo);

  fmt::print("  J_traditional shape: ({}, {})\n", J_traditional.rows(), J_traditional.cols());
  fmt::print("  J_split shape: ({}, {})\n", J_split.rows(), J_split.cols());

  // For General, J should have shape (2*nbf, 2*nbf)
  REQUIRE(J_traditional.rows() == 2 * nbf);
  REQUIRE(J_traditional.cols() == 2 * nbf);
  REQUIRE(J_split.rows() == 2 * nbf);
  REQUIRE(J_split.cols() == 2 * nbf);

  double max_diff = (J_split - J_traditional).cwiseAbs().maxCoeff();
  fmt::print("  Max |Split-RI-J - Traditional|: {:.6e}\n", max_diff);

  REQUIRE(max_diff < 1e-6);

  // Verify aa and bb blocks are equal (physics check)
  occ::Mat J_aa = occ::qm::block::aa(J_split);
  occ::Mat J_bb = occ::qm::block::bb(J_split);
  double aa_bb_diff = (J_aa - J_bb).cwiseAbs().maxCoeff();
  fmt::print("  Max |J_aa - J_bb|: {:.6e}\n", aa_bb_diff);
  REQUIRE(aa_bb_diff < 1e-12);  // Should be exactly equal

  // Verify off-diagonal blocks are zero
  occ::Mat J_ab = occ::qm::block::ab(J_split);
  occ::Mat J_ba = occ::qm::block::ba(J_split);
  double ab_norm = J_ab.norm();
  double ba_norm = J_ba.norm();
  fmt::print("  |J_ab|: {:.6e}, |J_ba|: {:.6e}\n", ab_norm, ba_norm);
  REQUIRE(ab_norm < 1e-12);  // Should be zero
  REQUIRE(ba_norm < 1e-12);  // Should be zero
}

TEST_CASE("Electric Field evaluation H2/STO-3G") {
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.398397}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  Mat D(2, 2);
  D.setConstant(0.301228);
  auto grid_pts = occ::Mat3N(3, 4);
  grid_pts << 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0;
  HartreeFock hf(basis);

  occ::qm::MolecularOrbitals mo;
  mo.D = D;
  mo.kind = occ::qm::SpinorbitalKind::Restricted;
  occ::Vec expected_esp = occ::Vec(4);
  expected_esp << -1.37628, -1.37628, -1.95486, -1.45387;

  auto field_values = hf.nuclear_electric_field_contribution(grid_pts);
  fmt::print("Grid points\n{}\n", format_matrix(grid_pts));
  fmt::print("Nuclear E field values:\n{}\n", format_matrix(field_values));

  auto esp = hf.electronic_electric_potential_contribution(mo, grid_pts);
  fmt::print("ESP:\n{}\n", format_matrix(esp));
  REQUIRE(all_close(esp, expected_esp, 1e-5, 1e-5));
  occ::Mat expected_efield(field_values.rows(), field_values.cols());
  occ::Mat efield;

  expected_efield << -0.592642, 0.0, 0.0, 0.0, 0.0, -0.592642, 0.0, -0.652486,
      0.26967, 0.26967, -0.0880444, -0.116878;

  double delta = 1e-8;
  occ::Mat3N efield_fd(field_values.rows(), field_values.cols());
  for (size_t i = 0; i < 3; i++) {
    auto grid_pts_d = grid_pts;
    grid_pts_d.row(i).array() += delta;
    auto esp_d = hf.electronic_electric_potential_contribution(mo, grid_pts_d);
    efield_fd.row(i) = -(esp_d - esp) / delta;
  }
  REQUIRE(all_close(efield_fd, expected_efield, 1e-5, 1e-5));
  fmt::print("Electric field FD:\n{}\n", format_matrix(efield_fd));
}

// MO Rotation

TEST_CASE("Cartesian gaussian basic rotation matrices", "[mo_rotation]") {
  Mat3 rot = Mat3::Identity(3, 3);
  auto drot = occ::gto::cartesian_gaussian_rotation_matrices(2, rot)[2];
  REQUIRE(all_close(drot, Mat::Identity(6, 6)));

  auto frot = occ::gto::cartesian_gaussian_rotation_matrices(3, rot)[3];
  REQUIRE(all_close(frot, Mat::Identity(10, 10)));
}

TEST_CASE("Water 3-21G basis set rotation energy consistency", "[basis]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "3-21G");
  basis.set_pure(false);
  fmt::print("basis.size() {}\n", basis.size());
  Mat3 rotation =
      Eigen::AngleAxisd(std::numbers::pi_v<double> / 2, occ::Vec3{0, 1, 0}).toRotationMatrix();
  fmt::print("Rotation by:\n{}\n", format_matrix(rotation));

  auto hf = HartreeFock(basis);
  occ::qm::SCF<HartreeFock> scf(hf);
  double e = scf.compute_scf_energy();

  occ::gto::AOBasis rot_basis = basis;
  rot_basis.rotate(rotation);
  auto rot_atoms = rot_basis.atoms();
  fmt::print("rot_basis.size() {}\n", rot_basis.size());
  auto hf_rot = HartreeFock(rot_basis);
  occ::qm::SCF<HartreeFock> scf_rot(hf_rot);
  double e_rot = scf_rot.compute_scf_energy();

  REQUIRE(e == Catch::Approx(e_rot));
}

occ::Mat interatomic_distances(const std::vector<occ::core::Atom> &atoms) {
  size_t natoms = atoms.size();
  occ::Mat dists(natoms, natoms);
  for (size_t i = 0; i < natoms; i++) {
    dists(i, i) = 0;
    for (size_t j = i + 1; j < natoms; j++) {
      double dx = atoms[i].x - atoms[j].x;
      double dy = atoms[i].y - atoms[j].y;
      double dz = atoms[i].z - atoms[j].z;
      dists(i, j) = sqrt(dx * dx + dy * dy + dz * dz);
      dists(j, i) = dists(i, j);
    }
  }
  return dists;
}

TEST_CASE("Water def2-tzvp MO rotation energy consistency", "[basis]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "def2-tzvp");
  basis.set_pure(true);
  Eigen::Quaterniond r(Eigen::AngleAxisd(
      0.423, Eigen::Vector3d(0.234, -0.642, 0.829).normalized()));
  Mat3 rotation = r.toRotationMatrix();

  fmt::print("Rotation by:\n{}\n", format_matrix(rotation));
  fmt::print("Distances before rotation:\n{}\n",
             format_matrix(interatomic_distances(atoms)));
  auto hf = HartreeFock(basis);

  auto rot_basis = basis;
  rot_basis.rotate(rotation);
  auto rot_atoms = rot_basis.atoms();
  auto shell2atom = rot_basis.shell_to_atom();

  fmt::print("Distances after rotation:\n{}\n",
             format_matrix(interatomic_distances(rot_atoms)));
  auto hf_rot = HartreeFock(rot_basis);
  REQUIRE(hf.nuclear_repulsion_energy() ==
          Catch::Approx(hf_rot.nuclear_repulsion_energy()));
  occ::qm::SCF<HartreeFock> scf(hf);
  double e = scf.compute_scf_energy();
  occ::qm::MolecularOrbitals mos = scf.ctx.mo;
  Mat C_occ = mos.C.leftCols(scf.ctx.n_occ);
  Mat D = C_occ * C_occ.transpose();

  mos.rotate(rot_basis, rotation);
  Mat rot_C_occ = mos.C.leftCols(scf.ctx.n_occ);
  Mat rot_D = rot_C_occ * rot_C_occ.transpose();

  double e_en = occ::qm::expectation<occ::qm::SpinorbitalKind::Restricted>(
      D, hf.compute_nuclear_attraction_matrix());
  double e_en_rot = occ::qm::expectation<occ::qm::SpinorbitalKind::Restricted>(
      rot_D, hf_rot.compute_nuclear_attraction_matrix());
  fmt::print("E_en      {}\n", e_en);
  fmt::print("E_en'     {}\n", e_en_rot);
  REQUIRE(e_en == Catch::Approx(e_en_rot));
}

// SCF

TEST_CASE("Water RHF SCF energy", "[scf]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};

  SECTION("STO-3G") {
    auto obs = occ::gto::AOBasis::load(atoms, "STO-3G");
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf);
    scf.convergence_settings.energy_threshold = 1e-8;
    double e = scf.compute_scf_energy();
    REQUIRE(e == Catch::Approx(-74.963706080054).epsilon(1e-8));
  }

  SECTION("3-21G") {
    auto obs = occ::gto::AOBasis::load(atoms, "3-21G");
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf);
    scf.convergence_settings.energy_threshold = 1e-8;
    double e = scf.compute_scf_energy();
    REQUIRE(e == Catch::Approx(-75.585325673488).epsilon(1e-8));
  }
}

TEST_CASE("Water UHF SCF energy", "[scf]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};

  SECTION("STO-3G") {
    auto obs = occ::gto::AOBasis::load(atoms, "STO-3G");
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf, SpinorbitalKind::Unrestricted);
    scf.convergence_settings.energy_threshold = 1e-8;
    double e = scf.compute_scf_energy();
    REQUIRE(e == Catch::Approx(-74.963706080054).epsilon(1e-8));
  }

  SECTION("3-21G") {
    auto obs = occ::gto::AOBasis::load(atoms, "3-21G");
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf, SpinorbitalKind::Unrestricted);
    scf.convergence_settings.energy_threshold = 1e-8;
    double e = scf.compute_scf_energy();
    REQUIRE(e == Catch::Approx(-75.585325673488).epsilon(1e-8));
  }
}

TEST_CASE("Water GHF SCF energy", "[scf]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};

  SECTION("STO-3G") {
    auto obs = occ::gto::AOBasis::load(atoms, "STO-3G");
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf, SpinorbitalKind::General);
    scf.convergence_settings.energy_threshold = 1e-8;
    double e = scf.compute_scf_energy();
    REQUIRE(e == Catch::Approx(-74.963706080054).epsilon(1e-8));
  }

  SECTION("3-21G") {
    auto obs = occ::gto::AOBasis::load(atoms, "3-21G");
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf, SpinorbitalKind::General);
    scf.convergence_settings.energy_threshold = 1e-8;
    double e = scf.compute_scf_energy();
    REQUIRE(e == Catch::Approx(-75.585325673488).epsilon(1e-8));
  }
}

TEST_CASE("Smearing functions", "[smearing]") {
  occ::qm::MolecularOrbitals mo;
  mo.energies = occ::Vec(43);

  mo.energies << -20.7759836, -1.75714997, -0.6755331, -0.47838917, -0.34397101,
      0.39919219, 0.53017716, 0.84601736, 0.91026033, 0.93422352, 0.93541066,
      1.07197252, 1.1152775, 1.74421062, 1.78568455, 1.87179641, 2.12778396,
      2.22487896, 2.41855156, 2.63997607, 2.69396251, 2.72429482, 2.94010404,
      2.99844011, 3.27233171, 3.29230622, 3.30213655, 3.40824971, 4.35313802,
      4.62532886, 5.78639639, 5.89978906, 6.07407985, 6.11565547, 6.16161542,
      6.80026627, 6.96537841, 7.04215449, 7.10247792, 7.17168709, 7.63716226,
      7.75364544, 45.00621777;

  SECTION("Fermi") {
    occ::qm::OrbitalSmearing smearing;
    smearing.sigma = 0.095;
    smearing.mu = -0.06;
    smearing.kind = occ::qm::OrbitalSmearing::Kind::Fermi;

    occ::Vec res = smearing.calculate_fermi_occupations(mo);

    occ::Vec expected(43);
    expected << 1.00000000e+00, 9.99999983e-01, 9.98467461e-01, 9.87920549e-01,
        9.52082391e-01, 7.89497886e-03, 2.00042906e-03, 7.21259277e-05,
        3.66791050e-05, 2.85019162e-05, 2.81479763e-05, 6.68591892e-06,
        4.23830834e-06, 5.64954547e-09, 3.65102304e-09, 1.47486548e-09,
        9.96552046e-11, 3.58614765e-11, 4.66927912e-12, 4.53944824e-13,
        2.57159713e-13, 1.86869380e-13, 1.92735534e-14, 1.04298300e-14,
        5.83681688e-16, 4.73001131e-16, 4.26503520e-16, 1.39580290e-16,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00;

    REQUIRE(all_close(res, expected, 1e-5, 1e-5));

    // override occupations to be exactly the right thing
    mo.occupation = expected;
    smearing.entropy = smearing.calculate_entropy(mo);
    REQUIRE(smearing.ec_entropy() == Catch::Approx(-0.06301068258742577));
  }
}

TEST_CASE("H2 smearing", "[smearing]") {
  occ::Vec expected_energies(16), expected_correlations(16), separations(16);

  expected_energies << -1.05401645, -1.10204847, -1.10241449, -1.09833917,
      -1.0429699, -0.96723086, -0.89171816, -0.82552549, -0.77490759,
      -0.74204562, -0.72385175, -0.71057038, -0.7076913, -0.70707591,
      -0.70694503, -0.70691935;

  separations << 1.0, 1.3, 1.4, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0,
      7.0, 8.0, 9.0, 10.0;

  expected_correlations << -0.02090322, -0.02916732, -0.03247401, -0.03609615,
      -0.0596489, -0.09272139, -0.13295573, -0.17469005, -0.21056677,
      -0.2356074, -0.25006385, -0.26093526, -0.2633199, -0.2638024, -0.26389139,
      -0.26390591;

  occ::Vec energies(16);

  for (int i = 0; i < separations.rows(); i++) {
    std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                       {1, separations(i), 0.0, 0.0}};
    auto obs = occ::gto::AOBasis::load(atoms, "cc-pvdz");
    obs.set_pure(true);
    HartreeFock hf(obs);
    occ::qm::SCF<HartreeFock> scf(hf);

    scf.ctx.mo.smearing.kind = occ::qm::OrbitalSmearing::Kind::Fermi;
    scf.ctx.mo.smearing.sigma = 0.095;

    energies(i) = scf.compute_scf_energy();

    REQUIRE_THAT(energies(i), WithinAbs(expected_energies(i), 1e-5));
    REQUIRE_THAT(scf.ctx.mo.smearing.ec_entropy(),
                 WithinAbs(expected_correlations(i), 1e-5));
  }
}

TEST_CASE("Integral gradients", "[integrals]") {

  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};

  auto obs = occ::gto::AOBasis::load(atoms, "STO-3G");

  occ::Vec e(obs.nbf()), occ(obs.nbf());
  e << -20.2434, -1.2673, -0.6143, -0.4545, -0.3916, 0.6029, 0.7350;
  occ::Mat D(obs.nbf(), obs.nbf()), C(obs.nbf(), obs.nbf());
  D << 2.106529, -0.447611, 0.057951, 0.091761, -0.002396, -0.027622, -0.027249,
      -0.447611, 1.974382, -0.328030, -0.521593, 0.013615, -0.038544, -0.037120,
      0.057951, -0.328030, 0.877559, 0.221255, -0.002740, -0.203698, 0.711984,
      0.091761, -0.521593, 0.221255, 1.089979, 0.021845, 0.689851, 0.111189,
      -0.002396, 0.013615, -0.002740, 0.021845, 1.999469, -0.016473, -0.004447,
      -0.027622, -0.038544, -0.203698, 0.689851, -0.016473, 0.603384, -0.189923,
      -0.027249, -0.037120, 0.711984, 0.111189, -0.004447, -0.189923, 0.606432;

  C << 0.99414, -0.23288, -0.00108, 0.10350, 0.00000, -0.13135, 0.00403,
      0.02646, 0.83484, 0.00590, -0.53804, -0.00000, 0.87498, -0.02968, 0.00228,
      0.06746, 0.51167, 0.41522, 0.00241, 0.42062, 0.82123, 0.00368, 0.10998,
      -0.32748, 0.65195, 0.02458, 0.61693, -0.54485, -0.00010, -0.00287,
      0.00682, -0.01703, 0.99969, -0.01618, 0.01142, -0.00596, 0.15957,
      -0.44585, 0.27823, 0.00000, -0.77288, 0.85930, -0.00587, 0.15700, 0.44567,
      0.28269, -0.00000, -0.81270, -0.81126;

  occ << 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0;

  occ::qm::MolecularOrbitals mo;
  mo.kind = occ::qm::SpinorbitalKind::Restricted;
  mo.D = D * 0.5;
  mo.energies = e;
  mo.occupation = occ;
  mo.C = C;

  occ::qm::IntegralEngine engine(obs);
  HartreeFock hf(obs);
  auto [J, K] = hf.compute_JK(mo);
  auto [grad, grad_k] = hf.compute_JK_gradient(mo);

  occ::Mat Xref(obs.nbf(), obs.nbf()), Yref(obs.nbf(), obs.nbf()),
      Zref(obs.nbf(), obs.nbf());

  Xref << -0.03898, -0.01702, 13.27512, 0.01153, -0.00015, -0.27938, 0.80778,
      0.00038, 0.02486, 4.61696, -0.00033, -0.00000, -0.67535, 2.04809,
      -15.50871, -7.76594, 0.06736, 0.00329, -0.00019, -2.04167, 0.14166,
      0.00312, 0.00478, 0.02816, -0.00443, 0.00035, -0.76461, 0.25917, -0.00004,
      -0.00007, -0.00084, 0.00035, 0.01086, 0.01816, -0.01219, 0.31666, 0.94311,
      1.04257, 0.92737, -0.02203, 0.31173, 0.91043, -0.92953, -2.75624,
      -1.52403, -0.30732, 0.01446, -1.08941, -0.86829;

  Yref << -0.06087, -0.02660, 0.01153, 13.28648, 0.00109, 0.77487, 0.07826,
      0.00060, 0.03938, -0.00033, 4.61698, -0.00008, 1.96012, 0.22767, 0.00312,
      0.00478, 0.02816, -0.00443, 0.00035, -0.76461, 0.25917, -15.50563,
      -7.76067, -0.01976, 0.07139, -0.00086, -0.11750, -2.24876, 0.00029,
      0.00037, 0.00035, -0.00150, 0.01734, -0.05199, -0.00127, -0.89387,
      -2.62418, 0.90500, -1.22562, 0.06155, -0.81827, -0.76975, -0.09524,
      -0.26983, -0.28513, 1.31597, 0.00142, 0.48830, -0.06852;

  Zref << 0.00159, 0.00069, -0.00015, 0.00109, 13.33186, -0.01838, -0.00387,
      -0.00002, -0.00103, -0.00000, -0.00008, 4.61356, -0.04657, -0.01053,
      -0.00004, -0.00007, -0.00084, 0.00035, 0.01086, 0.01816, -0.01219,
      0.00029, 0.00037, 0.00035, -0.00150, 0.01734, -0.05199, -0.00127,
      -15.49334, -7.74518, -0.00447, -0.00753, -0.00071, -2.30545, -2.27486,
      0.02122, 0.06226, -0.02148, 0.06149, 1.36441, 0.01937, 0.01674, 0.00458,
      0.01327, 0.01392, 0.00148, 1.34587, -0.00939, 0.00377;

  REQUIRE(all_close(grad.x, Xref, 1e-5, 1e-5));
  REQUIRE(all_close(grad.y, Yref, 1e-5, 1e-5));
  REQUIRE(all_close(grad.z, Zref, 1e-5, 1e-5));

  Xref << 0.02578, -0.06436, 1.28249, 0.09634, -0.00124, -0.09719, 0.30588,
      0.00034, -0.00791, 0.57682, 0.01804, -0.00023, -0.10010, 0.31664,
      -4.04562, -1.38240, 0.15905, 0.07964, -0.00240, -0.45088, -0.20785,
      0.00565, 0.00970, 0.01519, -0.05754, 0.00105, -0.08108, 0.03159, -0.00007,
      -0.00013, -0.00071, 0.00106, -0.01162, 0.00198, -0.00137, 0.08256,
      0.14178, 0.13574, 0.09923, -0.00230, 0.07807, 0.14131, -0.24018, -0.42145,
      -0.12875, -0.02855, 0.00147, -0.18523, -0.22229;
  Yref << 0.04098, -0.10140, 0.09628, 1.37646, 0.00895, 0.29431, 0.03805,
      0.00054, -0.01202, 0.01806, 0.59557, 0.00164, 0.30414, 0.03958, 0.00565,
      0.00970, 0.01519, -0.05754, 0.00105, -0.08108, 0.03159, -4.04016,
      -1.37206, -0.01624, 0.14585, -0.00444, -0.23608, -0.46844, 0.00054,
      0.00083, 0.00110, -0.00268, -0.01815, -0.00526, 0.00032, -0.23054,
      -0.40240, 0.09643, -0.09421, 0.00684, -0.21117, -0.13764, -0.02378,
      -0.04384, -0.02571, 0.16718, 0.00064, 0.06778, -0.01980;
  Zref << -0.00107, 0.00265, -0.00124, 0.00895, 1.74979, -0.00700, -0.00167,
      -0.00001, 0.00031, -0.00023, 0.00164, 0.66388, -0.00724, -0.00174,
      -0.00007, -0.00013, -0.00071, 0.00106, -0.01162, 0.00198, -0.00137,
      0.00054, 0.00083, 0.00110, -0.00268, -0.01815, -0.00526, 0.00032,
      -4.01780, -1.33735, 0.03156, 0.04934, -0.00034, -0.45775, -0.45243,
      0.00547, 0.00955, -0.00223, 0.00683, 0.19326, 0.00500, 0.00304, 0.00116,
      0.00209, 0.00140, 0.00064, 0.19059, -0.00122, 0.00102;

  REQUIRE(all_close(grad_k.x, Xref, 1e-5, 1e-5));
  REQUIRE(all_close(grad_k.y, Yref, 1e-5, 1e-5));
  REQUIRE(all_close(grad_k.z, Zref, 1e-5, 1e-5));

  occ::Mat3N nuc_expected(3, 3);
  nuc_expected << 1.57939, 0.91879, -2.49818, 2.54459, -2.36485, -0.17974,
      -0.06637, 0.05594, 0.01043;

  auto g = occ::qm::GradientEvaluator(hf);
  REQUIRE(all_close(g.nuclear_repulsion(), nuc_expected, 1e-5, 1e-5));

  occ::Mat3N elec_expected(3, 3);
  elec_expected << -1.55750, -0.91352, 2.47102, -2.49540, 2.32632, 0.16908,
      0.06511, -0.05501, -0.01010;
  REQUIRE(all_close(g.electronic(mo), elec_expected, 1e-4, 1e-4));

  occ::Mat3N expected_atom_gradients(3, 3);
  expected_atom_gradients << 0.02189, 0.00527, -0.02716, 0.04919, -0.03853,
      -0.01067, -0.00126, 0.00093, 0.00033;

  auto atom_gradients = g(mo);

  fmt::print("Atom gradients\n{}\n", format_matrix(atom_gradients));
  fmt::print("Difference\n{}\n",
             format_matrix(atom_gradients - expected_atom_gradients));
  REQUIRE(all_close(atom_gradients, expected_atom_gradients, 1e-4, 1e-4));
}

TEST_CASE("Oniom ethane", "[oniom]") {
  using occ::core::Atom;
  using occ::qm::SCF;
  std::vector<Atom> atoms{
      {1, 2.239513249136882, -0.007369927999015981, 1.8661035638534056},
      {6, 1.4203174061693364, -0.042518815378938354, -0.039495255174213845},
      {1, 2.205120251808141, 1.5741410315846955, -1.075820515343538},
      {1, 2.1079883802313657, -1.7629245718671818, -0.9722635783317236},
      {6, -1.4203174061693364, 0.042518815378938354, 0.039495255174213845},
      {1, -2.205120251808141, -1.5748969216358768, 1.0746866802667663},
      {1, -2.108366325256956, 1.762357654328796, 0.9733974134084954},
      {1, -2.2393242766240866, 0.00831479056299239, -1.8661035638534056}};

  Atom artificial_h1 = atoms[1];
  artificial_h1.atomic_number = 1;

  Atom artificial_h2 = atoms[4];
  artificial_h2.atomic_number = 1;

  std::vector<Atom> methane1{atoms[0], atoms[1], atoms[2], atoms[3],
                             artificial_h2};

  std::vector<Atom> methane2{artificial_h1, atoms[4], atoms[5], atoms[6],
                             atoms[7]};

  HartreeFock system_low(occ::gto::AOBasis::load(atoms, "STO-3G"));
  HartreeFock methane1_low(occ::gto::AOBasis::load(methane1, "STO-3G"));
  HartreeFock methane2_low(occ::gto::AOBasis::load(methane2, "STO-3G"));

  HartreeFock methane1_high(occ::gto::AOBasis::load(methane1, "def2-tzvp"));
  HartreeFock methane2_high(occ::gto::AOBasis::load(methane2, "def2-tzvp"));

  using Proc = SCF<HartreeFock>;
  occ::qm::Oniom<Proc, Proc> oniom{{SCF(methane1_high), SCF(methane2_high)},
                                   {SCF(methane1_low), SCF(methane2_low)},
                                   SCF(system_low)};

  fmt::print("Total energy: {}\n", oniom.compute_scf_energy());
}

TEST_CASE("Mulliken partition", "[partitioning]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};

  auto obs = occ::gto::AOBasis::load(atoms, "3-21G");

  auto hf = HartreeFock(obs);
  occ::qm::SCF<HartreeFock> scf(hf);
  double e = scf.compute_scf_energy();

  auto wfn = scf.wavefunction();

  auto charges = wfn.mulliken_charges();
  fmt::print("Charges:\n{}\n", format_matrix(charges));
  occ::Vec expected(3);
  expected << -0.724463, 0.363043, 0.361419;
  fmt::print("Expected:\n{}\n", format_matrix(expected));
  REQUIRE(all_close(expected, charges, 1e-5, 1e-5));

  auto energies = occ::qm::mulliken_partition(obs, wfn.mo, wfn.V);
  double total = occ::qm::expectation(wfn.mo.kind, wfn.mo.D, wfn.V);
  fmt::print("Partitioned energy\n{}\n", format_matrix(energies));
  REQUIRE(energies.sum() == Catch::Approx(total));
}

namespace {
occ::qm::Wavefunction water_321g_wavefunction(int charge, int multiplicity) {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  HartreeFock hf(occ::gto::AOBasis::load(atoms, "3-21G"));
  const auto kind = multiplicity == 1 ? occ::qm::SpinorbitalKind::Restricted
                                      : occ::qm::SpinorbitalKind::Unrestricted;
  occ::qm::SCF<HartreeFock> scf(hf, kind);
  scf.set_charge_multiplicity(charge, multiplicity);
  scf.convergence_settings.energy_threshold = 1e-10;
  scf.compute_scf_energy();
  return scf.wavefunction();
}
} // namespace

// Reference values from PySCF (S^1/2 P S^1/2 and the Mayer PS products on
// the same geometry and basis).
TEST_CASE("Lowdin charges", "[partitioning]") {
  SECTION("RHF water") {
    occ::Vec expected(3);
    expected << -0.4632168, 0.2312577, 0.2319591;
    REQUIRE(all_close(expected, water_321g_wavefunction(0, 1).lowdin_charges(),
                      1e-5, 1e-5));
  }
  SECTION("UHF water cation") {
    occ::Vec expected(3);
    expected << 0.2422840, 0.3770035, 0.3807125;
    REQUIRE(all_close(expected, water_321g_wavefunction(1, 2).lowdin_charges(),
                      1e-5, 1e-5));
  }
}

TEST_CASE("Mayer bond orders", "[partitioning]") {
  SECTION("RHF water") {
    const occ::Mat b = water_321g_wavefunction(0, 1).mayer_bond_orders();
    REQUIRE(b(0, 1) == Catch::Approx(0.8314385).margin(1e-5));
    REQUIRE(b(0, 2) == Catch::Approx(0.8333681).margin(1e-5));
    REQUIRE(b(1, 2) == Catch::Approx(0.0046385).margin(1e-5));
    REQUIRE(b(1, 0) == Catch::Approx(b(0, 1)));
  }
  SECTION("UHF water cation") {
    const occ::Mat b = water_321g_wavefunction(1, 2).mayer_bond_orders();
    REQUIRE(b(0, 1) == Catch::Approx(0.6641281).margin(1e-5));
    REQUIRE(b(0, 2) == Catch::Approx(0.6628677).margin(1e-5));
    REQUIRE(b(1, 2) == Catch::Approx(0.0039339).margin(1e-5));
  }
}

TEST_CASE("Shell ordering", "[shell]") {
  using occ::gto::AOBasis;
  using occ::gto::Shell;
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 1.0}};
  std::vector<Shell> shells{
      Shell(0, {1.0}, {{1.0}}, {0.0, 0.0, 0.0}),
      Shell(3, {1.0}, {{1.0}}, {0.0, 0.0, 1.0}),
  };
  auto basis = AOBasis(atoms, shells);

  auto hf = occ::qm::HartreeFock(basis);
  auto S = hf.compute_overlap_matrix();
  fmt::print("S\n{}\n", format_matrix(S.row(0)));
  fmt::print("{}\n",
             occ::util::join(occ::gto::shell_component_labels(3), ", "));
}

TEST_CASE("Wolf potential vs exact point charges", "[wolf]") {
  // Create a Na atom at origin
  std::vector<occ::core::Atom> atoms{{11, 0.0, 0.0, 0.0}};
  auto basis = occ::gto::AOBasis::load(atoms, "def2-tzvp");

  HartreeFock hf(basis);
  occ::qm::SCF<HartreeFock> scf(hf);
  scf.set_charge_multiplicity(1, 1);
  double energy = scf.compute_scf_energy();
  auto wfn = scf.wavefunction();

  // Generate cubic lattice of point charges (NaCl-like structure)
  // Lattice parameter in Bohr (~5.28, matches the wolf_test data)
  double a = 5.280025;
  std::vector<occ::core::PointCharge> point_charges;

  // Create a 14x14x14 cubic lattice centered at origin (excluding central cell)
  for (int i = -6; i <= 7; i++) {
    for (int j = -6; j <= 7; j++) {
      for (int k = -6; k <= 7; k++) {
        if (i == 0 && j == 0 && k == 0)
          continue; // Skip origin where Na is

        double x = i * a;
        double y = j * a;
        double z = k * a;

        // NaCl-like charge pattern: alternating +1/-1
        double charge = ((i + j + k) % 2 == 0) ? 1.0 : -1.0;

        point_charges.emplace_back(charge, x, y, z);
      }
    }
  }

  fmt::print("Generated {} point charges\n", point_charges.size());

  // Point charges generated successfully (verified to match wolf_test file
  // exactly)

  // Compute exact point charge interactions
  double nuc_pc = hf.nuclear_point_charge_interaction_energy(point_charges);
  Mat pc_mat = hf.compute_point_charge_interaction_matrix(point_charges);
  double elec_pc = occ::qm::expectation<occ::qm::SpinorbitalKind::Restricted>(
      wfn.mo.D, pc_mat);
  double exact_interaction = nuc_pc + 2.0 * elec_pc;

  // Compute Wolf potential approximation
  double alpha = 0.3 / 1.88973; // Convert from 1/Angstrom to 1/Bohr
  double rc = 15.0 * 1.88973;   // Cutoff in Bohr
  std::vector<double> partial_charges = {1.0}; // Na charge

  double nuc_wolf = hf.wolf_point_charge_interaction_energy(
      point_charges, partial_charges, alpha, rc);
  Mat wolf_mat = hf.compute_wolf_interaction_matrix(point_charges,
                                                    partial_charges, alpha, rc);
  double elec_wolf = occ::qm::expectation<occ::qm::SpinorbitalKind::Restricted>(
      wfn.mo.D, wolf_mat);
  double wolf_interaction = nuc_wolf + 2.0 * elec_wolf;

  fmt::print("Nuclear point charge interaction: {}\n", nuc_pc);
  fmt::print("Electronic point charge interaction (raw): {}\n", elec_pc);
  fmt::print("Electronic point charge interaction (2x): {}\n", 2.0 * elec_pc);
  fmt::print("Exact point charge interaction: {}\n", exact_interaction);
  fmt::print("Wolf nuclear interaction: {}\n", nuc_wolf);
  fmt::print("Wolf electronic interaction (raw): {}\n", elec_wolf);
  fmt::print("Wolf electronic interaction (2x): {}\n", 2.0 * elec_wolf);
  fmt::print("Wolf potential interaction: {}\n", wolf_interaction);
  fmt::print("Difference (exact - wolf): {}\n",
             exact_interaction - wolf_interaction);

  // Should match the Python test results within numerical precision
  REQUIRE(abs(exact_interaction - (-0.3309750426)) <
          1e-6); // Check exact matches Python
  REQUIRE(abs(wolf_interaction - (-0.3309782045)) <
          1e-6); // Check wolf matches Python
  REQUIRE(abs(exact_interaction - wolf_interaction) <
          1e-5); // Check they agree to μHartree
}

TEST_CASE("DF Coulomb matrix consistency") {
  // Water molecule coordinates
  std::vector<occ::core::Atom> h2o_atoms{
      {8, 0.0, 0.0, 0.0}, {1, 0.0, 1.5, 0.5}, {1, 0.0, -1.5, 0.5}};

  auto aobasis = occ::gto::AOBasis::load(h2o_atoms, "sto-3g");
  auto auxbasis = occ::gto::AOBasis::load(h2o_atoms, "def2-universal-jkfit");

  SECTION("Restricted closed-shell water") {
    // Create restricted MO with 10 electrons in 5 doubly occupied orbitals
    occ::qm::MolecularOrbitals mo_r;
    mo_r.kind = occ::qm::SpinorbitalKind::Restricted;
    mo_r.n_ao = aobasis.nbf();
    mo_r.n_alpha = 5;
    mo_r.n_beta = 5;
    mo_r.C = occ::Mat::Random(mo_r.n_ao, mo_r.n_ao);
    mo_r.update_occupied_orbitals();
    mo_r.update_density_matrix();

    // Create integral engines
    occ::qm::IntegralEngine engine(aobasis);
    occ::qm::IntegralEngineDF engine_df(h2o_atoms, aobasis.shells(),
                                        auxbasis.shells());

    // Calculate J matrices
    auto jk_nodf =
        engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Restricted, mo_r);

    // Test both direct and stored DF policies
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto j_df_direct = engine_df.coulomb(mo_r);

    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto j_df_stored = engine_df.coulomb(mo_r);

    // Debug printing for restricted case
    fmt::print("\n=== Restricted closed-shell water (5 doubly occupied) ===\n");
    fmt::print("J matrix dimensions - DF direct: {}x{}, DF stored: {}x{}, "
               "non-DF: {}x{}\n",
               j_df_direct.rows(), j_df_direct.cols(), j_df_stored.rows(),
               j_df_stored.cols(), jk_nodf.J.rows(), jk_nodf.J.cols());

    double max_diff_df = (j_df_direct - j_df_stored).array().abs().maxCoeff();
    double max_diff_nodf = (jk_nodf.J - j_df_direct).array().abs().maxCoeff();
    double max_diff_stored_nodf =
        (jk_nodf.J - j_df_stored).array().abs().maxCoeff();

    fmt::print("Max difference DF direct vs stored: {}\n", max_diff_df);
    fmt::print("Max difference non-DF vs DF direct: {}\n", max_diff_nodf);
    fmt::print("Max difference non-DF vs DF stored: {}\n",
               max_diff_stored_nodf);

    fmt::print(
        "DF direct J(0,0): {}, DF stored J(0,0): {}, non-DF J(0,0): {}\n",
        j_df_direct(0, 0), j_df_stored(0, 0), jk_nodf.J(0, 0));

    // Check that DF direct and stored give nearly identical results (very tight
    // tolerance)
    REQUIRE(all_close(j_df_direct, j_df_stored, 1e-12, 1e-14));

    // Check that DF and non-DF give similar results (relaxed tolerance for DF
    // approximation + random variations)
    REQUIRE(all_close(jk_nodf.J, j_df_direct, 1e-2, 1e-4));
  }

  SECTION("Unrestricted closed-shell water (multiplicity 1)") {
    // Create unrestricted MO with 10 electrons: 5 alpha, 5 beta (closed shell)
    occ::qm::MolecularOrbitals mo_u;
    mo_u.kind = occ::qm::SpinorbitalKind::Unrestricted;
    mo_u.n_ao = aobasis.nbf();
    mo_u.n_alpha = 5;
    mo_u.n_beta = 5;
    auto [rows, cols] =
        occ::qm::matrix_dimensions<occ::qm::SpinorbitalKind::Unrestricted>(
            mo_u.n_ao);
    mo_u.C = occ::Mat::Random(rows, cols);
    mo_u.update_occupied_orbitals();
    mo_u.update_density_matrix();

    // Create integral engines
    occ::qm::IntegralEngine engine(aobasis);
    occ::qm::IntegralEngineDF engine_df(h2o_atoms, aobasis.shells(),
                                        auxbasis.shells());

    // Calculate J matrices
    auto jk_nodf = engine.coulomb_and_exchange(
        occ::qm::SpinorbitalKind::Unrestricted, mo_u);

    // Test both direct and stored DF policies
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto j_df_direct = engine_df.coulomb(mo_u);

    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto j_df_stored = engine_df.coulomb(mo_u);

    // Debug printing for closed-shell case
    fmt::print("\n=== Closed-shell water (5α, 5β) ===\n");
    fmt::print("J matrix dimensions - DF direct: {}x{}, DF stored: {}x{}, "
               "non-DF: {}x{}\n",
               j_df_direct.rows(), j_df_direct.cols(), j_df_stored.rows(),
               j_df_stored.cols(), jk_nodf.J.rows(), jk_nodf.J.cols());

    double max_diff_df = (j_df_direct - j_df_stored).array().abs().maxCoeff();
    double max_diff_nodf = (jk_nodf.J - j_df_direct).array().abs().maxCoeff();

    double max_diff_stored_nodf =
        (jk_nodf.J - j_df_stored).array().abs().maxCoeff();

    fmt::print("Max difference DF direct vs stored: {}\n", max_diff_df);
    fmt::print("Max difference non-DF vs DF direct: {}\n", max_diff_nodf);
    fmt::print("Max difference non-DF vs DF stored: {}\n",
               max_diff_stored_nodf);

    fmt::print(
        "DF direct J(0,0): {}, DF stored J(0,0): {}, non-DF J(0,0): {}\n",
        j_df_direct(0, 0), j_df_stored(0, 0), jk_nodf.J(0, 0));

    // Check that DF direct and stored give nearly identical results (very tight
    // tolerance)
    REQUIRE(all_close(j_df_direct, j_df_stored, 1e-12, 1e-14));

    // Check that DF and non-DF give similar results (relaxed tolerance for DF
    // approximation + random variations)
    REQUIRE(all_close(jk_nodf.J, j_df_direct, 1e-2, 1e-4));
  }

  SECTION("Open-shell water (multiplicity 3)") {
    // Create unrestricted MO with 10 electrons: 6 alpha, 4 beta
    occ::qm::MolecularOrbitals mo_u;
    mo_u.kind = occ::qm::SpinorbitalKind::Unrestricted;
    mo_u.n_ao = aobasis.nbf();
    mo_u.n_alpha = 6;
    mo_u.n_beta = 4;
    auto [rows, cols] =
        occ::qm::matrix_dimensions<occ::qm::SpinorbitalKind::Unrestricted>(
            mo_u.n_ao);
    mo_u.C = occ::Mat::Random(rows, cols);
    mo_u.update_occupied_orbitals();
    mo_u.update_density_matrix();

    // Create integral engines
    occ::qm::IntegralEngine engine(aobasis);
    occ::qm::IntegralEngineDF engine_df(h2o_atoms, aobasis.shells(),
                                        auxbasis.shells());

    // Calculate J matrices
    auto jk_nodf = engine.coulomb_and_exchange(
        occ::qm::SpinorbitalKind::Unrestricted, mo_u);

    // Test both direct and stored DF policies
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto j_df_direct = engine_df.coulomb(mo_u);

    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto j_df_stored = engine_df.coulomb(mo_u);

    // Debug printing for open-shell case
    fmt::print("\n=== Open-shell water (6α, 4β) ===\n");
    fmt::print("J matrix dimensions - DF direct: {}x{}, DF stored: {}x{}, "
               "non-DF: {}x{}\n",
               j_df_direct.rows(), j_df_direct.cols(), j_df_stored.rows(),
               j_df_stored.cols(), jk_nodf.J.rows(), jk_nodf.J.cols());

    double max_diff_df = (j_df_direct - j_df_stored).array().abs().maxCoeff();
    double max_diff_nodf = (jk_nodf.J - j_df_direct).array().abs().maxCoeff();

    double max_diff_stored_nodf =
        (jk_nodf.J - j_df_stored).array().abs().maxCoeff();

    fmt::print("Max difference DF direct vs stored: {}\n", max_diff_df);
    fmt::print("Max difference non-DF vs DF direct: {}\n", max_diff_nodf);
    fmt::print("Max difference non-DF vs DF stored: {}\n",
               max_diff_stored_nodf);

    fmt::print(
        "DF direct J(0,0): {}, DF stored J(0,0): {}, non-DF J(0,0): {}\n",
        j_df_direct(0, 0), j_df_stored(0, 0), jk_nodf.J(0, 0));

    // Check that DF direct and stored give nearly identical results (very tight
    // tolerance)
    REQUIRE(all_close(j_df_direct, j_df_stored, 1e-12, 1e-14));

    // Check that DF and non-DF give similar results (relaxed tolerance for DF
    // approximation + random variations)
    REQUIRE(all_close(jk_nodf.J, j_df_direct, 1e-2, 1e-4));
  }

  SECTION("General Hartree-Fock closed-shell water") {
    // Create general MO with 10 electrons: complex spinors
    occ::qm::MolecularOrbitals mo_g;
    mo_g.kind = occ::qm::SpinorbitalKind::General;
    mo_g.n_ao = aobasis.nbf();
    mo_g.n_alpha =
        5; // In GHF, n_alpha is used for total number of occupied spinors
    mo_g.n_beta = 0; // Not used in GHF
    auto [rows, cols] =
        occ::qm::matrix_dimensions<occ::qm::SpinorbitalKind::General>(
            mo_g.n_ao);
    mo_g.C = occ::Mat::Random(rows, cols);
    mo_g.update_occupied_orbitals();
    mo_g.update_density_matrix();

    // Create integral engines
    occ::qm::IntegralEngine engine(aobasis);
    occ::qm::IntegralEngineDF engine_df(h2o_atoms, aobasis.shells(),
                                        auxbasis.shells());

    // Calculate J matrices
    auto jk_nodf =
        engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::General, mo_g);

    // Test both direct and stored DF policies
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto j_df_direct = engine_df.coulomb(mo_g);

    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto j_df_stored = engine_df.coulomb(mo_g);

    // Debug printing for general case
    fmt::print("\n=== General HF water (5 occupied spinors) ===\n");
    fmt::print("J matrix dimensions - DF direct: {}x{}, DF stored: {}x{}, "
               "non-DF: {}x{}\n",
               j_df_direct.rows(), j_df_direct.cols(), j_df_stored.rows(),
               j_df_stored.cols(), jk_nodf.J.rows(), jk_nodf.J.cols());

    double max_diff_df = (j_df_direct - j_df_stored).array().abs().maxCoeff();
    double max_diff_nodf = (jk_nodf.J - j_df_direct).array().abs().maxCoeff();
    double max_diff_stored_nodf =
        (jk_nodf.J - j_df_stored).array().abs().maxCoeff();

    fmt::print("Max difference DF direct vs stored: {}\n", max_diff_df);
    fmt::print("Max difference non-DF vs DF direct: {}\n", max_diff_nodf);
    fmt::print("Max difference non-DF vs DF stored: {}\n",
               max_diff_stored_nodf);

    fmt::print(
        "DF direct J(0,0): {}, DF stored J(0,0): {}, non-DF J(0,0): {}\n",
        j_df_direct(0, 0), j_df_stored(0, 0), jk_nodf.J(0, 0));

    // Check that DF direct and stored give nearly identical results (very tight
    // tolerance)
    REQUIRE(all_close(j_df_direct, j_df_stored, 1e-12, 1e-14));

    // Check that DF and non-DF give similar results (relaxed tolerance for DF
    // approximation + random variations)
    REQUIRE(all_close(jk_nodf.J, j_df_direct, 1e-2, 1e-4));

    // Exchange: the direct kernel symmetrises each spin block at the end, the
    // stored one does not; random spinors are spin-mixed, so ab/ba are filled
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto k_df_direct = engine_df.exchange(mo_g);
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto k_df_stored = engine_df.exchange(mo_g);
    fmt::print("Max difference K DF direct vs stored: {}\n",
               (k_df_direct - k_df_stored).array().abs().maxCoeff());
    REQUIRE(all_close(k_df_direct, k_df_stored, 1e-10, 1e-12));
  }

  SECTION("General Hartree-Fock open-shell water") {
    // Create general MO with 10 electrons: complex spinors, open-shell-like
    occ::qm::MolecularOrbitals mo_g;
    mo_g.kind = occ::qm::SpinorbitalKind::General;
    mo_g.n_ao = aobasis.nbf();
    mo_g.n_alpha =
        6;           // 6 occupied spinors (can be fractionally occupied in GHF)
    mo_g.n_beta = 0; // Not used in GHF
    auto [rows, cols] =
        occ::qm::matrix_dimensions<occ::qm::SpinorbitalKind::General>(
            mo_g.n_ao);
    mo_g.C = occ::Mat::Random(rows, cols);
    mo_g.update_occupied_orbitals();
    mo_g.update_density_matrix();

    // Create integral engines
    occ::qm::IntegralEngine engine(aobasis);
    occ::qm::IntegralEngineDF engine_df(h2o_atoms, aobasis.shells(),
                                        auxbasis.shells());

    // Calculate J matrices
    auto jk_nodf =
        engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::General, mo_g);

    // Test both direct and stored DF policies
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto j_df_direct = engine_df.coulomb(mo_g);

    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto j_df_stored = engine_df.coulomb(mo_g);

    // Debug printing for general open-shell case
    fmt::print("\n=== General HF open-shell water (6 occupied spinors) ===\n");
    fmt::print("J matrix dimensions - DF direct: {}x{}, DF stored: {}x{}, "
               "non-DF: {}x{}\n",
               j_df_direct.rows(), j_df_direct.cols(), j_df_stored.rows(),
               j_df_stored.cols(), jk_nodf.J.rows(), jk_nodf.J.cols());

    double max_diff_df = (j_df_direct - j_df_stored).array().abs().maxCoeff();
    double max_diff_nodf = (jk_nodf.J - j_df_direct).array().abs().maxCoeff();
    double max_diff_stored_nodf =
        (jk_nodf.J - j_df_stored).array().abs().maxCoeff();

    fmt::print("Max difference DF direct vs stored: {}\n", max_diff_df);
    fmt::print("Max difference non-DF vs DF direct: {}\n", max_diff_nodf);
    fmt::print("Max difference non-DF vs DF stored: {}\n",
               max_diff_stored_nodf);

    fmt::print(
        "DF direct J(0,0): {}, DF stored J(0,0): {}, non-DF J(0,0): {}\n",
        j_df_direct(0, 0), j_df_stored(0, 0), jk_nodf.J(0, 0));

    // Check that DF direct and stored give nearly identical results (very tight
    // tolerance)
    REQUIRE(all_close(j_df_direct, j_df_stored, 1e-12, 1e-14));

    // Check that DF and non-DF give similar results (relaxed tolerance for DF
    // approximation + random variations)
    REQUIRE(all_close(jk_nodf.J, j_df_direct, 1e-2, 1e-4));

    // Exchange: the direct kernel symmetrises each spin block at the end, the
    // stored one does not; random spinors are spin-mixed, so ab/ba are filled
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Direct);
    auto k_df_direct = engine_df.exchange(mo_g);
    engine_df.set_integral_policy(occ::qm::IntegralEngineDF::Stored);
    auto k_df_stored = engine_df.exchange(mo_g);
    fmt::print("Max difference K DF direct vs stored: {}\n",
               (k_df_direct - k_df_stored).array().abs().maxCoeff());
    REQUIRE(all_close(k_df_direct, k_df_stored, 1e-10, 1e-12));
  }
}

TEST_CASE("Four-center integrals tensor validation", "[integrals]") {
  // Water molecule for HF/3-21G test
  std::vector<occ::core::Atom> atoms{
      {8, 0.0, 0.0, 0.0},          // O
      {1, 0.0, 1.81056, 0.0},      // H
      {1, 1.82309, -0.453385, 0.0} // H
  };

  auto basis = occ::gto::AOBasis::load(atoms, "3-21G");
  occ::qm::IntegralEngine engine(basis);

  // Run HF to get converged density matrix
  HartreeFock hf(basis);
  occ::qm::SCF scf(hf);
  double energy = scf.compute_scf_energy();

  REQUIRE(scf.ctx.converged);

  const auto &mo = scf.ctx.mo;

  // Get K matrix from existing implementation
  auto jk = hf.compute_JK(mo);
  const auto &K_reference = jk.K;

  // Get AO integrals tensor from our new method
  auto ao_tensor = engine.four_center_integrals_tensor();

  // Debug: Check density matrix properties
  INFO("mo.D trace: " << mo.D.trace());
  INFO("mo.D(0,0): " << mo.D(0, 0));

  // Manually compute K matrix using symmetry-aware access
  // The AO tensor uses 8-fold symmetry storage, so we need to use the helper
  // function
  const size_t n_ao = basis.nbf();

  // Check a few sample AO integrals to see if they look reasonable
  INFO("Sample AO integrals:");
  INFO("(0,0|0,0): " << engine.get_integral_8fold_symmetry(ao_tensor, 0, 0, 0,
                                                           0, n_ao));
  INFO("(0,1|0,1): " << engine.get_integral_8fold_symmetry(ao_tensor, 0, 1, 0,
                                                           1, n_ao));
  INFO("(1,0|1,0): " << engine.get_integral_8fold_symmetry(ao_tensor, 1, 0, 1,
                                                           0, n_ao));
  Mat K_manual = Mat::Zero(n_ao, n_ao);

  // Exchange matrix: K[μν] = D[ρσ] * (μρ|νσ)
  // Use helper function to access integrals with proper symmetry handling
  for (size_t mu = 0; mu < n_ao; ++mu) {
    for (size_t nu = 0; nu < n_ao; ++nu) {
      for (size_t rho = 0; rho < n_ao; ++rho) {
        for (size_t sigma = 0; sigma < n_ao; ++sigma) {
          // Get the integral value using 8-fold symmetry helper
          double integral_val = engine.get_integral_8fold_symmetry(
              ao_tensor, mu, rho, nu, sigma, n_ao);
          K_manual(mu, nu) += mo.D(rho, sigma) * integral_val;
        }
      }
    }
  }

  // Compare matrices
  INFO("Reference K matrix:");
  INFO(format_matrix(K_reference));
  INFO("Manual K matrix:");
  INFO(format_matrix(K_manual));
  INFO("Diff:");
  INFO(format_matrix(K_manual - K_reference));

  // Check that matrices are close
  REQUIRE(all_close(K_reference, K_manual, 1e-10, 1e-10));
}

TEST_CASE("MolecularOrbitals num_electrons", "[mo]") {
  occ::qm::MolecularOrbitals mo;
  mo.n_ao = 10;

  SECTION("Restricted: 2 * n_alpha") {
    mo.kind = SpinorbitalKind::Restricted;
    mo.n_alpha = 5;
    mo.n_beta = 5;
    REQUIRE(mo.num_electrons() == 10);

    mo.n_alpha = 3;
    REQUIRE(mo.num_electrons() == 6);
  }

  SECTION("Unrestricted: n_alpha + n_beta") {
    mo.kind = SpinorbitalKind::Unrestricted;
    mo.n_alpha = 5;
    mo.n_beta = 5;
    REQUIRE(mo.num_electrons() == 10);

    mo.n_alpha = 6;
    mo.n_beta = 4;
    REQUIRE(mo.num_electrons() == 10);

    mo.n_alpha = 7;
    mo.n_beta = 3;
    REQUIRE(mo.num_electrons() == 10);
  }

  SECTION("General: n_alpha stores total") {
    mo.kind = SpinorbitalKind::General;
    mo.n_alpha = 10;
    mo.n_beta = 0;
    REQUIRE(mo.num_electrons() == 10);

    mo.n_alpha = 5;
    REQUIRE(mo.num_electrons() == 5);
  }
}

TEST_CASE("AOBasis nuclear charge calculations", "[basis]") {
  // Water molecule
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0},
                                     {1, 0.0, 1.5, 0.0},
                                     {1, 0.0, -1.5, 0.0}};

  auto basis = occ::gto::AOBasis::load(atoms, "STO-3G");

  SECTION("total_nuclear_charge sums atomic numbers") {
    // O(8) + H(1) + H(1) = 10
    REQUIRE(basis.total_nuclear_charge() == 10);
  }

  SECTION("effective_nuclear_charge without ECPs") {
    // No ECPs, so effective = total
    REQUIRE(basis.total_ecp_electrons() == 0);
    REQUIRE(basis.effective_nuclear_charge() == 10);
  }

  SECTION("effective_nuclear_charge with ECPs") {
    // Simulate ECP electrons (e.g., if O had a 2-electron core ECP)
    std::vector<int> ecp_electrons = {2, 0, 0}; // 2 electrons from O core
    basis.set_ecp_electrons(ecp_electrons);
    REQUIRE(basis.total_ecp_electrons() == 2);
    REQUIRE(basis.effective_nuclear_charge() == 8); // 10 - 2
  }
}

TEST_CASE("Charge calculation from basis and MO", "[charge]") {
  // Water molecule - neutral system
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0},
                                     {1, 0.0, 1.5, 0.0},
                                     {1, 0.0, -1.5, 0.0}};

  auto basis = occ::gto::AOBasis::load(atoms, "STO-3G");

  SECTION("Neutral water") {
    occ::qm::MolecularOrbitals mo;
    mo.kind = SpinorbitalKind::Restricted;
    mo.n_alpha = 5; // 10 electrons total
    mo.n_beta = 5;

    int charge = basis.effective_nuclear_charge() - static_cast<int>(mo.num_electrons());
    REQUIRE(charge == 0); // Neutral
  }

  SECTION("Water cation (+1)") {
    occ::qm::MolecularOrbitals mo;
    mo.kind = SpinorbitalKind::Unrestricted;
    mo.n_alpha = 5;
    mo.n_beta = 4; // 9 electrons

    int charge = basis.effective_nuclear_charge() - static_cast<int>(mo.num_electrons());
    REQUIRE(charge == 1); // +1 cation
  }

  SECTION("Water anion (-1)") {
    occ::qm::MolecularOrbitals mo;
    mo.kind = SpinorbitalKind::Restricted;
    mo.n_alpha = 6; // 12 electrons (hypothetical)

    int charge = basis.effective_nuclear_charge() - static_cast<int>(mo.num_electrons());
    REQUIRE(charge == -2); // Dianion with 12 electrons
  }
}

TEST_CASE("Electric potential MMD vs libcint", "[esp][mmd]") {
  // Water molecule
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.116868},
                                     {1, 0.0, 0.763239, -0.467473},
                                     {1, 0.0, -0.763239, -0.467473}};

  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");

  // Run SCF to get MO
  HartreeFock hf(basis);
  occ::qm::SCF<HartreeFock> scf(hf);
  scf.convergence_settings.energy_threshold = 1e-8;
  double e = scf.compute_scf_energy();
  REQUIRE(e < -74.0);  // Sanity check - energy should be reasonable

  const auto &mo = scf.ctx.mo;

  // Generate test grid points around molecule
  occ::Mat3N points(3, 20);
  for (int i = 0; i < 20; i++) {
    double theta = 2.0 * std::numbers::pi_v<double> * i / 20.0;
    double r = 3.0;  // 3 Bohr from origin
    points(0, i) = r * std::cos(theta);
    points(1, i) = r * std::sin(theta);
    points(2, i) = 0.5 * std::sin(2 * theta);  // Some z variation
  }

  occ::qm::IntegralEngine engine(atoms, basis.shells());

  SECTION("RHF ESP comparison") {
    occ::Vec pot_libcint = engine.electric_potential(mo, points);
    occ::Vec pot_mmd = engine.electric_potential_mmd(mo, points);

    double max_diff = (pot_libcint - pot_mmd).cwiseAbs().maxCoeff();
    fmt::print("ESP comparison (RHF):\n");
    fmt::print("  Max difference: {:.6e}\n", max_diff);
    fmt::print("  Sample values:\n");
    for (int i = 0; i < 5; i++) {
      fmt::print("    pt {}: libcint={:.10f}, mmd={:.10f}, diff={:.6e}\n",
                 i, pot_libcint(i), pot_mmd(i), pot_libcint(i) - pot_mmd(i));
    }

    REQUIRE(max_diff < 1e-10);
  }

  SECTION("UHF ESP comparison") {
    // Run UHF SCF
    HartreeFock hf_uhf(basis);
    occ::qm::SCF<HartreeFock> scf_uhf(hf_uhf, SpinorbitalKind::Unrestricted);
    scf_uhf.convergence_settings.energy_threshold = 1e-8;
    scf_uhf.compute_scf_energy();
    const auto &mo_uhf = scf_uhf.ctx.mo;

    occ::Vec pot_libcint = engine.electric_potential(mo_uhf, points);
    occ::Vec pot_mmd = engine.electric_potential_mmd(mo_uhf, points);

    double max_diff = (pot_libcint - pot_mmd).cwiseAbs().maxCoeff();
    fmt::print("ESP comparison (UHF):\n");
    fmt::print("  Max difference: {:.6e}\n", max_diff);

    REQUIRE(max_diff < 1e-10);
  }
}

TEST_CASE("Auto auxiliary basis generation", "[auto-aux]") {
  // Water molecule
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.116868},
                                     {1, 0.0, 0.763239, -0.467473},
                                     {1, 0.0, -0.763239, -0.467473}};

  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");
  basis.set_pure(false);

  SECTION("Basic generation") {
    auto result = occ::qm::generate_auto_aux(basis, 1e-4);

    fmt::print("\nAuto auxiliary basis generation test:\n");
    fmt::print("  AO basis: def2-SVP ({} functions)\n", basis.nbf());
    fmt::print("  Generated aux basis: {} functions\n", result.aux_basis.nbf());
    fmt::print("  Time: {:.3f}s\n", result.time_seconds);

    fmt::print("\n  Candidates by L:\n");
    for (const auto& [L, n] : result.candidates_per_l) {
      fmt::print("    L={}: {} candidates\n", L, n);
    }

    fmt::print("\n  Selected by L:\n");
    for (const auto& [L, n] : result.selected_per_l) {
      fmt::print("    L={}: {} selected\n", L, n);
    }

    // Basic sanity checks
    REQUIRE(result.aux_basis.nbf() > 0);
    REQUIRE(result.aux_basis.size() > 0);
    REQUIRE(result.time_seconds > 0);
  }

  SECTION("Threshold affects size") {
    auto result_tight = occ::qm::generate_auto_aux(basis, 1e-7);
    auto result_loose = occ::qm::generate_auto_aux(basis, 1e-3);

    fmt::print("\nThreshold comparison:\n");
    fmt::print("  1e-7 threshold: {} aux functions\n", result_tight.aux_basis.nbf());
    fmt::print("  1e-3 threshold: {} aux functions\n", result_loose.aux_basis.nbf());

    // Tighter threshold should give at least as many functions
    REQUIRE(result_tight.aux_basis.nbf() >= result_loose.aux_basis.nbf());
  }

  SECTION("Can use with DF-HF") {
    auto result = occ::qm::generate_auto_aux(basis, 1e-4);

    // Create DF engine with auto-generated aux basis
    occ::qm::IntegralEngineDF df_engine(atoms, basis.shells(),
                                         result.aux_basis.shells());

    // Create MolecularOrbitals
    occ::qm::MolecularOrbitals mo;
    mo.kind = occ::qm::SpinorbitalKind::Restricted;
    mo.n_ao = basis.nbf();
    mo.n_alpha = 5;  // Water: 10 electrons, 5 doubly occupied
    mo.n_beta = 5;
    mo.C = occ::Mat::Identity(mo.n_ao, mo.n_ao);
    mo.update_occupied_orbitals();
    mo.update_density_matrix();

    // Compute Coulomb matrix - should work without errors
    auto J_auto = df_engine.coulomb(mo);

    fmt::print("\nDF with auto aux basis:\n");
    fmt::print("  J matrix norm: {:.6f}\n", J_auto.norm());
    fmt::print("  J(0,0): {:.6f}\n", J_auto(0, 0));

    REQUIRE(J_auto.norm() > 0);
    REQUIRE(J_auto.rows() == static_cast<int>(basis.nbf()));
  }

  SECTION("HartreeFock with 'auto' string") {
    // Test the set_density_fitting_basis("auto") API
    HartreeFock hf(basis);
    hf.set_density_fitting_basis("auto");

    // Create MolecularOrbitals
    occ::qm::MolecularOrbitals mo;
    mo.kind = occ::qm::SpinorbitalKind::Restricted;
    mo.n_ao = basis.nbf();
    mo.n_alpha = 5;  // Water: 10 electrons, 5 doubly occupied
    mo.n_beta = 5;
    mo.C = occ::Mat::Identity(mo.n_ao, mo.n_ao);
    mo.update_occupied_orbitals();
    mo.update_density_matrix();

    // Compute J - should work without errors
    auto J = hf.compute_J(mo);

    fmt::print("\nHartreeFock with 'auto' df-basis:\n");
    fmt::print("  J matrix norm: {:.6f}\n", J.norm());

    REQUIRE(J.norm() > 0);
    REQUIRE(J.rows() == static_cast<int>(basis.nbf()));
  }
}

#ifndef OCC_DATA_DIR
#define OCC_DATA_DIR "share"
#endif

using occ::qm::FittingKind;
using occ::qm::resolve_fitting_basis;

TEST_CASE("resolve_fitting_basis maps orbital basis to auxiliary basis",
          "[fitting_basis]") {
  // Point the resolver at the in-tree share/ so the test is independent of how
  // OCC_DATA_PATH is set in the environment.
  occ::set_data_directory(OCC_DATA_DIR);

  SECTION("correlation fitting picks the matched RIFIT basis") {
    REQUIRE(resolve_fitting_basis("cc-pvdz", FittingKind::Correlation) ==
            "cc-pvdz-rifit");
    REQUIRE(resolve_fitting_basis("cc-pvtz", FittingKind::Correlation) ==
            "cc-pvtz-rifit");
    REQUIRE(resolve_fitting_basis("cc-pvqz", FittingKind::Correlation) ==
            "cc-pvqz-rifit");
    REQUIRE(resolve_fitting_basis("def2-svp", FittingKind::Correlation) ==
            "def2-svp-rifit");
    REQUIRE(resolve_fitting_basis("def2-tzvp", FittingKind::Correlation) ==
            "def2-tzvp-rifit");
    REQUIRE(resolve_fitting_basis("def2-tzvpp", FittingKind::Correlation) ==
            "def2-tzvpp-rifit");
  }

  SECTION("every matched RIFIT basis covers H-Ar") {
    std::vector<occ::core::Atom> atoms;
    for (int z = 1; z <= 18; z++)
      atoms.push_back({z, 0.0, 0.0, 2.0 * z});
    for (const auto *orbital : {"cc-pvdz", "cc-pvtz", "cc-pvqz", "def2-svp",
                                "def2-tzvp", "def2-tzvpp"}) {
      const auto aux = resolve_fitting_basis(orbital, FittingKind::Correlation);
      CAPTURE(aux);
      REQUIRE_NOTHROW(occ::gto::AOBasis::load(atoms, aux));
    }
  }

  SECTION("matching is case-insensitive") {
    REQUIRE(resolve_fitting_basis("cc-pVTZ", FittingKind::Correlation) ==
            "cc-pvtz-rifit");
    REQUIRE(resolve_fitting_basis("DEF2-TZVP", FittingKind::Correlation) ==
            "def2-tzvp-rifit");
  }

  SECTION("JK fitting uses a matched basis where available, else universal") {
    REQUIRE(resolve_fitting_basis("cc-pvtz", FittingKind::JK) ==
            "cc-pvtz-jkfit");
    // def2-tzvp has no explicit jk entry -> the universal default
    REQUIRE(resolve_fitting_basis("def2-tzvp", FittingKind::JK) ==
            "def2-universal-jkfit");
  }

  SECTION("unknown orbital basis falls back to the defaults") {
    REQUIRE(resolve_fitting_basis("6-31g", FittingKind::JK) ==
            "def2-universal-jkfit");
    REQUIRE(resolve_fitting_basis("6-31g", FittingKind::Correlation) ==
            "def2-tzvp-rifit");
  }
}

using occ::driver::MethodKind;
using occ::driver::method_kind_from_string;
using occ::driver::parse_method_string;

TEST_CASE("parse_method_string splits dispersion and classifies kind",
          "[method_parser]") {
  SECTION("dispersion suffixes are split off the base") {
    auto pbe = parse_method_string("pbe-d4");
    REQUIRE(pbe.base_method == "pbe");
    REQUIRE(pbe.dispersion == "d4");
    REQUIRE(pbe.kind == MethodKind::DFT);

    auto b3lyp = parse_method_string("b3lyp-xdm");
    REQUIRE(b3lyp.base_method == "b3lyp");
    REQUIRE(b3lyp.dispersion == "xdm");
    REQUIRE(b3lyp.kind == MethodKind::DFT);

    auto plain = parse_method_string("pbe");
    REQUIRE(plain.base_method == "pbe");
    REQUIRE(plain.dispersion.empty());
  }

  SECTION("dispersion baked into a functional name is preserved") {
    // "-d" is not a recognised dispersion suffix, so it stays in the base.
    auto b97d = parse_method_string("b97-d");
    REQUIRE(b97d.base_method == "b97-d");
    REQUIRE(b97d.dispersion.empty());
    REQUIRE(b97d.kind == MethodKind::DFT);
  }

  SECTION("method families are classified") {
    REQUIRE(method_kind_from_string("hf") == MethodKind::HF);
    REQUIRE(method_kind_from_string("uhf") == MethodKind::HF);
    REQUIRE(method_kind_from_string("ghf") == MethodKind::HF);
    REQUIRE(method_kind_from_string("mp2") == MethodKind::MP2);
    REQUIRE(method_kind_from_string("ump2") == MethodKind::MP2);
    REQUIRE(method_kind_from_string("ccsd") == MethodKind::CCSD);
    REQUIRE(method_kind_from_string("uccsd") == MethodKind::CCSD);
    REQUIRE(method_kind_from_string("ccsd(t)") == MethodKind::CCSD_T);
    REQUIRE(method_kind_from_string("ccsd-t") == MethodKind::CCSD_T);
    REQUIRE(method_kind_from_string("ccsdt") == MethodKind::CCSD_T);
    REQUIRE(method_kind_from_string("uccsd(t)") == MethodKind::CCSD_T);
    REQUIRE(method_kind_from_string("gfn2") == MethodKind::GFN2);
    REQUIRE(method_kind_from_string("gfn2-xtb") == MethodKind::GFN2);
    // anything unrecognised is treated as a DFT functional
    REQUIRE(method_kind_from_string("wb97x") == MethodKind::DFT);
    REQUIRE(method_kind_from_string("b3lyp") == MethodKind::DFT);
  }

  SECTION("classification is case-insensitive and after dispersion strip") {
    REQUIRE(method_kind_from_string("HF") == MethodKind::HF);
    REQUIRE(method_kind_from_string("CCSD(T)") == MethodKind::CCSD_T);
    // regression: HF + dispersion must classify as HF, not DFT
    auto hfd4 = parse_method_string("hf-d4");
    REQUIRE(hfd4.base_method == "hf");
    REQUIRE(hfd4.dispersion == "d4");
    REQUIRE(hfd4.kind == MethodKind::HF);
    // a dispersion-suffixed DFT functional still resolves to DFT
    REQUIRE(method_kind_from_string("b3lyp-d4") == MethodKind::DFT);
  }

  SECTION("ri-/df-/thc- prefixes select a correlation backend") {
    auto ri = parse_method_string("ri-ccsd(t)");
    REQUIRE(ri.kind == MethodKind::CCSD_T);
    REQUIRE(ri.base_method == "ccsd(t)");
    REQUIRE(ri.backend == "df");

    auto rit = parse_method_string("ri-ccsd-t");
    REQUIRE(rit.kind == MethodKind::CCSD_T);
    REQUIRE(rit.backend == "df");

    auto thc = parse_method_string("thc-mp2");
    REQUIRE(thc.kind == MethodKind::MP2);
    REQUIRE(thc.base_method == "mp2");
    REQUIRE(thc.backend == "thc");

    auto df = parse_method_string("df-ccsd");
    REQUIRE(df.kind == MethodKind::CCSD);
    REQUIRE(df.backend == "df");

    // bare method carries no backend override
    REQUIRE(parse_method_string("ccsd(t)").backend.empty());
    REQUIRE(parse_method_string("mp2").backend.empty());

    // a prefix on a non-correlation method is treated as part of the name
    auto rihf = parse_method_string("ri-hf");
    REQUIRE(rihf.backend.empty());
    REQUIRE(rihf.kind == MethodKind::DFT); // "ri-hf" is not a known method
  }
}

using occ::driver::plan_acceleration;
using occ::io::RIPolicy;

TEST_CASE("plan_acceleration applies the ORCA-style policy", "[acceleration]") {
  occ::set_data_directory(OCC_DATA_DIR);
  const int crossover = occ::qm::cosx_nbf_crossover();
  const std::size_t small = static_cast<std::size_t>(crossover) - 1;
  const std::size_t large = static_cast<std::size_t>(crossover) + 1;

  SECTION("Auto density-fits the Coulomb term for a pure GGA, no COSX") {
    // only J is fitted, so the Coulomb-only fitting basis (def2/J)
    auto p = plan_acceleration(RIPolicy::Auto, "def2-tzvp", large,
                               /*exact_exchange=*/0.0, "", false);
    REQUIRE(p.df_basis == "def2-universal-jfit");
    REQUIRE_FALSE(p.use_cosx);
  }

  SECTION("Auto uses DF-K below the crossover for exact exchange") {
    auto hf = plan_acceleration(RIPolicy::Auto, "cc-pvtz", small,
                                /*exact_exchange=*/1.0, "", false);
    REQUIRE(hf.df_basis == "cc-pvtz-jkfit");
    REQUIRE_FALSE(hf.use_cosx);
  }

  SECTION("Auto switches to COSX above the crossover for exact exchange") {
    auto hf = plan_acceleration(RIPolicy::Auto, "def2-tzvp", large,
                                /*exact_exchange=*/1.0, "", false);
    REQUIRE(hf.df_basis == "def2-universal-jfit"); // RIJCOSX: J-only fit
    REQUIRE(hf.use_cosx);

    // hybrid DFT (nonzero exact exchange) behaves like HF
    auto hyb = plan_acceleration(RIPolicy::Auto, "def2-tzvp", large,
                                 /*exact_exchange=*/0.2, "", false);
    REQUIRE(hyb.use_cosx);
  }

#ifdef OCC_HAVE_EMINT
  SECTION("with emint, Auto switches by the occupied orbitals") {
    const auto library = occ::qm::integral_library();
    const std::size_t nocc = occ::qm::cosx_nocc_crossover_emint();
    auto cosx = [&](occ::qm::IntegralLibrary l, size_t nbf, size_t nocc) {
      occ::qm::set_integral_library(l);
      return plan_acceleration(RIPolicy::Auto, "def2-tzvp", nbf, 1.0, "",
                               false, 0, 0, 0, nocc)
          .use_cosx;
    };
    using occ::qm::IntegralLibrary;
    CHECK(cosx(IntegralLibrary::Emint, small, nocc + 1));
    CHECK_FALSE(cosx(IntegralLibrary::Emint, large, nocc));
    CHECK_FALSE(cosx(IntegralLibrary::Libcint, small, nocc + 1));
    CHECK(cosx(IntegralLibrary::Libcint, large, nocc));
    occ::qm::set_integral_library(library);
  }
#endif

  SECTION("Auto switches to COSX below the crossover when the DF-K store "
          "would not fit") {
    const std::size_t limit = 512 * 1024 * 1024;
    auto fits = plan_acceleration(RIPolicy::Auto, "cc-pvtz", small, 1.0, "",
                                  false, 0, limit, limit);
    REQUIRE_FALSE(fits.use_cosx);
    auto over = plan_acceleration(RIPolicy::Auto, "cc-pvtz", small, 1.0, "",
                                  false, 0, limit + 1, limit);
    REQUIRE(over.use_cosx);
    // --ri jk keeps DF-K whatever the store needs
    auto jk = plan_acceleration(RIPolicy::JK, "cc-pvtz", small, 1.0, "", false,
                                0, limit + 1, limit);
    REQUIRE_FALSE(jk.use_cosx);
  }

  SECTION("explicit user settings win over Auto") {
    // user-specified DF basis is respected and COSX is not auto-added
    auto p = plan_acceleration(RIPolicy::Auto, "def2-tzvp", large, 1.0,
                               "my-aux", false);
    REQUIRE(p.df_basis == "my-aux");
    REQUIRE_FALSE(p.use_cosx);
    // user --cosx alone keeps DF off (conventional J + COSX K)
    auto c = plan_acceleration(RIPolicy::Auto, "def2-tzvp", large, 1.0, "",
                               true);
    REQUIRE(c.df_basis.empty());
    REQUIRE(c.use_cosx);
  }

  SECTION("None is conventional unless the user forces DF/COSX") {
    auto p = plan_acceleration(RIPolicy::None, "def2-tzvp", large, 1.0, "",
                               false);
    REQUIRE(p.df_basis.empty());
    REQUIRE_FALSE(p.use_cosx);
  }

  SECTION("JK forces DF and never COSX; COSX forces DF-J + COSX-K") {
    auto jk = plan_acceleration(RIPolicy::JK, "cc-pvtz", large, 1.0, "", false);
    REQUIRE(jk.df_basis == "cc-pvtz-jkfit");
    REQUIRE_FALSE(jk.use_cosx);

    auto cosx = plan_acceleration(RIPolicy::COSX, "def2-tzvp", small, 1.0, "",
                                  false);
    REQUIRE(cosx.df_basis == "def2-universal-jfit");
    REQUIRE(cosx.use_cosx);

    // COSX requested but pure GGA -> no exact exchange to replace
    auto gga = plan_acceleration(RIPolicy::COSX, "def2-tzvp", large, 0.0, "",
                                 false);
    REQUIRE_FALSE(gga.use_cosx);
  }
}


// ============================================================================
// Incremental Fock builds
//
// Once the SCF settles, the Fock matrix is accumulated as F += G(ΔD) instead
// of being rebuilt from H — cheaper because the density-weighted Schwarz
// screening sees a small ΔD. It must not change the converged answer, and it
// must stay switched off for any procedure whose Fock build isn't a linear
// function of the density alone (DF, COSX, DFT) or whose core Hamiltonian is
// itself density dependent (implicit solvation).
// ============================================================================

namespace {

std::vector<occ::core::Atom> incremental_test_atoms() {
  return {{8, -1.32695761, -0.10593856, 0.01878821},
          {1, -1.93166418, 1.60017351, -0.02171049},
          {1, 0.48664409, 0.07959806, 0.00986248}};
}

struct IncrementalRun {
  double energy{0.0};
  int incremental_builds{0};
  int iterations{0};
};

// Run an SCF with incremental builds either at the library default or forced
// off, so the two can be compared directly.
IncrementalRun run_scf(SpinorbitalKind kind, const std::string &basis_name,
                       bool allow_incremental) {
  auto basis = occ::gto::AOBasis::load(incremental_test_atoms(), basis_name);
  HartreeFock hf(basis);
  occ::qm::SCF<HartreeFock> scf(hf, kind);
  scf.convergence_settings.energy_threshold = 1e-10;
  scf.convergence_settings.commutator_threshold = 1e-8;
  if (!allow_incremental)
    scf.convergence_settings.incremental_fock_threshold = 0.0;
  IncrementalRun r;
  r.energy = scf.compute_scf_energy();
  r.incremental_builds = scf.num_incremental_fock_builds;
  r.iterations = scf.iter;
  return r;
}

} // namespace

TEST_CASE("Incremental Fock: engages for conventional HF", "[scf][incremental]") {
  // Guards the regression this test was written for: the incremental branch
  // was unreachable, first because it was short-circuited and then because the
  // default threshold was tighter than the SCF's own convergence criterion.
  auto run = run_scf(SpinorbitalKind::Restricted, "6-31G", true);
  INFO("iterations = " << run.iterations);
  REQUIRE(run.incremental_builds > 0);
  // ...and not *every* build: the accumulated F is periodically reset.
  REQUIRE(run.incremental_builds < run.iterations);
}

TEST_CASE("Incremental Fock: converged energy is unchanged",
          "[scf][incremental]") {
  const double tolerance = 1e-9;

  SECTION("restricted") {
    auto on = run_scf(SpinorbitalKind::Restricted, "6-31G", true);
    auto off = run_scf(SpinorbitalKind::Restricted, "6-31G", false);
    REQUIRE(on.incremental_builds > 0);
    REQUIRE(off.incremental_builds == 0);
    REQUIRE(on.energy == Catch::Approx(off.energy).margin(tolerance));
  }

  SECTION("unrestricted") {
    auto on = run_scf(SpinorbitalKind::Unrestricted, "6-31G", true);
    auto off = run_scf(SpinorbitalKind::Unrestricted, "6-31G", false);
    REQUIRE(on.incremental_builds > 0);
    REQUIRE(on.energy == Catch::Approx(off.energy).margin(tolerance));
  }

  SECTION("general") {
    auto on = run_scf(SpinorbitalKind::General, "3-21G", true);
    auto off = run_scf(SpinorbitalKind::General, "3-21G", false);
    REQUIRE(on.incremental_builds > 0);
    REQUIRE(on.energy == Catch::Approx(off.energy).margin(tolerance));
  }

  SECTION("larger basis") {
    auto on = run_scf(SpinorbitalKind::Restricted, "cc-pVDZ", true);
    auto off = run_scf(SpinorbitalKind::Restricted, "cc-pVDZ", false);
    REQUIRE(on.incremental_builds > 0);
    REQUIRE(on.energy == Catch::Approx(off.energy).margin(tolerance));
  }
}

// COSX exchange is linear on its grid, so difference-density builds are
// valid; they stop below the screen's floor, so the converged energy is the
// full build's. Covers a fixed grid and the frozen-correction schedule.
TEST_CASE("Incremental Fock: COSX converges to the full-build energy",
          "[scf][incremental][cosx]") {
  auto basis = occ::gto::AOBasis::load(incremental_test_atoms(), "def2-svp");
  const auto sched = occ::qm::COSXGridSchedule::for_gradients();
  auto run = [&](int schedule, bool allow_incremental) {
    HartreeFock hf(basis);
    if (schedule)
      hf.set_cosx_grid_schedule(sched);
    else
      hf.set_cosx_exchange(occ::numint::COSXGridLevel::Grid2);
    occ::qm::SCF<HartreeFock> scf(hf);
    scf.convergence_settings.energy_threshold = 1e-10;
    scf.convergence_settings.commutator_threshold = 1e-8;
    // Schedule 2: incremental builds start on the very iteration after the
    // grid switch, which must still be a full build.
    if (schedule == 2)
      scf.convergence_settings.incremental_fock_threshold =
          sched.refine_threshold;
    if (!allow_incremental)
      scf.convergence_settings.incremental_fock_threshold = 0.0;
    IncrementalRun r;
    r.energy = scf.compute_scf_energy();
    r.incremental_builds = scf.num_incremental_fock_builds;
    REQUIRE(scf.ctx.converged);
    return r;
  };
  for (int schedule : {0, 1, 2}) {
    INFO("schedule = " << schedule);
    auto on = run(schedule, true), off = run(schedule, false);
    REQUIRE(on.incremental_builds > 0);
    REQUIRE(off.incremental_builds == 0);
    REQUIRE(on.energy == Catch::Approx(off.energy).margin(1e-9));
  }
}

TEST_CASE("Incremental Fock: disabled when the Fock build isn't incremental-safe",
          "[scf][incremental]") {
  auto atoms = incremental_test_atoms();
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");

  SECTION("density fitting") {
    HartreeFock hf(basis);
    hf.set_density_fitting_basis("def2-universal-jkfit");
    REQUIRE_FALSE(supports_incremental_fock_build(hf.fock_build_properties()));
    occ::qm::SCF<HartreeFock> scf(hf);
    REQUIRE_FALSE(scf.incremental_fock_supported());
    (void)scf.compute_scf_energy();
    REQUIRE(scf.num_incremental_fock_builds == 0);
  }

  SECTION("conventional HF does support it") {
    HartreeFock hf(basis);
    REQUIRE(supports_incremental_fock_build(hf.fock_build_properties()));
    occ::qm::SCF<HartreeFock> scf(hf);
    REQUIRE(scf.incremental_fock_supported());
  }
}

TEST_CASE("Incremental Fock: the eligibility gate cannot be overridden",
          "[scf][incremental]") {
  // The gate used to be enforced by zeroing `incremental_fock_threshold` in
  // the SCF constructor, which any caller could undo afterwards — and one in
  // occ::cg did, on a solvated procedure. The threshold must only ever be
  // able to turn incremental builds off.
  auto atoms = incremental_test_atoms();
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");

  SECTION("writing the threshold cannot re-enable it") {
    HartreeFock hf(basis);
    hf.set_density_fitting_basis("def2-universal-jkfit");
    occ::qm::SCF<HartreeFock> scf(hf);
    REQUIRE_FALSE(scf.incremental_fock_supported());
    scf.convergence_settings.incremental_fock_threshold = 1.0;
    (void)scf.compute_scf_energy();
    REQUIRE(scf.num_incremental_fock_builds == 0);
  }

  SECTION("a DF basis installed after construction is still honoured") {
    // The SCF holds the procedure by reference, so the eligibility question
    // has to be asked of it at the point of use rather than cached up front.
    HartreeFock hf(basis);
    occ::qm::SCF<HartreeFock> scf(hf);
    REQUIRE(scf.incremental_fock_supported());
    hf.set_density_fitting_basis("def2-universal-jkfit");
    REQUIRE_FALSE(scf.incremental_fock_supported());
    (void)scf.compute_scf_energy();
    REQUIRE(scf.num_incremental_fock_builds == 0);
  }
}

TEST_CASE("Range separation leaves the density-fitting policy alone",
          "[df][range-separated]") {
  // Toggling omega used to end with
  // `set_integral_policy(omega == 0.0 ? Choose : Direct)`, so returning to the
  // full Coulomb operator overwrote whatever policy the caller had chosen.
  // Every range-separated functional therefore fell back to storing the
  // three-centre integrals -- the allocation that exhausted memory in the
  // browser -- and `--use-direct-df-kernels` was quietly ignored.
  //
  // The store genuinely cannot serve the attenuated operator, since it records
  // no operator and is filled only once; that constraint now lives in
  // `use_stored_integrals` instead of being imposed on the caller's policy.
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.39839733}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  basis.set_pure(false);
  auto aux_basis = occ::gto::AOBasis::load(atoms, "def2-universal-jkfit");
  aux_basis.set_pure(false);

  using Policy = occ::qm::IntegralEngineDF::Policy;
  for (const auto policy : {Policy::Direct, Policy::Stored, Policy::Choose}) {
    occ::qm::IntegralEngineDF df(atoms, basis.shells(), aux_basis.shells());
    df.set_integral_policy(policy);

    df.set_range_separated_omega(0.3);
    CHECK(df.integral_policy() == policy);
    CHECK(df.range_separated_omega() == 0.3);

    df.set_range_separated_omega(0.0);
    CHECK(df.integral_policy() == policy);
    CHECK(df.range_separated_omega() == 0.0);
  }
}

TEST_CASE("A throwing build does not leave omega set", "[range-separated]") {
  // `IntegralEngine` still carries the operator as mutable state, and one
  // caller genuinely needs it transiently: the point-charge potential uses two
  // operators in a single call. `ScopedRangeSeparation` is what makes that
  // safe -- before it, a build that threw part way through left omega set and
  // every later build silently used the attenuated operator.
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.39839733}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  basis.set_pure(false);
  occ::qm::IntegralEngine engine(basis);

  REQUIRE(engine.range_separated_omega() == 0.0);
  try {
    const occ::qm::ScopedRangeSeparation attenuated(engine, 0.3);
    REQUIRE(engine.range_separated_omega() == 0.3);
    throw std::runtime_error("build failed");
  } catch (const std::runtime_error &) {
  }
  CHECK(engine.range_separated_omega() == 0.0);
}

TEST_CASE("Long-range exchange needs no toggling", "[range-separated]") {
  // The attenuated operator now has its own engine, so asking for it leaves
  // the full-Coulomb one untouched -- and asking twice gives the same answer,
  // which a leaked omega would break.
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  basis.set_pure(false);
  occ::qm::HartreeFock hf(basis);

  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  const auto &mo = scf.ctx.mo;

  const occ::Mat K_full_before = hf.compute_K(mo);
  const occ::Mat K_lr = hf.compute_K_long_range(mo, 0.3);
  const occ::Mat K_full_after = hf.compute_K(mo);

  // The attenuated operator is strictly weaker, so it cannot reproduce the
  // full one -- if these matched, the long-range build would be a no-op.
  CHECK((K_lr - K_full_before).cwiseAbs().maxCoeff() > 1e-6);
  // ... and the full-Coulomb build is unaffected by having asked.
  CHECK((K_full_after - K_full_before).cwiseAbs().maxCoeff() ==
        Catch::Approx(0.0).margin(1e-12));
  // Asking again gives the same long-range matrix.
  CHECK((hf.compute_K_long_range(mo, 0.3) - K_lr).cwiseAbs().maxCoeff() ==
        Catch::Approx(0.0).margin(1e-12));
}

// Localization

namespace {

occ::qm::Wavefunction
rhf_wavefunction(const std::vector<occ::core::Atom> &atoms,
                 const std::string &basis_name) {
  auto basis = occ::gto::AOBasis::load(atoms, basis_name);
  HartreeFock hf(basis);
  occ::qm::SCF<HartreeFock> scf(hf);
  scf.convergence_settings.energy_threshold = 1e-10;
  scf.compute_scf_energy();
  return scf.wavefunction();
}

} // namespace

TEST_CASE("Pipek-Mezey localization of water", "[localization]") {
  constexpr double A = occ::units::ANGSTROM_TO_BOHR;
  const auto wfn = rhf_wavefunction({{8, 0.0, 0.0, 0.1173 * A},
                                     {1, 0.0, 0.7572 * A, -0.4692 * A},
                                     {1, 0.0, -0.7572 * A, -0.4692 * A}},
                                    "6-31g");
  const occ::qm::IntegralEngine engine(wfn.basis);
  const Mat S = engine.one_electron_operator(occ::qm::cint::Operator::overlap);
  const Mat C_occ = wfn.mo.C.leftCols(wfn.mo.n_alpha);

  for (const auto kind :
       {occ::qm::PopulationKind::Mulliken, occ::qm::PopulationKind::Lowdin}) {
    occ::qm::PipekMezeySettings settings;
    settings.population = kind;
    const auto lmo = occ::qm::pipek_mezey(wfn.basis, S, C_occ, settings);
    settings.max_sweeps = 0; // the canonical orbitals' populations
    const auto canonical = occ::qm::pipek_mezey(wfn.basis, S, C_occ, settings);
    const Eigen::Index n = C_occ.cols();

    REQUIRE(lmo.converged);
    REQUIRE(lmo.functional > canonical.functional);
    REQUIRE(all_close(lmo.U.transpose() * lmo.U, Mat::Identity(n, n), 1e-12,
                      1e-12));
    REQUIRE(all_close(lmo.C.transpose() * S * lmo.C, Mat::Identity(n, n), 1e-10,
                      1e-10));
    // a rotation within the occupied space: the density is unchanged
    REQUIRE(all_close(lmo.C * lmo.C.transpose(), C_occ * C_occ.transpose(),
                      1e-10, 1e-10));
    for (Eigen::Index k = 0; k < n; k++)
      REQUIRE_THAT(lmo.populations.col(k).sum(), WithinAbs(1.0, 1e-10));

    // the two O-H bonds are mirror images
    Eigen::Index b1, b2;
    lmo.populations.row(1).maxCoeff(&b1);
    lmo.populations.row(2).maxCoeff(&b2);
    REQUIRE(b1 != b2);
    REQUIRE_THAT(lmo.populations(1, b1),
                 WithinAbs(lmo.populations(2, b2), 1e-6));
    REQUIRE_THAT(lmo.populations(0, b1),
                 WithinAbs(lmo.populations(0, b2), 1e-6));
    REQUIRE(lmo.populations(1, b1) > 0.3);
  }
}

TEST_CASE("Pipek-Mezey gives four equivalent C-H bonds in methane",
          "[localization]") {
  constexpr double a = 1.09 / 1.7320508075688772 * occ::units::ANGSTROM_TO_BOHR;
  const auto wfn = rhf_wavefunction({{6, 0.0, 0.0, 0.0},
                                     {1, a, a, a},
                                     {1, -a, -a, a},
                                     {1, -a, a, -a},
                                     {1, a, -a, -a}},
                                    "6-31g");
  const auto lmo = occ::qm::pipek_mezey(wfn, 1); // 1s core left out
  REQUIRE(lmo.converged);
  REQUIRE(lmo.C.cols() == 4);
  const double q_h = lmo.populations.col(0).tail(4).maxCoeff();
  std::vector<bool> seen(5, false);
  for (Eigen::Index k = 0; k < 4; k++) {
    Eigen::Index h;
    lmo.populations.col(k).tail(4).maxCoeff(&h);
    seen[h + 1] = true;
    REQUIRE_THAT(lmo.populations(h + 1, k), WithinAbs(q_h, 1e-6));
    REQUIRE_THAT(lmo.populations(0, k), WithinAbs(lmo.populations(0, 0), 1e-6));
  }
  for (int atom = 1; atom <= 4; atom++)
    REQUIRE(seen[atom]); // one bond per hydrogen
  REQUIRE_THROWS(occ::qm::pipek_mezey(wfn, 5));
}

TEST_CASE("Pipek-Mezey converges for benzene", "[localization]") {
  // a slightly distorted benzene: some orbital pairs keep rotating by ~1e-7
  // rad per sweep long after the functional has settled, so a rotation-angle
  // criterion never converges here
  constexpr double A = occ::units::ANGSTROM_TO_BOHR;
  const std::vector<occ::core::Atom> atoms{
      {6, 6.94143 * A, 1.31221 * A, 6.76301 * A},
      {6, 6.3724 * A, 0.421074 * A, 7.66806 * A},
      {6, 7.95903 * A, 0.902436 * A, 5.90767 * A},
      {1, 6.61701 * A, 2.35688 * A, 6.72624 * A},
      {1, 5.57354 * A, 0.735702 * A, 8.33612 * A},
      {1, 8.40317 * A, 1.5835 * A, 5.20284 * A},
      {6, 6.82097 * A, -0.902436 * A, 7.71232 * A},
      {6, 8.4076 * A, -0.421074 * A, 5.95194 * A},
      {6, 7.83857 * A, -1.31221 * A, 6.85699 * A},
      {1, 6.37683 * A, -1.5835 * A, 8.41716 * A},
      {1, 9.20646 * A, -0.735702 * A, 5.28388 * A},
      {1, 8.16299 * A, -2.35688 * A, 6.89376 * A}};
  const auto wfn = rhf_wavefunction(atoms, "6-31g");
  for (const auto kind :
       {occ::qm::PopulationKind::Mulliken, occ::qm::PopulationKind::Lowdin}) {
    occ::qm::PipekMezeySettings settings;
    settings.population = kind;
    const auto lmo = occ::qm::pipek_mezey(wfn, 6, settings);
    REQUIRE(lmo.converged);
    int n_ch = 0; // C-H bonds: LMOs with a large hydrogen population
    for (Eigen::Index k = 0; k < lmo.C.cols(); k++) {
      double q = 0.0;
      for (size_t atom = 0; atom < atoms.size(); atom++)
        if (atoms[atom].atomic_number == 1)
          q = std::max(q, lmo.populations(atom, k));
      if (q > 0.3)
        n_ch++;
    }
    REQUIRE(n_ch == 6);
  }
}

// General (two-component) Hartree-Fock. Every closed-shell check passes even
// with the spin blocks wired up wrongly, since then Daa = Dbb and Dab = 0;
// these use open shells and spin-mixed spinors instead.
namespace {

std::vector<occ::core::Atom> ghf_water() {
  return {{8, 0.0, 0.0, 0.221668},
          {1, 0.0, 1.431042, -0.886659},
          {1, 0.0, -1.431042, -0.886659}};
}

// A doublet whose singly occupied orbital is not degenerate (OH's is: GHF
// can then settle on a spin-mixed combination of the two pi orbitals, which
// is a different stationary point)
std::vector<occ::core::Atom> amidogen() {
  return {{7, 0.0, 0.0, 0.270610},
          {1, 0.0, 1.516320, -0.946941},
          {1, 0.0, -1.516320, -0.946941}};
}

// Random, spin-mixed spinors: D_ab is filled and not symmetric
MolecularOrbitals random_spinors(size_t nbf, int nocc) {
  MolecularOrbitals mo;
  mo.kind = SpinorbitalKind::General;
  mo.n_ao = nbf;
  mo.n_alpha = nocc;
  mo.n_beta = 0;
  mo.C = Mat::Random(2 * nbf, 2 * nbf);
  mo.update_occupied_orbitals();
  mo.update_density_matrix();
  return mo;
}

// The same spinors with the spin axis turned by theta: (a, b) ->
// (c a - s b, s a + c b), a real rotation the spin-free Hamiltonian ignores
MolecularOrbitals spin_rotated(const MolecularOrbitals &mo, double theta) {
  MolecularOrbitals r = mo;
  const double c = std::cos(theta), s = std::sin(theta);
  const size_t nbf = mo.n_ao;
  r.C.topRows(nbf) = c * mo.C.topRows(nbf) - s * mo.C.bottomRows(nbf);
  r.C.bottomRows(nbf) = s * mo.C.topRows(nbf) + c * mo.C.bottomRows(nbf);
  r.update_occupied_orbitals();
  r.update_density_matrix();
  return r;
}

double two_electron_energy(const MolecularOrbitals &mo,
                           const occ::qm::JKPair &jk) {
  const Mat G = jk.J - jk.K;
  return occ::qm::expectation<SpinorbitalKind::General>(mo.D, G);
}

double ghf_scf_energy(HartreeFock &hf, SpinorbitalKind kind) {
  occ::qm::SCF<HartreeFock> scf(hf, kind);
  scf.set_charge_multiplicity(0, 2);
  scf.convergence_settings.energy_threshold = 1e-10;
  return scf.compute_scf_energy();
}

} // namespace

TEST_CASE("GHF two-electron energy is invariant under a spin rotation",
          "[ghf]") {
  const auto atoms = ghf_water();
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
  const auto mo = random_spinors(basis.nbf(), 7);
  const auto rotated = spin_rotated(mo, 0.7);

  auto check = [&](HartreeFock &hf, double tolerance) {
    const double e = two_electron_energy(mo, hf.compute_JK(mo));
    const double e_rot = two_electron_energy(rotated, hf.compute_JK(rotated));
    INFO("E2 " << e << " rotated " << e_rot);
    REQUIRE(std::abs(e - e_rot) < tolerance * std::abs(e));
  };

  SECTION("four-centre") {
    HartreeFock hf(basis);
    check(hf, 1e-12);
  }
  SECTION("density fitted, direct and stored") {
    for (const auto policy : {occ::qm::IntegralEngineDF::Policy::Direct,
                              occ::qm::IntegralEngineDF::Policy::Stored}) {
      HartreeFock hf(basis);
      hf.set_density_fitting_basis("def2-universal-jkfit");
      hf.set_density_fitting_policy(policy);
      check(hf, 1e-12);
    }
  }
  SECTION("COSX exchange") {
    HartreeFock hf(basis);
    hf.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
    // its screening depends on the density, so it is linear (and the
    // energy invariant) only to about the screening threshold
    check(hf, 1e-6);
  }
}

TEST_CASE("GHF off-diagonal exchange agrees between engines", "[ghf]") {
  // K_ab = K[D_ab], built three independent ways; its antisymmetric part
  // is what a symmetrising build loses
  const auto atoms = ghf_water();
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
  const auto mo = random_spinors(basis.nbf(), 7);

  HartreeFock exact(basis);
  const Mat K = exact.compute_JK(mo).K;
  const Mat K_ab = occ::qm::block::ab(K);
  const double scale = K_ab.cwiseAbs().maxCoeff();
  REQUIRE((K_ab - K_ab.transpose()).cwiseAbs().maxCoeff() > 1e-2 * scale);
  REQUIRE((occ::qm::block::ba(K) - K_ab.transpose()).cwiseAbs().maxCoeff() <
          1e-12 * scale);

  HartreeFock df(basis);
  df.set_density_fitting_basis("def2-universal-jkfit");
  const Mat K_df = df.compute_JK(mo).K;
  INFO("max |K_ab| " << scale);
  REQUIRE((occ::qm::block::ab(K_df) - K_ab).cwiseAbs().maxCoeff() <
          1e-2 * scale);

  HartreeFock cosx(basis);
  cosx.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
  const Mat K_cosx = cosx.compute_JK(mo).K;
  REQUIRE((occ::qm::block::ab(K_cosx) - K_ab).cwiseAbs().maxCoeff() <
          1e-2 * scale);
}

TEST_CASE("GHF on a collinear radical matches UHF", "[ghf][scf]") {
  // NH2's UHF ground state is a stationary point of GHF too, so starting from
  // the collinear guess GHF has to land on the same energy
  const auto atoms = amidogen();
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");

  SECTION("four-centre") {
    HartreeFock uhf(basis), ghf(basis);
    const double e_u = ghf_scf_energy(uhf, SpinorbitalKind::Unrestricted);
    const double e_g = ghf_scf_energy(ghf, SpinorbitalKind::General);
    REQUIRE(e_g == Catch::Approx(e_u).margin(1e-7));
  }
  SECTION("density fitted") {
    HartreeFock uhf(basis), ghf(basis);
    uhf.set_density_fitting_basis("def2-universal-jkfit");
    ghf.set_density_fitting_basis("def2-universal-jkfit");
    const double e_u = ghf_scf_energy(uhf, SpinorbitalKind::Unrestricted);
    const double e_g = ghf_scf_energy(ghf, SpinorbitalKind::General);
    REQUIRE(e_g == Catch::Approx(e_u).margin(1e-7));
  }
}

// Packed 3-centre store against the integral-direct builds on the same
// orbitals: stored whole, stored in part under a budget (J semi-direct, K
// direct) and not at all.
namespace {
using DFPolicy = occ::qm::IntegralEngineDF::Policy;

struct DFStoreCase {
  std::vector<occ::core::Atom> atoms;
  occ::gto::AOBasis basis, aux;
  MolecularOrbitals mo;
};

template <SpinorbitalKind kind>
DFStoreCase df_store_case(std::vector<occ::core::Atom> atoms, int na,
                          int nb) {
  DFStoreCase c{atoms, occ::gto::AOBasis::load(atoms, "def2-svp"),
                occ::gto::AOBasis::load(atoms, "def2-universal-jkfit"), {}};
  c.mo.kind = kind;
  c.mo.n_ao = c.basis.nbf();
  c.mo.n_alpha = na;
  c.mo.n_beta = nb;
  auto [rows, cols] = occ::qm::matrix_dimensions<kind>(c.mo.n_ao);
  c.mo.C = Mat::Random(rows, cols);
  c.mo.update_occupied_orbitals();
  c.mo.update_density_matrix();
  return c;
}

// two waters 14 Angstrom apart: the shell-pair screen drops the pairs across
// the gap, so the store really is packed
std::vector<occ::core::Atom> two_waters() {
  const double x = 26.456;
  return {{8, 0.0, 0.0, 0.221},     {1, 0.0, 1.431, -0.886},
          {1, 0.0, -1.431, -0.886}, {8, x, 0.0, 0.221},
          {1, x, 1.431, -0.886},    {1, x, -1.431, -0.886}};
}

std::vector<occ::core::Atom> methyl() {
  return {{6, 0.0, 0.0, 0.0},
          {1, 2.039, 0.0, 0.0},
          {1, -1.020, 1.767, 0.0},
          {1, -1.020, -1.767, 0.0}};
}

std::unique_ptr<occ::qm::IntegralEngineDF>
df_store_engine(const DFStoreCase &c, DFPolicy p, size_t limit = 0) {
  // these tests are of the built-in store, which other libraries do not fill
  const auto library = occ::qm::integral_library();
  occ::qm::set_integral_library(occ::qm::IntegralLibrary::Libcint);
  auto df = std::make_unique<occ::qm::IntegralEngineDF>(
      c.atoms, c.basis.shells(), c.aux.shells());
  occ::qm::set_integral_library(library);
  df->set_integral_policy(p);
  if (limit)
    df->set_integral_store_memory_limit(limit);
  return df;
}

double max_abs(const Mat &m) { return m.cwiseAbs().maxCoeff(); }

size_t engine_packed_bytes(const DFStoreCase &c) {
  return df_store_engine(c, DFPolicy::Direct)->packed_storage_bytes();
}

// rel_J: split RI-J (what `Choose` uses for J when the complete store does
// not fit) screens its primitive integrals, so it agrees to ~1e-11 relative.
void require_same_jk(const DFStoreCase &c, occ::qm::IntegralEngineDF &df,
                     double rel_J = 1e-12) {
  auto direct = df_store_engine(c, DFPolicy::Direct);
  const Mat Jd = direct->coulomb(c.mo), Kd = direct->exchange(c.mo);
  const Mat J = df.coulomb(c.mo), K = df.exchange(c.mo);
  REQUIRE(J.rows() == Jd.rows());
  REQUIRE(K.cols() == Kd.cols());
  // relative to the matrix: random orbitals give large entries, and a
  // complete store applies L^-1 before the contraction, the direct build after
  const double tol_J = rel_J * std::max(1.0, max_abs(Jd));
  const double tol_K = 1e-12 * std::max(1.0, max_abs(Kd));
  INFO("max |J| " << max_abs(Jd) << " max |dJ| " << max_abs(J - Jd)
                  << " max |K| " << max_abs(Kd) << " max |dK| "
                  << max_abs(K - Kd));
  REQUIRE(max_abs(J - Jd) < tol_J);
  REQUIRE(max_abs(K - Kd) < tol_K);
  // a second build reuses the store
  REQUIRE(max_abs(df.coulomb(c.mo) - Jd) < tol_J);
  REQUIRE(max_abs(df.exchange(c.mo) - Kd) < tol_K);
}
} // namespace

TEST_CASE("Packed DF store matches the direct builds", "[df][df-store]") {
  SECTION("Restricted, stored whole and packed") {
    auto c = df_store_case<SpinorbitalKind::Restricted>(two_waters(), 10, 10);
    auto df = df_store_engine(c, DFPolicy::Stored);
    require_same_jk(c, *df);
    const auto &st = df->packed_store();
    REQUIRE_FALSE(st.empty());
    REQUIRE(st.complete());
    const size_t nbf = c.basis.nbf();
    REQUIRE(st.bytes() < nbf * nbf * c.aux.nbf() * sizeof(double) / 2);
  }

  SECTION("Unrestricted, stored whole") {
    auto c = df_store_case<SpinorbitalKind::Unrestricted>(methyl(), 5, 4);
    auto df = df_store_engine(c, DFPolicy::Stored);
    require_same_jk(c, *df);
  }

  SECTION("General, stored whole") {
    // random spinors are spin-mixed, so the ab/ba exchange blocks are filled
    auto c = df_store_case<SpinorbitalKind::General>(methyl(), 5, 4);
    auto df = df_store_engine(c, DFPolicy::Stored);
    require_same_jk(c, *df);
  }

  SECTION("Choose under half the budget uses split RI-J, stores nothing") {
    auto c = df_store_case<SpinorbitalKind::Restricted>(two_waters(), 10, 10);
    const size_t full = engine_packed_bytes(c);
    auto df = df_store_engine(c, DFPolicy::Choose, full / 2);
    require_same_jk(c, *df, 1e-10);
    REQUIRE_FALSE(df->packed_store().built());
  }

  SECTION("Choose that cannot store everything builds nothing for J+K") {
    // exchange only uses a complete store, so a partial one would be memory
    // spent on nothing; a J-only build still stores what fits
    auto c = df_store_case<SpinorbitalKind::Restricted>(two_waters(), 10, 10);
    auto df =
        df_store_engine(c, DFPolicy::Choose, engine_packed_bytes(c) / 2);
    auto direct = df_store_engine(c, DFPolicy::Direct);
    const auto jk = df->coulomb_and_exchange(c.mo);
    const auto jk_direct = direct->coulomb_and_exchange(c.mo);
    REQUIRE_FALSE(df->packed_store().built());
    REQUIRE(max_abs(jk.J - jk_direct.J) < 1e-10);
    REQUIRE(max_abs(jk.K - jk_direct.K) < 1e-10);
    // ...and J goes to split RI-J rather than a partial store
    REQUIRE(max_abs(df->coulomb(c.mo) - jk_direct.J) <
            1e-10 * std::max(1.0, max_abs(jk_direct.J)));
    REQUIRE_FALSE(df->packed_store().built());
  }

  SECTION("Choose under a tiny budget stores nothing") {
    auto c = df_store_case<SpinorbitalKind::Unrestricted>(methyl(), 5, 4);
    auto df = df_store_engine(c, DFPolicy::Choose, 1);
    require_same_jk(c, *df, 1e-10);
    REQUIRE_FALSE(df->packed_store().built());
  }
}

TEST_CASE("Correlated DF integrals share the packed store",
          "[df][df-store][correlation]") {
  auto c = df_store_case<SpinorbitalKind::Restricted>(two_waters(), 10, 10);
  const Mat C_occ = c.mo.C.leftCols(10);
  const Mat C_virt = c.mo.C.rightCols(c.mo.C.cols() - 10);

  auto direct_engine = df_store_engine(c, DFPolicy::Direct);
  occ::qm::DFIntegrals direct(*direct_engine, 0);
  REQUIRE(direct.uses_direct());
  const Mat B_direct = direct.build_b_tilde(C_occ, C_virt);
  // The two paths apply L^-1 before and after the MO transform; with a
  // JK-fitting metric's conditioning that differs by ~1e-10 relative.
  auto same_b = [&](const Mat &B) {
    const double scale = max_abs(B_direct);
    INFO("max |B| " << scale << " max |dB| " << max_abs(B - B_direct)
                    << " max |d(ia|jb)| "
                    << max_abs(B * B.transpose() -
                               B_direct * B_direct.transpose()));
    return max_abs(B - B_direct) < 1e-8 * scale;
  };

  SECTION("built for the correlated method when it fits the budget") {
    auto engine = df_store_engine(c, DFPolicy::Direct);
    occ::qm::DFIntegrals stored(*engine, size_t(1) << 32);
    REQUIRE_FALSE(stored.uses_direct());
    REQUIRE(engine->packed_store().complete());
    REQUIRE(same_b(stored.build_b_tilde(C_occ, C_virt)));
  }

  SECTION("reused from the SCF's builds whatever the budget") {
    auto engine = df_store_engine(c, DFPolicy::Stored);
    engine->coulomb(c.mo);
    occ::qm::DFIntegrals stored(*engine, 0);
    REQUIRE_FALSE(stored.uses_direct());
    REQUIRE(same_b(stored.build_b_tilde(C_occ, C_virt)));
  }

  SECTION("a partial SCF store is not used") {
    auto engine = df_store_engine(c, DFPolicy::Choose,
                                  engine_packed_bytes(c) / 2);
    engine->coulomb(c.mo);
    REQUIRE_FALSE(engine->packed_store().complete());
    occ::qm::DFIntegrals df(*engine, 0);
    REQUIRE(df.uses_direct());
    REQUIRE(same_b(df.build_b_tilde(C_occ, C_virt)));
  }
}

TEST_CASE("Split RI-J with h fitting functions", "[df][rij]") {
  const std::vector<occ::core::Atom> atoms{{35, 0.0, 0.1, 0.0},
                                           {1, 0.2, 0.0, 2.7}};
  DFStoreCase c{atoms, occ::gto::AOBasis::load(atoms, "def2-svp"),
                occ::gto::AOBasis::load(atoms, "def2-universal-jkfit"), {}};
  c.basis.set_pure(true);
  c.aux.set_pure(true);
  REQUIRE(c.aux.l_max() == 5);
  HartreeFock hf(c.basis);
  occ::qm::SCF<HartreeFock> scf(hf);
  scf.compute_scf_energy();
  c.mo = scf.molecular_orbitals();
  const Mat J = df_store_engine(c, DFPolicy::Direct)->coulomb(c.mo);
  const Mat split = df_store_engine(c, DFPolicy::Choose, 1)->coulomb(c.mo);
  REQUIRE(max_abs(split - J) < 1e-9);
}
