#include <fmt/core.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <occ/core/atom.h>
#include <occ/core/format_matrix.h>
#include <occ/core/molecule.h>
#include <occ/core/multipole.h>
#include <occ/core/units.h>
#include <occ/core/util.h>
#include <occ/dft/dft.h>
#include <occ/qm/cphf.h>
#include <occ/qm/io/fchkreader.h>
#include <occ/qm/io/fchkwriter.h>
#include <sstream>
#include <occ/qm/wavefunction.h>
#include <occ/numint/grid_types.h>
#include <occ/numint/grid_utils.h>
#include <occ/dft/hirshfeld.h>
#include <occ/dft/voronoi_charges.h>
#include <occ/numint/lebedev.h>
#include <occ/numint/molecular_grid.h>
#include <occ/dft/nonlocal_correlation.h>
#include <occ/dft/seminumerical_exchange.h>
#include <occ/numint/spatial_grid_hierarchy.h>
#include <occ/gto/density.h>
#include <occ/gto/gto.h>
#include <occ/qm/gradients.h>
#include <occ/qm/hf.h>
#include <occ/qm/integral_backend.h>
#include <occ/qm/scf.h>
#include <occ/gto/shell.h>
#include <occ/qm/wavefunction.h>
#include <array>
#include <vector>
#include <chrono>

// DFT

using Catch::Approx;
using occ::format_matrix;
using occ::Mat;
using occ::Mat3N;
using occ::Vec;
using occ::Vec3;

TEST_CASE("LDA (Slater) exchange energy density", "[lda]") {
  occ::dft::DensityFunctional lda("xc_lda_x");
  occ::dft::DensityFunctional lda_u("xc_lda_x", true);
  occ::dft::DensityFunctional::Params params(
      5, occ::dft::DensityFunctional::Family::LDA,
      occ::qm::SpinorbitalKind::Restricted);
  REQUIRE(params.rho.size() == 5);
  params.rho = occ::Vec::LinSpaced(5, 0, 1);
  fmt::print("Rho:\n{}\n", format_matrix(params.rho));
  auto res = lda.evaluate(params);
  fmt::print("exc:\n{}\nvrho\n{}\n", format_matrix(res.exc),
             format_matrix(res.vrho));

  occ::dft::DensityFunctional::Params params_u(
      5, occ::dft::DensityFunctional::Family::LDA,
      occ::qm::SpinorbitalKind::Unrestricted);
  REQUIRE(params_u.rho.size() == 10);
  for (size_t i = 0; i < params.rho.rows(); i++) {
    params_u.rho(2 * i) = params.rho(i);
    params_u.rho(2 * i + 1) = params.rho(i);
  }
  fmt::print("Rho interleaved:\n{}\n", format_matrix(params_u.rho));
  auto res1 = lda_u.evaluate(params_u);
  fmt::print("exc:\n{}\nvrho\n{}\n", format_matrix(res1.exc),
             format_matrix(res1.vrho));

  params_u.rho = params.rho.replicate(2, 1);
  fmt::print("Rho block:\n{}\n", format_matrix(params_u.rho));
  auto res2 = lda_u.evaluate(params_u);
  fmt::print("exc:\n{}\nvrho\n{}\n", format_matrix(res2.exc),
             format_matrix(res2.vrho));
}

TEST_CASE("GGA (PBE) exchange energy density", "[gga]") {
  using occ::util::all_close;
  namespace block = occ::qm::block;
  occ::dft::DensityFunctional gga("xc_gga_x_pbe");
  occ::dft::DensityFunctional gga_u("xc_gga_x_pbe", true);
  occ::Mat rho(8, 4);
  rho << 3.009700173159170558e-02, -6.373586084157208120e-02,
      -0.000000000000000000e+00, 1.865655330995227498e-02,
      3.009700173159170558e-02, -0.000000000000000000e+00,
      -6.373586084157208120e-02, 1.865655330995227498e-02,
      1.508591677559790178e-01, -0.000000000000000000e+00,
      -0.000000000000000000e+00, 1.303514966003518905e-01,
      1.775122853194434636e-01, -0.000000000000000000e+00,
      -0.000000000000000000e+00, 7.842601108050306635e-02,
      3.009700173159170558e-02, -6.373586084157208120e-02,
      -0.000000000000000000e+00, 1.865655330995227498e-02,
      3.009700173159170558e-02, -0.000000000000000000e+00,
      -6.373586084157208120e-02, 1.865655330995227498e-02,
      1.508591677559790178e-01, -0.000000000000000000e+00,
      -0.000000000000000000e+00, 1.303514966003518905e-01,
      1.775122853194434636e-01, -0.000000000000000000e+00,
      -0.000000000000000000e+00, 7.842601108050306635e-02;
  occ::dft::DensityFunctional::Params params(
      4, occ::dft::DensityFunctional::Family::GGA,
      occ::qm::SpinorbitalKind::Restricted);
  REQUIRE(params.rho.size() == 4);
  params.rho.col(0) = block::a(rho).col(0);
  auto rho_a = block::a(rho), rho_b = block::b(rho);
  fmt::print("Rho_a:\n{}\n", format_matrix(rho_a));
  params.sigma.col(0) = rho_a.col(1).array() * rho_a.col(1).array() +
                        rho_a.col(2).array() * rho_a.col(2).array() +
                        rho_a.col(3).array() * rho_a.col(3).array();
  fmt::print("GGA-----\nRho:\n{}\n\nsigma\n{}\n", format_matrix(params.rho),
             format_matrix(params.sigma));
  auto res = gga.evaluate(params);
  fmt::print("exc:\n{}\nvrho\n{}\nvsigma\n{}\n", format_matrix(res.exc),
             format_matrix(res.vrho), format_matrix(res.vsigma));

  occ::Vec expected_exc(4);
  expected_exc << -0.27851489, -0.27851489, -0.39899553, -0.41654061;
  REQUIRE(all_close(expected_exc, res.exc, 1e-6));

  occ::dft::DensityFunctional::Params params_u(
      4, occ::dft::DensityFunctional::Family::GGA,
      occ::qm::SpinorbitalKind::Unrestricted);
  REQUIRE(params_u.rho.size() == 8);
  params_u.rho.col(0) = rho_a.col(0);
  params_u.rho.col(1) = rho_b.col(0);
  params_u.sigma.col(0) = rho_a.col(1).array() * rho_a.col(1).array() +
                          rho_a.col(2).array() * rho_a.col(2).array() +
                          rho_a.col(3).array() * rho_a.col(3).array();
  params_u.sigma.col(1) = rho_a.col(1).array() * rho_b.col(1).array() +
                          rho_a.col(2).array() * rho_b.col(2).array() +
                          rho_a.col(3).array() * rho_b.col(3).array();
  params_u.sigma.col(2) = rho_b.col(1).array() * rho_b.col(1).array() +
                          rho_b.col(2).array() * rho_b.col(2).array() +
                          rho_b.col(3).array() * rho_b.col(3).array();
  fmt::print("rho_xyz\n{}\n{}\n", format_matrix(rho_a.block(0, 1, 4, 3)),
             format_matrix(rho_b.block(0, 1, 4, 3)));
  fmt::print("\n\nRho interleaved:\n{}\nsigma\n{}\n",
             format_matrix(params_u.rho), format_matrix(params_u.sigma));
  auto res1 = gga_u.evaluate(params_u);
  fmt::print("exc:\n{}\nvrho\n{}\nvsigma\n{}\n", format_matrix(res1.exc),
             format_matrix(res1.vrho), format_matrix(res1.vsigma));
  // assert(all_close(expected_exc, res1.exc, 1e-6));
}

TEST_CASE("MGGA") {
  occ::dft::DensityFunctional mgga("xc_mgga_x_tpss");
  occ::dft::DensityFunctional mgga_c("xc_mgga_c_tpss");
  occ::Mat rho(4, 6);
  rho << 0.06019401627252133, -0.12747174847145987, -0, 0.03731311973522952,
      0.09472176570942804, 0.036634279981580156, 0.06019401627252133, -0,
      -0.12747174847145987, 0.03731311973522952, 0.09472176570942804,
      0.036634279981580156, 0.30171849914696935, -0, -0, 0.26070301592021455,
      -2.594981941107205, 0.02815789498408782, 0.3550246251878335, -0, -0,
      0.15685208520532756, -6.307746108179051, 0.008662278222335566;
  fmt::print("rho =\n{}\n", format_matrix(rho));

  occ::dft::DensityFunctional::Params params(
      4, occ::dft::DensityFunctional::Family::MGGA,
      occ::qm::SpinorbitalKind::Restricted);
  params.rho.col(0) = rho.col(0);
  params.sigma.col(0) = rho.col(1).array() * rho.col(1).array() +
                        rho.col(2).array() * rho.col(2).array() +
                        rho.col(3).array() * rho.col(3).array();
  params.laplacian.col(0) = rho.col(4);
  params.tau.col(0) = rho.col(5);
  occ::Vec expected_exc(4);
  expected_exc << -0.33175882, -0.33175882, -0.56154382, -0.59257418;
  auto res = mgga.evaluate(params);
  fmt::print("Expected exc TPSSx\n{}\n", format_matrix(expected_exc));
  fmt::print("MGGA exc TPSSx\n{}\n", format_matrix(res.exc));
  fmt::print("Difference\n{}\n", format_matrix(res.exc - expected_exc));
  REQUIRE(occ::util::all_close(expected_exc, res.exc, 1e-6));
  occ::Vec expected_exc_c(4);
  expected_exc_c << -0.02276044, -0.02276044, -0.04168478, -0.04268936;
  auto res_c = mgga_c.evaluate(params);
  fmt::print("Expected exc TPSSc\n{}\n", format_matrix(expected_exc_c));
  fmt::print("MGGA exc TPSSc\n{}\n", format_matrix(res_c.exc));
  fmt::print("Difference\n{}\n", format_matrix(res_c.exc - expected_exc_c));
  REQUIRE(occ::util::all_close(expected_exc_c, res_c.exc, 1e-6));
  fmt::print("MGGA vrho TPSSc\n{}\n", format_matrix(res_c.vrho));
  fmt::print("MGGA vsigma TPSSc\n{}\n", format_matrix(res_c.vsigma));
  fmt::print("MGGA vlaplacian TPSSc\n{}\n", format_matrix(res_c.vlaplacian));
  fmt::print("MGGA vtau TPSSc\n{}\n", format_matrix(res_c.vtau));
  occ::Vec expected_vrho_c(4), expected_vsigma_c(4), expected_vtau_c(4),
      expected_vlapl_c(4);
  expected_vrho_c << -5.57565777e-02, -5.57565777e-02, -8.00593613e-02,
      -8.53775165e-02;
  expected_vsigma_c << 3.91761083e-02, 3.91761083e-02, 1.47458233e-01,
      5.51608074e-01;
  expected_vlapl_c << 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
      0.00000000e+00;
  expected_vtau_c << 1.10283011e-03, 1.10283011e-03, -3.50002323e-01,
      -1.56487879e+00;
  REQUIRE(occ::util::all_close(expected_vrho_c, res_c.vrho, 1e-6));
  REQUIRE(occ::util::all_close(expected_vsigma_c, res_c.vsigma, 1e-6));
  REQUIRE(occ::util::all_close(expected_vtau_c, res_c.vtau, 1e-6));
  REQUIRE(occ::util::all_close(expected_vlapl_c, res_c.vlaplacian, 1e-6));
}

// Grid
using occ::util::all_close;

TEST_CASE("Lebedev grid construction", "[grid]") {
  auto grid = occ::numint::grid::lebedev(110);
  fmt::print("grid:\n{}\n", format_matrix(grid));
  REQUIRE(grid.rows() == 110);
  REQUIRE(grid.cols() == 4);

  /*
  BENCHMARK("Lebedev 86") {
      return occ::numint::grid::lebedev(86);
  };0

  BENCHMARK("Lebedev 590") {
      return occ::numint::grid::lebedev(590);
  };

  BENCHMARK("Lebedev 5810") {
      return occ::numint::grid::lebedev(5810);
  };
  */
}

TEST_CASE("Becke radial grid points", "[radial]") {
  auto radial = occ::numint::generate_becke_radial_grid(3, 0.6614041435977716);
  occ::Vec3 expected_pts{9.21217133, 0.66140414, 0.04748668};
  occ::Vec3 expected_weights{77.17570606, 1.3852416, 0.39782349};
  fmt::print("Becke radial grid:\n{} == {}\n{} == {}\n",
             format_matrix(radial.points), format_matrix(expected_pts),
             format_matrix(radial.weights), format_matrix(expected_weights));

  REQUIRE(all_close(radial.points, expected_pts, 1e-5));
  REQUIRE(all_close(radial.weights, expected_weights, 1e-5));
  /*
  BENCHMARK("Becke radial 10") {
      return occ::numint::generate_becke_radial_grid(10);
  };

  BENCHMARK("Becke radial 50") {
      return occ::numint::generate_becke_radial_grid(10);
  };

  BENCHMARK("Becke radial 80") {
      return occ::numint::generate_becke_radial_grid(10);
  };
  */
}

TEST_CASE("Gauss-Chebyshev radial grid points", "[radial]") {
  auto radial = occ::numint::generate_gauss_chebyshev_radial_grid(3);
  occ::Vec3 expected_pts{8.66025404e-01, 6.123234e-17, -8.66025404e-01};
  occ::Vec3 expected_weights{1.04719755, 1.04719755, 1.04719755};
  fmt::print("Gauss-Chebyshev radial grid:\n{} == {}\n{} == {}\n",
             format_matrix(radial.points), format_matrix(expected_pts),
             format_matrix(radial.weights), format_matrix(expected_weights));

  REQUIRE(all_close(radial.points, expected_pts, 1e-5));
  REQUIRE(all_close(radial.weights, expected_weights, 1e-5));
}

TEST_CASE("Mura-Knowles radial grid points", "[radial]") {
  auto radial = occ::numint::generate_mura_knowles_radial_grid(3, 1);
  occ::Vec3 expected_pts{0.02412997, 0.69436324, 4.49497829};
  occ::Vec3 expected_weights{0.14511628, 1.48571429, 8.57142857};
  fmt::print("Mura-Knowles radial grid:\n{} == {}\n{} == {}\n",
             format_matrix(radial.points), format_matrix(expected_pts),
             format_matrix(radial.weights), format_matrix(expected_weights));

  REQUIRE(all_close(radial.points, expected_pts, 1e-5));
  REQUIRE(all_close(radial.weights, expected_weights, 1e-5));
  /*
  BENCHMARK("Becke radial 10") {
      return occ::numint::generate_becke_radial_grid(10);
  };

  BENCHMARK("Becke radial 50") {
      return occ::numint::generate_becke_radial_grid(10);
  };

  BENCHMARK("Becke radial 80") {
      return occ::numint::generate_becke_radial_grid(10);
  };
  */
}

TEST_CASE("Treutler-Alrichs radial grid points", "[radial]") {
  auto radial = occ::numint::generate_treutler_alrichs_radial_grid(3);
  occ::Vec3 expected_pts{0.10934791, 1, 3.82014324};
  occ::Vec3 expected_weights{0.34905607, 1.60432893, 4.51614622};
  fmt::print("Treutler-Alrichs radial grid:\n{} == {}\n{} == {}\n",
             format_matrix(radial.points), format_matrix(expected_pts),
             format_matrix(radial.weights), format_matrix(expected_weights));

  REQUIRE(all_close(radial.points, expected_pts, 1e-5));
  REQUIRE(all_close(radial.weights, expected_weights, 1e-5));
}

TEST_CASE("Euler-Maclaurin radial grid points", "[radial]") {
  auto radial = occ::numint::generate_euler_maclaurin_radial_grid(10, 1.2);
  occ::Vec expected_pts(9);
  occ::Vec expected_weights(9);

  expected_pts << 0.0148148, 0.0750000, 0.2204082, 0.5333333, 1.2000000,
      2.7000000, 6.5333333, 19.2000000, 97.2000000;

  expected_weights << 0.7225637E-05, 0.5273438E-03, 0.1019750E-01,
      0.1264198E+00, 0.1382400E+01, 0.1640250E+02, 0.2655921E+03, 0.8847360E+04,
      0.2040733E+07;

  fmt::print("Euler- Maclaurin radial grid found:\n{}\nexpected\n{}\n",
             format_matrix(radial.points), format_matrix(expected_pts));
  fmt::print("weights found:\n{}\nexpected\n{}\n",
             format_matrix(radial.weights), format_matrix(expected_weights));

  REQUIRE(all_close(radial.points, expected_pts, 1e-5));
  REQUIRE(all_close(radial.weights, expected_weights, 1e-5));
}

TEST_CASE("Becke partitioned atom grid H2", "[grid]") {
  std::vector<occ::core::Atom> atoms{{1, 0.0, 0.0, 0.0},
                                     {1, 0.0, 0.0, 1.39839733}};
  auto basis = occ::gto::AOBasis::load(atoms, "sto-3g");
  occ::numint::MolecularGrid mgrid(basis);

  auto grid = mgrid.get_partitioned_atom_grid(0);
}

TEST_CASE("COSX grids reproduce ORCA 6.1 GRIDX 1/2/3", "[grid][cosx]") {
  using occ::numint::COSXGridLevel;
  const std::array<COSXGridLevel, 3> levels{
      COSXGridLevel::Grid1, COSXGridLevel::Grid2, COSXGridLevel::Grid3};

  SECTION("free-atom grids: point counts and weight sums") {
    // From the grids ORCA 6.1.1 writes for the free atom (HF/def2-SVP,
    // RIJCOSX): number of points and sum of weights per level.
    struct Ref {
      int z;
      std::array<size_t, 3> npts;
      std::array<double, 3> wsum;
    };
    const std::vector<Ref> refs{
        {1, {450, 822, 1806}, {6.9251831012e+03, 2.1530956564e+04, 5.7334681638e+04}},
        {6, {772, 1892, 4224}, {5.5346599672e+03, 4.0150294697e+04, 4.1991784645e+04}},
        {16, {1978, 1978, 5032}, {1.0284355589e+04, 1.0284355589e+04, 3.1302520938e+04}},
        {53, {6268, 6268, 6268}, {6.6838320940e+05, 6.6838320940e+05, 6.6838320940e+05}},
        {86, {7880, 7880, 7880}, {5.4506338490e+06, 5.4506338490e+06, 5.4506338490e+06}},
    };
    for (const auto &ref : refs) {
      for (int l = 0; l < 3; l++) {
        const auto settings = occ::numint::GridSettings::for_cosx(levels[l]);
        const auto grid = occ::numint::generate_atom_grid(ref.z, settings);
        CAPTURE(ref.z, l + 1);
        REQUIRE(grid.num_points() == ref.npts[l]);
        REQUIRE(grid.weights.sum() == Catch::Approx(ref.wsum[l]).epsilon(1e-8));
      }
    }
    // Outermost carbon GRIDX 1 shell, r = xi / ln2 * ln(2 / (1 - x_1)).
    const auto c1 = occ::numint::generate_atom_grid(
        6, occ::numint::GridSettings::for_cosx(COSXGridLevel::Grid1));
    REQUIRE(c1.points.colwise().norm().maxCoeff() ==
            Catch::Approx(9.09430128).epsilon(1e-8));
  }

  SECTION("water: partitioned point counts match ORCA") {
    // ORCA prints 1652 / 3498 / 7780 COSX grid points for this water.
    std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0},
                                       {1, 0.0, 0.757, 0.587},
                                       {1, 0.0, -0.757, 0.587}};
    for (auto &a : atoms) {
      a.x *= occ::units::ANGSTROM_TO_BOHR;
      a.y *= occ::units::ANGSTROM_TO_BOHR;
      a.z *= occ::units::ANGSTROM_TO_BOHR;
    }
    auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");
    const std::array<std::array<size_t, 2>, 3> expected{
        {{772, 440}, {1886, 806}, {4224, 1778}}};
    for (int l = 0; l < 3; l++) {
      occ::numint::MolecularGrid grid(
          basis, occ::numint::GridSettings::for_cosx(levels[l]));
      CAPTURE(l + 1);
      REQUIRE(grid.get_partitioned_atom_grid(0).num_points() == expected[l][0]);
      REQUIRE(grid.get_partitioned_atom_grid(1).num_points() == expected[l][1]);
      REQUIRE(grid.get_partitioned_atom_grid(2).num_points() == expected[l][1]);
    }
  }
}

// Seminumerical Exchange

TEST_CASE("Water seminumerical exchange approximation", "[scf]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
  basis.set_pure(false);
  auto hf = occ::qm::HartreeFock(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  double e = scf.compute_scf_energy();

  occ::numint::GridSettings settings = occ::numint::GridSettings::for_sgx(50);
  fmt::print("Construct\n");
  occ::dft::cosx::SemiNumericalExchange sgx(basis, settings);
  fmt::print("Construct done\n");

  occ::timing::StopWatch<2> sw;
  sw.start(0);
  fmt::print("Compute K SGX\n");
  occ::Mat result = sgx.compute_K(scf.ctx.mo);
  sw.stop(0);
  fmt::print("Compute K SGX done\n");
  sw.start(1);
  occ::qm::JKPair jk_exact = hf.compute_JK(scf.ctx.mo, occ::Mat());
  sw.stop(1);
  int i, j;
  fmt::print("K - Kexact: {:12.8f}\n",
             (result - jk_exact.K).array().cwiseAbs().maxCoeff(&i, &j));
  /*
  const auto &bf2shell = sgx.engine().aobasis().bf_to_shell();
  int s1 = bf2shell[i];
  const auto &sh1 = sgx.engine().aobasis()[s1];
  int s2 = bf2shell[i];
  const auto &sh2 = sgx.engine().aobasis()[s2];

  fmt::print("Shells:\n");
  std::cout << s1 << sh1 << '\n' << s2 << sh2 << '\n';
  int bf1 = sgx.engine().aobasis().first_bf()[s1];
  int bf2 = sgx.engine().aobasis().first_bf()[s2];

  fmt::print("K SGX\n{}\n", result.block(bf1, bf2, sh1.size(), sh2.size()));
  fmt::print("K exact\n{}\n", Kexact.block(bf1, bf2, sh1.size(), sh2.size()));
  */
  fmt::print("Speedup = ({} vs. {}) {:.3f} times\n", sw.read(0), sw.read(1),
             sw.read(1) / sw.read(0));

  occ::timing::print_timings();
}

// Regression test for the COSX shell-pair screen. The ESP integrals it builds
// decay as 1/R, so screening shell pairs on their distance from a grid batch
// silently discards the Coulomb tail of the exchange build. That error is
// invisible on a compact, low-angular-momentum system, so use two separated
// water molecules in a basis with f functions: pairs on one monomer sit well
// outside any plausible distance cutoff from the other monomer's grid points.
TEST_CASE("COSX exchange vs exact for separated fragments",
          "[cosx][screening]") {
  // Blind-test target II (C5H3NOS), the smallest case from the ~wB97X/def2-TZVP
  // run where the COSX SCF collapsed. Bohr.
  std::vector<occ::core::Atom> atoms{{16, 0.70095611, 14.44824124, 5.66653276},
                                     {6, 1.12098554, 17.39789585, 6.89695234},
                                     {1, 0.63334171, 19.04076706, 5.77014644},
                                     {6, 2.01750941, 17.31671322, 9.36274257},
                                     {8, 2.54504535, 19.31706391, 10.86036943},
                                     {1, 2.18800050, 20.94649916, 9.96887223},
                                     {6, 2.33505898, 14.81584967, 10.26058925},
                                     {1, 2.96753142, 14.35460531, 12.15466175},
                                     {6, 1.68612703, 13.04041418, 8.44930566},
                                     {6, 1.69372373, 10.40847922, 8.67892628},
                                     {7, 1.67819018, 8.20736402, 8.83065239}};

  auto basis = occ::gto::AOBasis::load(atoms, "def2-tzvp");
  basis.set_pure(false);
  REQUIRE(basis.l_max() == 3); // f functions must be present

  // Density fitting for the SCF: fast, and independent of the COSX path
  // under test.
  auto hf = occ::qm::HartreeFock(basis);
  hf.set_density_fitting_basis("def2-universal-jkfit");
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  const auto &mo = scf.ctx.mo;

  occ::qm::IntegralEngine engine(basis);
  occ::Mat K_exact =
      engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Restricted, mo).K;

  // A quadrature error falls as the grid is refined. A screening error does
  // not: dropped shell pairs stay dropped however many points you add. That
  // difference is the assertion here - a distance-based pair screen plateaus
  // around 8e-3 across all three grid levels, while the charge x density
  // screen converges 5.8e-3 -> 5.8e-4 -> 9.9e-5.
  std::vector<double> err;
  for (auto level : {occ::numint::COSXGridLevel::Grid1,
                     occ::numint::COSXGridLevel::Grid2,
                     occ::numint::COSXGridLevel::Grid3}) {
    occ::qm::cosx::SemiNumericalExchange sgx(
        basis, occ::numint::GridSettings::for_cosx(level));
    sgx.set_use_esp(true);
    occ::Mat K_cosx = sgx.compute_K(mo);
    err.push_back((K_cosx - K_exact).cwiseAbs().maxCoeff());
    fmt::print("COSX {} K max error vs exact: {:.3e}\n",
               occ::numint::cosx_grid_level_to_string(level), err.back());
  }

  REQUIRE(err.back() < 5e-4);          // Grid3 is genuinely accurate
  REQUIRE(err.back() < err.front() / 5); // and the error is grid-limited
}

TEST_CASE("COSX long-range (range-separated) exchange vs exact",
          "[cosx][range-separated]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
  basis.set_pure(false);
  auto hf = occ::qm::HartreeFock(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  const auto &mo = scf.ctx.mo;

  const double omega = 0.3;

  // Exact 4-center references via libcint (omega > 0 = long-range erf operator)
  occ::qm::IntegralEngine engine(basis);
  auto jk_full =
      engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Restricted, mo);
  engine.set_range_separated_omega(omega);
  auto jk_lr =
      engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Restricted, mo);

  // The long-range exchange must be strictly smaller in magnitude than the
  // full-Coulomb exchange (erf attenuates).
  REQUIRE(jk_lr.K.cwiseAbs().maxCoeff() < jk_full.K.cwiseAbs().maxCoeff());

  // COSX full-Coulomb and long-range exchange on the same grid
  occ::numint::GridSettings settings = occ::numint::GridSettings::for_sgx(110);

  occ::qm::cosx::SemiNumericalExchange sgx_full(basis, settings);
  sgx_full.set_use_esp(true);  // ESP path (as used in production via HartreeFock)
  occ::Mat K_full = sgx_full.compute_K(mo);
  double err_full = (K_full - jk_full.K).array().cwiseAbs().maxCoeff();

  occ::qm::cosx::SemiNumericalExchange sgx_lr(basis, settings);
  sgx_lr.set_use_esp(true);
  occ::Mat K_lr = sgx_lr.compute_K(mo, std::numeric_limits<double>::epsilon(), occ::Mat(), omega);
  double err_lr = (K_lr - jk_lr.K).array().cwiseAbs().maxCoeff();

  fmt::print("COSX K max error vs exact: full={:.3e}  long-range={:.3e}\n",
             err_full, err_lr);

  // The range-separated build is correct if its grid error is no worse than
  // the full-Coulomb grid error (the erf operator is smoother, so this is a
  // conservative bound). This isolates RS correctness from absolute grid
  // quality.
  REQUIRE(err_lr < std::max(2.0 * err_full, 1e-4));
}

TEST_CASE("COSX fused range-separated vs two-call",
          "[cosx][rsbench][.]") {
  // Benzene (Angstrom), a medium system where COSX is meaningful.
  occ::IVec nums(12);
  nums << 6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1;
  occ::Mat3N pos(3, 12);
  pos << 0.00000, 1.20897, 1.20897, 0.00000, -1.20897, -1.20897, 0.00000,
      2.14800, 2.14800, 0.00000, -2.14800, -2.14800, // x
      1.39600, 0.69800, -0.69800, -1.39600, -0.69800, 0.69800, 2.48000,
      1.24000, -1.24000, -2.48000, -1.24000, 1.24000, // y
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;             // z
  occ::core::Molecule mol(nums, pos);

  auto basis = occ::gto::AOBasis::load(mol.atoms(), "def2-svp");
  basis.set_pure(true);
  auto hf = occ::qm::HartreeFock(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  const auto &mo = scf.ctx.mo;

  occ::numint::GridSettings settings = occ::numint::GridSettings::for_sgx(110);
  occ::qm::cosx::SemiNumericalExchange sgx(basis, settings);
  sgx.set_use_esp(true);

  // ωB97X-style coefficients (both operators genuinely needed).
  const double alpha = 1.0, beta = -0.842294, omega = 0.3;

  auto two_call = [&]() {
    occ::Mat Kf = sgx.compute_K(mo, std::numeric_limits<double>::epsilon(), occ::Mat(), 0.0);
    occ::Mat Klr = sgx.compute_K(mo, std::numeric_limits<double>::epsilon(), occ::Mat(), omega);
    return occ::Mat((alpha + beta) * Kf - beta * Klr);
  };
  auto fused = [&]() {
    return sgx.compute_K_range_separated(mo, alpha, beta, omega);
  };

  // Correctness: fused must equal the two-call combination.
  occ::Mat K_two = two_call();
  occ::Mat K_fused = fused();
  double diff = (K_two - K_fused).array().cwiseAbs().maxCoeff();
  fmt::print("fused vs two-call max |dK|: {:.3e}\n", diff);
  REQUIRE(diff < 1e-10);

  // Timing (warm up once, then time a loop in a single interval each).
  const int reps = 5;
  two_call();
  fused();
  occ::timing::StopWatch<2> sw;
  sw.start(0);
  for (int i = 0; i < reps; ++i)
    two_call();
  sw.stop(0);
  sw.start(1);
  for (int i = 0; i < reps; ++i)
    fused();
  sw.stop(1);
  double t_two = sw.read(0) / reps, t_fused = sw.read(1) / reps;
  fmt::print("benzene/def2-svp nbf={}  COSX RSH K: two-call={:.4f}s  "
             "fused={:.4f}s  speedup={:.2f}x\n",
             basis.nbf(), t_two, t_fused, t_two / t_fused);
}

TEST_CASE("wB97X range-separated SCF: COSX exchange matches exact",
          "[cosx][range-separated][scf]") {
  occ::Vec3 O{0.000000000, 0.000000000, 0.117176000};
  occ::Vec3 H1{0.000000000, 0.755453000, -0.468704000};
  occ::Vec3 H2{0.000000000, -0.755453000, -0.468704000};
  occ::Mat3N pos(3, 3);
  pos << O(0), H1(0), H2(0), O(1), H1(1), H2(1), O(2), H1(2), H2(2);
  occ::IVec atomic_numbers(3);
  atomic_numbers << 8, 1, 1;
  occ::core::Molecule mol(atomic_numbers, pos);

  // Reference: exact 4-center wB97X (range separation handled by libcint).
  double e_exact;
  {
    auto basis = occ::gto::AOBasis::load(mol.atoms(), "6-31G");
    basis.set_pure(true);
    occ::dft::DFT dft("wb97x", basis);
    REQUIRE(dft.range_separated_parameters().omega != 0.0);
    occ::qm::SCF<occ::dft::DFT> scf(dft);
    e_exact = scf.compute_scf_energy();
  }

  // COSX: both the full-range and long-range exact-exchange builds are
  // evaluated seminumerically (exercises the refactored RSH orchestration).
  double e_cosx;
  {
    auto basis = occ::gto::AOBasis::load(mol.atoms(), "6-31G");
    basis.set_pure(true);
    occ::dft::DFT dft("wb97x", basis);
    dft.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
    occ::qm::SCF<occ::dft::DFT> scf(dft);
    e_cosx = scf.compute_scf_energy();
  }

  fmt::print("wB97X/6-31G  E(exact)={:.8f}  E(COSX)={:.8f}  dE={:.2e}\n",
             e_exact, e_cosx, e_cosx - e_exact);
  REQUIRE(std::abs(e_cosx - e_exact) < 2e-4);
}

TEST_CASE("wB97X open-shell (UKS) range-separated: COSX matches exact",
          "[cosx][range-separated][unrestricted][scf]") {
  // OH radical (doublet) - genuine open shell (alpha != beta density).
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 1.8324}};

  auto run = [&](bool use_cosx) {
    auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
    basis.set_pure(true);
    occ::dft::DFT dft("wb97x", basis);
    if (use_cosx)
      dft.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
    occ::qm::SCF<occ::dft::DFT> scf(dft, occ::qm::SpinorbitalKind::Unrestricted);
    scf.set_charge_multiplicity(0, 2); // neutral doublet
    return scf.compute_scf_energy();
  };

  double e_exact = run(false);
  double e_cosx = run(true); // fused unrestricted RS path (per-spin single sweep)
  fmt::print("UKS wB97X/6-31G OH:  E(exact)={:.8f}  E(COSX)={:.8f}  dE={:.2e}\n",
             e_exact, e_cosx, e_cosx - e_exact);
  REQUIRE(std::abs(e_cosx - e_exact) < 2e-4);
}

TEST_CASE("Composite hybrids (pbe0 = 0.75 PBE_x + PBE_c + 0.25 HF) match "
          "libxc's single-id pbeh",
          "[dft][method][scf]") {
  // b86bpbeh takes the same path but lives only in share/methods
  for (const auto *name : {"pbe0", "pbe1pbe"}) {
    auto method = occ::dft::get_dft_method(name);
    REQUIRE(method.exchange_factor() == Approx(0.25));
    REQUIRE(method.functionals[0].scale_factor() == Approx(0.75));
  }

  // RKS water and UKS OH radical: the composite must reproduce hyb_gga_xc_pbeh
  // (same weights, same components), not plain PBE.
  occ::Vec3 O{0.000000000, 0.000000000, 0.117176000};
  occ::Vec3 H1{0.000000000, 0.755453000, -0.468704000};
  occ::Vec3 H2{0.000000000, -0.755453000, -0.468704000};
  occ::Mat3N pos(3, 3);
  pos << O(0), H1(0), H2(0), O(1), H1(1), H2(1), O(2), H1(2), H2(2);
  occ::IVec atomic_numbers(3);
  atomic_numbers << 8, 1, 1;
  occ::core::Molecule water(atomic_numbers, pos);
  std::vector<occ::core::Atom> oh{{8, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 1.8324}};

  auto run = [](const std::vector<occ::core::Atom> &atoms,
                const std::string &method, bool unrestricted) {
    auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
    basis.set_pure(true);
    occ::dft::DFT dft(method, basis);
    occ::qm::SCF<occ::dft::DFT> scf(
        dft, unrestricted ? occ::qm::SpinorbitalKind::Unrestricted
                          : occ::qm::SpinorbitalKind::Restricted);
    if (unrestricted)
      scf.set_charge_multiplicity(0, 2);
    return scf.compute_scf_energy();
  };

  for (bool u : {false, true}) {
    const auto &atoms = u ? oh : water.atoms();
    double e_pbeh = run(atoms, "pbeh", u);
    double e_pbe0 = run(atoms, "pbe0", u);
    double e_pbe = run(atoms, "pbe", u);
    fmt::print("{} pbeh={:.10f} pbe0={:.10f} pbe={:.10f}\n", u ? "UKS" : "RKS",
               e_pbeh, e_pbe0, e_pbe);
    REQUIRE(e_pbe0 == Approx(e_pbeh).margin(1e-7));
    REQUIRE(std::abs(e_pbe0 - e_pbe) > 1e-3);
  }
}

TEST_CASE("COSX geometric screening robust for diffuse basis",
          "[cosx][diffuse][screening]") {
  // Augmented (diffuse) basis: the geometric screen must not drop the
  // long-extent diffuse pairs. Compare screened COSX K against exact.
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "aug-pcseg-1");
  basis.set_pure(true);
  auto hf = occ::qm::HartreeFock(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  const auto &mo = scf.ctx.mo;

  occ::qm::IntegralEngine engine(basis);
  auto jk =
      engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Restricted, mo);

  occ::qm::cosx::SemiNumericalExchange sgx(
      basis, occ::numint::GridSettings::for_sgx(110));
  sgx.set_use_esp(true);
  occ::Mat K = sgx.compute_K(mo);
  double err = (K - jk.K).array().cwiseAbs().maxCoeff();
  fmt::print("COSX aug-pcseg-1 (nbf={}) K error vs exact: {:.3e}\n",
             (int)basis.nbf(), err);
  // Diffuse functions need finer grids for COSX; the point is that screening
  // does not inflate this beyond the normal grid error.
  REQUIRE(err < 1e-3);
}

// The unrestricted COSX build carries different density and symmetrization
// factors from the restricted one (2*D with a 0.5 symmetrization, against
// 2*D with 0.25). Nothing exercised those factors, so check both spin blocks
// against the exact 4-centre exchange for an open-shell system.
TEST_CASE("COSX unrestricted exchange vs exact", "[cosx][unrestricted]") {
  // Methyl radical, planar D3h (Bohr), doublet.
  std::vector<occ::core::Atom> atoms{{6, 0.0, 0.0, 0.0},
                                     {1, 2.0393, 0.0, 0.0},
                                     {1, -1.01965, 1.76608, 0.0},
                                     {1, -1.01965, -1.76608, 0.0}};

  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");
  basis.set_pure(false);
  auto hf = occ::qm::HartreeFock(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(
      hf, occ::qm::SpinorbitalKind::Unrestricted);
  scf.set_charge_multiplicity(0, 2);
  scf.compute_scf_energy();
  const auto &mo = scf.ctx.mo;
  REQUIRE(mo.kind == occ::qm::SpinorbitalKind::Unrestricted);
  REQUIRE(mo.n_alpha != mo.n_beta);

  occ::qm::IntegralEngine engine(basis);
  occ::Mat K_exact =
      engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Unrestricted, mo).K;

  occ::qm::cosx::SemiNumericalExchange sgx(
      basis, occ::numint::GridSettings::for_cosx(
                 occ::numint::COSXGridLevel::Grid3));
  sgx.set_use_esp(true);
  occ::Mat K_cosx = sgx.compute_K(mo);

  REQUIRE(K_cosx.rows() == K_exact.rows());
  REQUIRE(K_cosx.cols() == K_exact.cols());

  const double err_a =
      (occ::qm::block::a(K_cosx) - occ::qm::block::a(K_exact))
          .cwiseAbs()
          .maxCoeff();
  const double err_b =
      (occ::qm::block::b(K_cosx) - occ::qm::block::b(K_exact))
          .cwiseAbs()
          .maxCoeff();
  const double scale = occ::qm::block::a(K_exact).cwiseAbs().maxCoeff();
  fmt::print("COSX unrestricted K error vs exact: alpha={:.3e} beta={:.3e} "
             "(max|K|={:.3e})\n",
             err_a, err_b, scale);

  // A wrong density or symmetrization factor shows up as an error of order
  // max|K| itself, not as grid noise.
  REQUIRE(err_a < 1e-3 * scale);
  REQUIRE(err_b < 1e-3 * scale);
}

// Cost of the shell-pair screen for a single K build, at production settings
// (def2-TZVP, Cartesian, GRIDX 1). Sweeps both screening knobs so the same
// test measures whichever screen the build under test actually implements:
// margin drives the old distance test, f_threshold the charge x density one.
// Reported against the same K with all screening switched off.
TEST_CASE("COSX screening cost", "[cosx][screenbench][.]") {
  // Unscreened (0.0) first: it is the reference the others are measured
  // against. The rest sweep the charge x density cutoff.
  const std::vector<double> thresholds{0.0,  1e-12, 1e-10, 1e-9, 1e-8,
                                       1e-7, 1e-6,  1e-5,  1e-4};

  auto bench = [&](const std::string &name,
                   const std::vector<occ::core::Atom> &atoms) {
    auto basis = occ::gto::AOBasis::load(atoms, "def2-tzvp");
    basis.set_pure(false);
    auto hf = occ::qm::HartreeFock(basis);
    hf.set_density_fitting_basis("def2-universal-jkfit");
    occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
    scf.compute_scf_energy();
    const auto mo = scf.ctx.mo;

    // Grid error at this level, for scale: a screening cutoff is only worth
    // considering while its error stays well under this.
    occ::qm::IntegralEngine engine(basis);
    occ::Mat K_exact =
        engine.coulomb_and_exchange(occ::qm::SpinorbitalKind::Restricted, mo).K;

    for (auto level : {occ::numint::COSXGridLevel::Grid1,
                       occ::numint::COSXGridLevel::Grid2,
                       occ::numint::COSXGridLevel::Grid3}) {
      occ::Mat K_reference;
      for (double threshold : thresholds) {
        occ::qm::cosx::SemiNumericalExchange sgx(
            basis, occ::numint::GridSettings::for_cosx(level));
        sgx.set_use_esp(true);
        occ::qm::cosx::Settings s;
        s.f_threshold = threshold;
        sgx.set_settings(s);

        occ::Mat K = sgx.compute_K(mo); // warm up, precompute pair data
        constexpr int reps = 3;
        occ::timing::StopWatch<1> sw;
        sw.start(0);
        for (int r = 0; r < reps; ++r)
          sgx.compute_K(mo);
        sw.stop(0);

        if (K_reference.size() == 0)
          K_reference = K; // unscreened K on this same grid
        fmt::print("BENCH {} nbf= {} grid= {} thr= {:.0e} time= {:.4f} "
                   "screen_err= {:.2e} grid_err= {:.2e}\n",
                   name, (int)basis.nbf(), (int)level + 1, threshold,
                   sw.read(0) / reps, (K - K_reference).cwiseAbs().maxCoeff(),
                   (K - K_exact).cwiseAbs().maxCoeff());
      }
    }
  };

  // Extended systems: a linear chain is the best case for a distance-based
  // screen, so it flatters the old criterion rather than the new one.
  for (int n : {8}) {
    std::vector<occ::core::Atom> atoms;
    for (int i = 0; i < n; ++i) {
      double z = i * 8.0;
      atoms.push_back({8, 0.0, 0.0, z});
      atoms.push_back({1, 0.0, 1.43, z + 1.1});
      atoms.push_back({1, 0.0, -1.43, z + 1.1});
    }
    bench(fmt::format("{}xH2O", n), atoms);
  }

  // A compact, real molecule: blind-test target II.
  bench("target II", {{16, 0.70095611, 14.44824124, 5.66653276},
                      {6, 1.12098554, 17.39789585, 6.89695234},
                      {1, 0.63334171, 19.04076706, 5.77014644},
                      {6, 2.01750941, 17.31671322, 9.36274257},
                      {8, 2.54504535, 19.31706391, 10.86036943},
                      {1, 2.18800050, 20.94649916, 9.96887223},
                      {6, 2.33505898, 14.81584967, 10.26058925},
                      {1, 2.96753142, 14.35460531, 12.15466175},
                      {6, 1.68612703, 13.04041418, 8.44930566},
                      {6, 1.69372373, 10.40847922, 8.67892628},
                      {7, 1.67819018, 8.20736402, 8.83065239}});
}

TEST_CASE("COSX scaling probe", "[cosx][scaling][.]") {
  for (int n : {2, 4, 8, 16}) {
    std::vector<occ::core::Atom> atoms;
    for (int i = 0; i < n; ++i) {
      double z = i * 8.0; // well-separated water molecules (8 bohr apart)
      atoms.push_back({8, 0.0, 0.0, z});
      atoms.push_back({1, 0.0, 1.43, z + 1.1});
      atoms.push_back({1, 0.0, -1.43, z + 1.1});
    }
    auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
    basis.set_pure(true);
    auto hf = occ::qm::HartreeFock(basis);
    occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
    scf.compute_scf_energy();
    auto mo = scf.ctx.mo;

    occ::qm::cosx::SemiNumericalExchange sgx(
        basis, occ::numint::GridSettings::for_sgx(110));
    sgx.set_use_esp(true);
    sgx.compute_K(mo); // warm up / precompute pairs
    occ::timing::StopWatch<1> sw;
    sw.start(0);
    for (int r = 0; r < 3; ++r)
      sgx.compute_K(mo);
    sw.stop(0);
    fmt::print("n_water={:2d}  nbf={:4d}  COSX K build={:.4f}s\n", n,
               (int)basis.nbf(), sw.read(0) / 3);
  }
}

TEST_CASE("H2 VV10 from ORCA wavefunction") {

  const char *h2_molden_content = R"(
[Molden Format]
[Title]
 Molden file created by orca_2mkl for BaseName=h2

[Atoms] AU
H    1   1          0.0000000000         0.0000000000         0.0000000000 
H    2   1          0.0000000000         0.0000000000         1.3983973391 
[GTO]
  1 0
s   3 1.0 
        3.4252509100         0.2769343610
        0.6239137300         0.2678388518
        0.1688554000         0.0834736696

  2 0
s   3 1.0 
        3.4252509100         0.2769343610
        0.6239137300         0.2678388518
        0.1688554000         0.0834736696

[5D]
[7F]
[9G]
[MO]
 Sym=     1a
 Ene= -5.15449496312014E-01
 Spin= Alpha
 Occup= 2.000000
  1      -0.548842275549
  2      -0.548842275421
 Sym=     1a
 Ene= 5.11943815961741E-01
 Spin= Alpha
 Occup= 0.000000
  1      -1.212451915878
  2       1.212451915935
)";

  std::istringstream molden(h2_molden_content);
  occ::io::MoldenReader reader(molden);
  occ::qm::Wavefunction wfn(reader);
  occ::dft::NonLocalCorrelationFunctional nlc;
  nlc.set_integration_grid(wfn.basis);
  nlc.set_parameters(
      {occ::dft::NonLocalCorrelationFunctional::Kind::VV10, 6.0, 0.01});

  fmt::print("{} atoms read\n", wfn.atoms.size());
  for (const auto &atom : wfn.atoms) {
    fmt::print("{} {:12.5f} {:12.5f} {:12.5f}\n", atom.atomic_number, atom.x,
               atom.y, atom.z);
  }
  fmt::print("wfn num e = {}\n", wfn.num_electrons);
  fmt::print("Mo energies\n{}\n", format_matrix(wfn.mo.energies));
  fmt::print("MO coefficients\n{}\n", format_matrix(wfn.mo.C));
  fmt::print("MO occupied\n{}\n", format_matrix(wfn.mo.Cocc));
  fmt::print("MO D\n{}\n", format_matrix(wfn.mo.D));
  fmt::print("Basis shells {}\n", wfn.basis.size());
  for (const auto &sh : wfn.basis.shells()) {
    fmt::print("Shell {} primitives {}\n", sh.symbol(), sh.num_primitives());
  }
  auto result = nlc(wfn.basis, wfn.mo);
  double expected = 0.008940471;
  fmt::print("NLC = {} vs {}\n", result.energy, expected);
  REQUIRE(result.energy == Catch::Approx(expected));
}

// Hirshfeld charge tests

namespace {

occ::core::Molecule make_h2o_for_hirshfeld() {
  occ::Vec3 O{0.0, 0.0, 0.0};
  occ::Vec3 H1{0.0, -0.757, 0.587};
  occ::Vec3 H2{0.0, 0.757, 0.587};
  occ::Mat3N pos(3, 3);
  pos << O(0), H1(0), H2(0), O(1), H1(1), H2(1), O(2), H1(2), H2(2);
  occ::IVec atomic_numbers(3);
  atomic_numbers << 8, 1, 1;
  return occ::core::Molecule(atomic_numbers, pos);
}

occ::core::Molecule make_ch4_for_hirshfeld() {
  occ::Vec3 C{0.0, 0.0, 0.0};
  occ::Vec3 H1{0.626, 0.626, 0.626};
  occ::Vec3 H2{-0.626, -0.626, 0.626};
  occ::Vec3 H3{-0.626, 0.626, -0.626};
  occ::Vec3 H4{0.626, -0.626, -0.626};
  occ::Mat3N pos(3, 5);
  pos << C(0), H1(0), H2(0), H3(0), H4(0), C(1), H1(1), H2(1), H3(1), H4(1),
      C(2), H1(2), H2(2), H3(2), H4(2);
  occ::IVec atomic_numbers(5);
  atomic_numbers << 6, 1, 1, 1, 1;
  return occ::core::Molecule(atomic_numbers, pos);
}

} // namespace

TEST_CASE("Hirshfeld charges for water", "[hirshfeld]") {
  auto mol = make_h2o_for_hirshfeld();
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "STO-3G");
  occ::qm::HartreeFock hf(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  occ::dft::HirshfeldPartition hirshfeld(basis);
  occ::Vec charges = hirshfeld.calculate(mo);

  // Expected Hirshfeld charges for water molecule with STO-3G
  // Oxygen should be negative, hydrogens positive
  REQUIRE(charges.size() == 3);
  REQUIRE(charges(0) < 0);
  REQUIRE(charges(1) > 0);
  REQUIRE(charges(2) > 0);

  auto volumes = hirshfeld.atom_volumes();
  REQUIRE(volumes.size() == 3);
  REQUIRE(volumes(0) > 0);
  REQUIRE(volumes(1) > 0);
  REQUIRE(volumes(2) > 0);

  // Check conservation of charge
  REQUIRE(charges.sum() == Approx(0.0).margin(1e-8));

  fmt::print("Water Hirshfeld charges:\n{}\n", format_matrix(charges));
  fmt::print("Water atom volumes:\n{}\n", format_matrix(volumes));
  fmt::print("Water free atom volumes:\n{}\n",
             format_matrix(hirshfeld.free_atom_volumes()));
}

TEST_CASE("Hirshfeld charges for methane", "[hirshfeld]") {
  auto mol = make_ch4_for_hirshfeld();
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "STO-3G");
  occ::qm::HartreeFock hf(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  occ::dft::HirshfeldPartition hirshfeld(basis);
  occ::Vec charges = hirshfeld.calculate(mo);

  // Expected Hirshfeld charges for methane with STO-3G
  // Carbon should be slightly negative, hydrogens slightly positive
  REQUIRE(charges.size() == 5);

  // Check approximate charge symmetry for hydrogens
  auto h_charge_avg = (charges(1) + charges(2) + charges(3) + charges(4)) / 4.0;
  REQUIRE(charges(1) == Approx(h_charge_avg).margin(1e-3));
  REQUIRE(charges(2) == Approx(h_charge_avg).margin(1e-3));
  REQUIRE(charges(3) == Approx(h_charge_avg).margin(1e-3));
  REQUIRE(charges(4) == Approx(h_charge_avg).margin(1e-3));

  // Check conservation of charge (allowing for slight numerical error)
  REQUIRE(charges.sum() == Approx(0.0).margin(1e-8));

  fmt::print("Methane Hirshfeld charges:\n{}\n", format_matrix(charges));

  // Test the convenience function. Tolerance is loosened from the default
  // because HirshfeldPartition::calculate uses a parallel grid sum whose
  // thread-local reduction order is nondeterministic, so two invocations on
  // the same wavefunction can differ by O(1e-12). The values are still
  // meaningful to far better than chemical accuracy.
  occ::Vec charges2 = occ::dft::calculate_hirshfeld_charges(basis, mo);
  REQUIRE(charges2.size() == 5);
  REQUIRE(all_close(charges, charges2, 1e-10, 1e-10));
}

TEST_CASE("Hirshfeld multipoles for water", "[hirshfeld]") {
  auto mol = make_h2o_for_hirshfeld();
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "STO-3G");
  occ::qm::HartreeFock hf(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Calculate multipoles up to hexadecapoles (L=4)
  occ::dft::HirshfeldPartition hirshfeld(basis, 4);
  auto multipoles = hirshfeld.calculate_multipoles(mo);

  // Check the number of atoms
  REQUIRE(multipoles.size() == 3);

  // Check that charges match the monopole component
  auto charges = hirshfeld.charges();
  for (size_t i = 0; i < charges.size(); i++) {
    REQUIRE(charges(i) == Approx(multipoles[i].components[0]));
  }

  // Verify that the dipole components for hydrogen atoms are non-zero
  // (due to the asymmetric electron distribution)
  REQUIRE(std::abs(multipoles[1].components[3]) >
          0.01); // H1 z-component should be significant
  REQUIRE(std::abs(multipoles[2].components[3]) >
          0.01); // H2 z-component should be significant

  // Check that quadrupole components follow expected symmetry for water
  // The oxygen atom should have a negative Qzz component due to the lone pairs
  REQUIRE(multipoles[0].components[9] < 0); // Oxygen Qzz

  // Test the convenience function
  auto multipoles2 = occ::dft::calculate_hirshfeld_multipoles(basis, mo, 4);
  REQUIRE(multipoles2.size() == 3);

  // Check that results match between class and convenience function
  for (size_t i = 0; i < multipoles.size(); i++) {
    for (size_t j = 0; j < multipoles[i].components.size(); j++) {
      REQUIRE(multipoles[i].components[j] ==
              Approx(multipoles2[i].components[j]).epsilon(1e-12).margin(1e-12));
    }
  }

  fmt::print("Water Hirshfeld multipoles (oxygen atom):\n{}\n",
             multipoles[0].to_string());
}

TEST_CASE("Hirshfeld multipoles for methane", "[hirshfeld]") {
  auto mol = make_ch4_for_hirshfeld();
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "STO-3G");
  occ::qm::HartreeFock hf(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Calculate multipoles up to hexadecapoles (L=4)
  occ::dft::HirshfeldPartition hirshfeld(basis, 4);
  auto multipoles = hirshfeld.calculate_multipoles(mo);

  // Check the number of atoms
  REQUIRE(multipoles.size() == 5);

  // Print all hydrogen dipole values for inspection
  fmt::print("Hydrogen dipole Z components:\n");
  fmt::print("H1: {}\n", multipoles[1].components[3]);
  fmt::print("H2: {}\n", multipoles[2].components[3]);
  fmt::print("H3: {}\n", multipoles[3].components[3]);
  fmt::print("H4: {}\n", multipoles[4].components[3]);

  // Check the magnitude of dipole components, they should be significant
  REQUIRE(std::abs(multipoles[1].components[3]) > 0.01);
  REQUIRE(std::abs(multipoles[2].components[3]) > 0.01);
  REQUIRE(std::abs(multipoles[3].components[3]) > 0.01);
  REQUIRE(std::abs(multipoles[4].components[3]) > 0.01);

  // Due to the symmetric nature of methane, the carbon atom should have small
  // dipole components Note: These might not be exactly zero due to numerical
  // integration
  REQUIRE(std::abs(multipoles[0].components[1]) < 0.05); // C Dx
  REQUIRE(std::abs(multipoles[0].components[2]) < 0.05); // C Dy
  REQUIRE(std::abs(multipoles[0].components[3]) < 0.05); // C Dz

  fmt::print("Methane Hirshfeld multipoles (carbon atom):\n{}\n",
             multipoles[0].to_string());
}

TEST_CASE("LDA gradient HF", "[dft_gradient]") {
  // Set up a water molecule and basis
  occ::Mat3N pos(3, 2);
  pos.setZero();
  pos(2, 0) = 1.0;
  occ::IVec atomic_numbers(2);
  atomic_numbers << 1, 9;
  occ::core::Molecule mol(atomic_numbers, pos);

  // Create basis and DFT object
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "sto-3g");
  basis.set_pure(true);
  occ::dft::DFT dft("lda_x", basis);

  // Run SCF calculation
  occ::qm::SCF<occ::dft::DFT> scf(dft);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Compute fock gradient
  auto fock_grad = dft.compute_fock_gradient(mo);

  // Basic checks
  REQUIRE(fock_grad.x.rows() == basis.nbf());
  REQUIRE(fock_grad.y.cols() == basis.nbf());
  REQUIRE(fock_grad.z.cols() == basis.nbf());

  // Compute full gradient
  occ::qm::GradientEvaluator<occ::dft::DFT> evaluator(dft);
  auto gradient = evaluator(mo);
  occ::Mat3N expected(3, 2);
  expected << 0.0, 0.0, 0.0, 0.0, -0.0093513386, 0.0093534193;
  fmt::print("Expected:\n{}\n", format_matrix(expected));
  fmt::print("Found:\n{}\n", format_matrix(gradient));
  fmt::print("Diff:\n{}\n", format_matrix(gradient - expected));

  REQUIRE(occ::util::all_close(expected, gradient, 1e-3, 1e-3));
}

TEST_CASE("DFT XC screening matches dense (gradient)", "[dft_gradient][screening]") {
  // Water; GGA exercises the deriv-2 collocation + GGA gradient kernel.
  occ::Mat3N pos(3, 3);
  pos << 0.0, 0.0, 0.0, 0.0, 1.43, -1.43, 0.0, 1.11, 1.11;
  occ::IVec atomic_numbers(3);
  atomic_numbers << 8, 1, 1;
  occ::core::Molecule mol(atomic_numbers, pos);

  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "def2-svp");
  basis.set_pure(true);
  occ::dft::DFT dft("pbe", basis);

  occ::qm::SCF<occ::dft::DFT> scf(dft);
  scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  dft.set_xc_screening_threshold(1e-10);
  occ::qm::GradientEvaluator<occ::dft::DFT> ev_screened(dft);
  occ::Mat3N g_screened = ev_screened(mo);

  dft.set_xc_screening_threshold(0.0); // disable -> dense XC build
  occ::qm::GradientEvaluator<occ::dft::DFT> ev_dense(dft);
  occ::Mat3N g_dense = ev_dense(mo);

  fmt::print("screened-vs-dense gradient max abs diff: {:.3e}\n",
             (g_screened - g_dense).cwiseAbs().maxCoeff());
  REQUIRE(occ::util::all_close(g_screened, g_dense, 1e-8, 1e-8));
}

TEST_CASE("DFT gradient for water", "[dft_gradient]") {
  // Set up a water molecule and basis
  occ::Vec3 O{0.0, 0.0, 0.0};
  occ::Vec3 H1{0.0, -0.757, 0.587};
  occ::Vec3 H2{0.0, 0.757, 0.587};
  occ::Mat3N pos(3, 3);
  pos << O(0), H1(0), H2(0), O(1), H1(1), H2(1), O(2), H1(2), H2(2);
  occ::IVec atomic_numbers(3);
  atomic_numbers << 8, 1, 1;
  occ::core::Molecule mol(atomic_numbers, pos);

  // Create basis and DFT object
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "6-31G");
  basis.set_pure(true);
  occ::dft::DFT dft("b3lyp", basis);

  // Run SCF calculation
  occ::qm::SCF<occ::dft::DFT> scf(dft);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Compute fock gradient
  auto fock_grad = dft.compute_fock_gradient(mo);

  // Basic checks
  REQUIRE(fock_grad.x.rows() == basis.nbf());
  REQUIRE(fock_grad.y.cols() == basis.nbf());
  REQUIRE(fock_grad.z.cols() == basis.nbf());

  // Compute full gradient
  occ::qm::GradientEvaluator<occ::dft::DFT> evaluator(dft);
  auto gradient = evaluator(mo);
  occ::Mat3N expected(3, 3);
  expected << 0.0000000000, 0.0000000000, 0.0000000000, 0.0000000000,
      0.0211113106, -0.0211113106, 0.0121560609, -0.0060818084, -0.0060818084;

  fmt::print("Expected:\n{}\n", format_matrix(expected));
  fmt::print("Found:\n{}\n", format_matrix(gradient));

  fmt::print("Diff:\n{}\n", format_matrix(gradient - expected));

  REQUIRE(occ::util::all_close(expected, gradient, 1e-3, 1e-3));
}

TEST_CASE("wB97X range-separated gradient for water", "[dft_gradient][wb97x]") {
  // Water molecule geometry (same as used in reference calculations)
  occ::Vec3 O{0.000000000, 0.000000000, 0.117176000};
  occ::Vec3 H1{0.000000000, 0.755453000, -0.468704000};
  occ::Vec3 H2{0.000000000, -0.755453000, -0.468704000};
  occ::Mat3N pos(3, 3);
  pos << O(0), H1(0), H2(0), O(1), H1(1), H2(1), O(2), H1(2), H2(2);
  occ::IVec atomic_numbers(3);
  atomic_numbers << 8, 1, 1;
  occ::core::Molecule mol(atomic_numbers, pos);

  // Create basis and DFT object with wB97X functional
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "3-21G");
  basis.set_pure(true);  // Use spherical harmonics to match ORCA
  occ::dft::DFT dft("wb97x", basis);

  // Run SCF calculation
  occ::qm::SCF<occ::dft::DFT> scf(dft);
  double energy = scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Verify range-separated parameters are loaded
  auto rs_params = dft.range_separated_parameters();
  REQUIRE(rs_params.omega != 0.0); // wB97X should have omega parameter
  fmt::print("wB97X parameters: ω={:.6f}, α={:.6f}, β={:.6f}\n", 
             rs_params.omega, rs_params.alpha, rs_params.beta);

  // Compute gradients
  occ::qm::GradientEvaluator<occ::dft::DFT> evaluator(dft);
  auto gradient = evaluator(mo);

  // Expected gradients from ORCA 6.1.0 wB97X/3-21G NORI NOCOSX calculation
  // Format: gradient(coord, atom) where coord=0,1,2 for x,y,z and atom=0,1,2 for O,H1,H2
  occ::Mat3N expected(3, 3);
  expected << -0.000000000,  0.000000000,  0.000000000,    // x: O, H1, H2
              -0.000000000, -0.026426576,  0.026426576,    // y: O, H1, H2
              -0.029214261,  0.014607130,  0.014607130;    // z: O, H1, H2

  fmt::print("wB97X gradient calculation:\n");
  fmt::print("Expected:\n{}\n", format_matrix(expected));
  fmt::print("Found:\n{}\n", format_matrix(gradient));
  fmt::print("Diff:\n{}\n", format_matrix(gradient - expected));

  // Check dimensions
  REQUIRE(gradient.rows() == 3);
  REQUIRE(gradient.cols() == 3);
  REQUIRE(std::isfinite(gradient.sum()));
  
  // Compare with ORCA reference values (allow for small differences due to integral implementations)
  REQUIRE(occ::util::all_close(expected, gradient, 1e-3, 1e-3));
}

// Voronoi charge tests

TEST_CASE("Voronoi basic functionality", "[voronoi]") {
  auto mol = make_h2o_for_hirshfeld();
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "STO-3G");
  occ::qm::HartreeFock hf(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Test class interface
  occ::dft::VoronoiPartition voronoi(basis);
  occ::Vec charges = voronoi.calculate(mo);
  
  // Test convenience function (should give identical results)
  occ::Vec charges2 = occ::dft::calculate_voronoi_charges(basis, mo);

  // Basic validation
  REQUIRE(charges.size() == 3);
  REQUIRE(charges(0) < 0);  // Oxygen negative
  REQUIRE(charges(1) > 0);  // Hydrogens positive  
  REQUIRE(charges(2) > 0);
  REQUIRE(charges.sum() == Approx(0.0).margin(1e-8));  // Charge conservation
  REQUIRE(all_close(charges, charges2));  // Class vs function consistency
  
  auto volumes = voronoi.atom_volumes();
  REQUIRE(volumes.size() == 3);
  REQUIRE((volumes.array() > 0).all());  // All volumes positive
}

TEST_CASE("Voronoi VDW scaling and temperature effects", "[voronoi]") {
  auto mol = make_ch4_for_hirshfeld();
  occ::gto::AOBasis basis = occ::gto::AOBasis::load(mol.atoms(), "STO-3G");
  occ::qm::HartreeFock hf(basis);
  occ::qm::SCF<occ::qm::HartreeFock> scf(hf);
  scf.compute_scf_energy();
  auto mo = scf.molecular_orbitals();

  // Test pure geometric Voronoi
  occ::dft::VoronoiPartition voronoi_geom(basis, 0, 0.1, false);
  occ::Vec charges_geom = voronoi_geom.calculate(mo);

  // Test VDW-scaled Voronoi with optimized temperature
  occ::dft::VoronoiPartition voronoi_vdw(basis, 0, 0.37, true);
  occ::Vec charges_vdw = voronoi_vdw.calculate(mo);

  // Basic validation for both methods
  REQUIRE(charges_geom.size() == 5);
  REQUIRE(charges_vdw.size() == 5);
  REQUIRE(charges_geom.sum() == Approx(0.0).margin(1e-8));
  REQUIRE(charges_vdw.sum() == Approx(0.0).margin(1e-8));

  // Check symmetry preservation for methane hydrogens
  auto h_avg_geom = (charges_geom(1) + charges_geom(2) + charges_geom(3) + charges_geom(4)) / 4.0;
  auto h_avg_vdw = (charges_vdw(1) + charges_vdw(2) + charges_vdw(3) + charges_vdw(4)) / 4.0;

  for (int i = 1; i <= 4; i++) {
    REQUIRE(charges_geom(i) == Approx(h_avg_geom).margin(1e-2));
    REQUIRE(charges_vdw(i) == Approx(h_avg_vdw).margin(1e-2));
  }

  // VDW and geometric should produce different results
  REQUIRE(!all_close(charges_geom, charges_vdw, 1e-3));
}

TEST_CASE("COSX shell extents", "[cosx][screening]") {
  // Create a simple water molecule
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0},
                                     {1, 0.0, -0.757, 0.587},
                                     {1, 0.0, 0.757, 0.587}};

  // Load def2-svp basis for realistic extents
  auto basis = occ::gto::AOBasis::load(atoms, "def2-svp");

  // Create SemiNumericalExchange instance with COSX-appropriate grid
  occ::numint::GridSettings settings = occ::numint::GridSettings::for_sgx(50);
  occ::dft::cosx::SemiNumericalExchange sgx(basis, settings);

  // Verify that shell extents are populated in the engine's basis
  // Note: the extents are set on the internal m_basis, accessed via engine().aobasis()
  const auto &shells = sgx.engine().aobasis().shells();
  REQUIRE(shells.size() > 0);

  fmt::print("COSX shell extent verification:\n");
  fmt::print("{:>5} {:>8} {:>12}\n", "Shell", "L", "Extent");

  size_t num_nonzero = 0;
  for (size_t i = 0; i < shells.size(); i++) {
    const auto &sh = shells[i];
    fmt::print("{:5d} {:>8} {:12.6f}\n", i, sh.symbol(), sh.extent);

    // All extents should be positive (non-zero)
    REQUIRE(sh.extent > 0.0);
    if (sh.extent > 0.0) num_nonzero++;

    // For def2-svp, extents should be reasonable (typically 5-30 Bohr)
    // Very diffuse functions might be larger, but should be < 100 Bohr
    REQUIRE(sh.extent < 100.0);

    // Extents should be at least 1 Bohr for any reasonable basis
    REQUIRE(sh.extent > 1.0);
  }

  // All shells should have non-zero extents
  REQUIRE(num_nonzero == shells.size());

  fmt::print("All {} shells have valid extents\n", shells.size());
}

TEST_CASE("COSX batch bounding sphere", "[cosx][screening]") {
    using namespace occ::dft::cosx;

    // Test with known points
    occ::Mat3N pts(3, 4);
    pts.col(0) << 0.0, 0.0, 0.0;
    pts.col(1) << 2.0, 0.0, 0.0;
    pts.col(2) << 0.0, 2.0, 0.0;
    pts.col(3) << 0.0, 0.0, 2.0;

    auto info = compute_batch_info(pts);

    // Center should be at (0.5, 0.5, 0.5)
    REQUIRE(info.center(0) == Approx(0.5));
    REQUIRE(info.center(1) == Approx(0.5));
    REQUIRE(info.center(2) == Approx(0.5));

    // Radius should be distance from center to corners
    double expected_radius = std::sqrt(0.5*0.5 + 0.5*0.5 + 1.5*1.5);  // to (0,0,2)
    REQUIRE(info.radius == Approx(expected_radius).epsilon(1e-10));

    fmt::print("COSX batch bounding sphere test:\n");
    fmt::print("  Center: ({:.6f}, {:.6f}, {:.6f})\n", info.center(0), info.center(1), info.center(2));
    fmt::print("  Radius: {:.6f}\n", info.radius);
    fmt::print("  Expected radius: {:.6f}\n", expected_radius);
}

TEST_CASE("COSX shell pair screening", "[cosx][screening]") {
    using namespace occ::dft::cosx;
    using namespace occ::qm;

    // Create test shells at different positions
    // Shell 1: at origin with extent 5.0
    // Shell 2: at (3, 0, 0) with extent 5.0
    // Shell 3: at (20, 0, 0) with extent 5.0 (far away)

    std::vector<Shell> shells;
    shells.push_back(Shell(0, {1.0}, {{1.0}}, {0.0, 0.0, 0.0}));
    shells.push_back(Shell(0, {1.0}, {{1.0}}, {3.0, 0.0, 0.0}));
    shells.push_back(Shell(0, {1.0}, {{1.0}}, {20.0, 0.0, 0.0}));

    // Set screening extents manually for test (simulating 1e-6 threshold)
    occ::Vec screening_extents(3);
    screening_extents << 5.0, 5.0, 5.0;

    // Create batch centered at (1, 0, 0) with radius 2.0
    GridBatchInfo batch;
    batch.center = occ::Vec3(1.0, 0.0, 0.0);
    batch.radius = 2.0;

    auto screened = screen_shell_pairs(batch, shells, screening_extents);

    // Shell pairs:
    // (0,0) idx=0: shell 0 at origin, near batch
    // (1,0) idx=1: shells 0 and 1, both near
    // (1,1) idx=2: shell 1 at (3,0,0), near batch
    // (2,0) idx=3: shell 2 at (20,0,0) is far, shell 0 near -> list2
    // (2,1) idx=4: shell 2 far, shell 1 near -> list2
    // (2,2) idx=5: shell 2 far -> list3 (skipped)

    // list1 should have pairs where both shells near: 0, 1, 2
    REQUIRE(screened.list1.size() == 3);

    // list2 should have pairs with one near, one far: 3, 4
    REQUIRE(screened.list2.size() == 2);

    // Total evaluated = list1 + list2 = 5, skipped = 1 (pair 5)
    REQUIRE(screened.list1.size() + screened.list2.size() == 5);

    fmt::print("COSX shell pair screening test:\n");
    fmt::print("  Batch center: ({:.1f}, {:.1f}, {:.1f}), radius: {:.1f}\n",
               batch.center(0), batch.center(1), batch.center(2), batch.radius);
    fmt::print("  List1 (both near): {} pairs\n", screened.list1.size());
    fmt::print("  List2 (one near):  {} pairs\n", screened.list2.size());
    fmt::print("  List3 (skipped):   {} pairs\n", 6 - screened.list1.size() - screened.list2.size());
}

TEST_CASE("SHARK-style shell list screening", "[cosx][shark][screening]") {
    using namespace occ::dft::cosx;
    using occ::gto::Shell;

    // Create test shells at different distances
    // Shell 0: at origin with extent 5.0
    // Shell 1: at (3, 0, 0) with extent 5.0
    // Shell 2: at (20, 0, 0) with extent 5.0 (far away)

    std::vector<Shell> shells;
    shells.push_back(Shell(0, {1.0}, {{1.0}}, {0.0, 0.0, 0.0}));
    shells.push_back(Shell(0, {1.0}, {{1.0}}, {3.0, 0.0, 0.0}));
    shells.push_back(Shell(0, {1.0}, {{1.0}}, {20.0, 0.0, 0.0}));

    // Set screening extents manually for test
    occ::Vec screening_extents(3);
    screening_extents << 5.0, 5.0, 5.0;

    // Create batch centered at (1, 0, 0) with radius 2.0
    GridBatchInfo batch;
    batch.center = occ::Vec3(1.0, 0.0, 0.0);
    batch.radius = 2.0;

    // Test geometric screening (list-1)
    auto list1 = screen_shells_geometric(batch, shells, screening_extents);

    // Shells 0 and 1 are near, shell 2 is far
    REQUIRE(list1.size() == 2);
    REQUIRE(std::find(list1.begin(), list1.end(), 0) != list1.end());
    REQUIRE(std::find(list1.begin(), list1.end(), 1) != list1.end());

    // Test density-based screening (list-2)
    // Create fake Fg matrix where shell 0 has large values, shell 1 has small values
    std::vector<int> first_bf = {0, 1, 2};  // Each shell has 1 bf (s-type)
    const int npts = 10;
    occ::Mat Fg = occ::Mat::Zero(npts, 3);
    Fg.col(0).setConstant(1.0);    // Shell 0: significant F
    Fg.col(1).setConstant(1e-12);  // Shell 1: negligible F
    Fg.col(2).setConstant(1e-15);  // Shell 2: negligible F

    auto list2 = screen_shells_density(list1, Fg, shells, first_bf, 1e-10);

    // Only shell 0 should pass density screening
    REQUIRE(list2.size() == 1);
    REQUIRE(list2[0] == 0);

    // Test full build_shell_lists
    occ::Mat Fg2 = occ::Mat::Zero(npts, 3);
    Fg2.col(0).setConstant(1.0);   // Shell 0: significant
    Fg2.col(1).setConstant(0.5);   // Shell 1: significant
    Fg2.col(2).setConstant(1e-15); // Shell 2: negligible (also geometrically far)

    auto lists = build_shell_lists(batch, Fg2, shells, first_bf, screening_extents);

    // list1: geometric - shells 0, 1 near
    REQUIRE(lists.list1.size() == 2);

    // list2: density - shells 0, 1 have significant F
    REQUIRE(lists.list2.size() == 2);

    // list3: overlap - subset of list2 with tighter overlap criterion
    // Both shells 0 and 1 should pass since they're close
    REQUIRE(lists.list3.size() >= 1);

    fmt::print("SHARK shell list screening test:\n");
    fmt::print("  Batch center: ({:.1f}, {:.1f}, {:.1f}), radius: {:.1f}\n",
               batch.center(0), batch.center(1), batch.center(2), batch.radius);
    fmt::print("  List-1 (geometric):  {} shells\n", lists.list1.size());
    fmt::print("  List-2 (density):    {} shells\n", lists.list2.size());
    fmt::print("  List-3 (overlap):    {} shells\n", lists.list3.size());
}

TEST_CASE("SpatialGridHierarchy Morton ordering", "[spatial][hierarchy]") {
    using namespace occ::numint;

    // Create test points in a grid pattern
    const int n = 1000;
    Mat3N points(3, n);
    Vec weights(n);

    // Random-ish points in a cube
    for (int i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / n;
        points(0, i) = std::sin(t * 10.0) * 5.0;
        points(1, i) = std::cos(t * 7.0) * 5.0;
        points(2, i) = std::sin(t * 3.0 + 1.0) * 5.0;
        weights(i) = 1.0;
    }

    SpatialHierarchySettings settings;
    settings.target_leaf_size = 64;

    SpatialGridHierarchy hierarchy(points, weights, settings);

    SECTION("All points preserved") {
        REQUIRE(hierarchy.sorted_points().cols() == n);
        REQUIRE(hierarchy.sorted_weights().size() == n);

        // Check that sorted weights sum equals original
        double orig_sum = weights.sum();
        double sorted_sum = hierarchy.sorted_weights().sum();
        REQUIRE(sorted_sum == Approx(orig_sum).epsilon(1e-12));
    }

    SECTION("Leaves cover all points") {
        size_t total = 0;
        for (const auto& leaf : hierarchy.leaves()) {
            total += leaf.count;
        }
        REQUIRE(total == n);
    }

    SECTION("Leaf sizes within bounds") {
        for (const auto& leaf : hierarchy.leaves()) {
            REQUIRE(leaf.count >= settings.min_leaf_size / 2);  // Allow smaller last leaf
            REQUIRE(leaf.count <= settings.max_leaf_size);
        }
    }

    SECTION("Bounding spheres contain all points") {
        for (size_t i = 0; i < hierarchy.num_leaves(); ++i) {
            auto pts = hierarchy.leaf_points(i);
            const auto& bounds = hierarchy.leaf_bounds(i);

            for (Eigen::Index j = 0; j < pts.cols(); ++j) {
                double dist = (pts.col(j) - bounds.center).norm();
                REQUIRE(dist <= bounds.radius + 1e-10);
            }
        }
    }

    SECTION("Morton ordering improves locality") {
        // Points in same leaf should be spatially close
        // Compare average intra-leaf distance vs random batching
        double avg_leaf_diameter = 0.0;
        for (size_t i = 0; i < hierarchy.num_leaves(); ++i) {
            avg_leaf_diameter += hierarchy.leaf_bounds(i).radius * 2;
        }
        avg_leaf_diameter /= hierarchy.num_leaves();

        // Should be much smaller than the total extent
        Vec3 min_pt = points.rowwise().minCoeff();
        Vec3 max_pt = points.rowwise().maxCoeff();
        double total_diameter = (max_pt - min_pt).norm();

        REQUIRE(avg_leaf_diameter < total_diameter * 0.5);  // Leaves should be compact
    }
}

TEST_CASE("SpatialGridHierarchy with real grid", "[spatial][hierarchy]") {
    using namespace occ::dft;
    using namespace occ::numint;
    using namespace occ::qm;
    using occ::core::Atom;

    // Create water molecule
    std::vector<Atom> atoms = {
        {8, 0.0, 0.0, 0.0},
        {1, 1.43, 1.11, 0.0},
        {1, -1.43, 1.11, 0.0}
    };

    auto basis = AOBasis::load(atoms, "def2-svp");

    occ::numint::GridSettings settings;
    settings.max_angular_points = 50;
    settings.radial_precision = 1e-5;

    MolecularGrid grid(basis, settings);
    const auto& grid_pts = grid.get_molecular_grid_points();

    SpatialHierarchySettings hier_settings;
    hier_settings.target_leaf_size = 128;

    SpatialGridHierarchy hierarchy(grid_pts.points(), grid_pts.weights(), hier_settings);

    REQUIRE(hierarchy.num_leaves() > 0);
    REQUIRE(hierarchy.sorted_points().cols() == grid_pts.points().cols());

    // Verify all bounding spheres are valid
    for (size_t i = 0; i < hierarchy.num_leaves(); ++i) {
        const auto& bounds = hierarchy.leaf_bounds(i);
        REQUIRE(bounds.radius >= 0.0);
        REQUIRE(bounds.radius < 100.0);  // Reasonable for water
    }
}

TEST_CASE("MolecularGridPoints hierarchy integration", "[spatial][hierarchy]") {
    using namespace occ::dft;
    using namespace occ::numint;
    using namespace occ::qm;
    using occ::core::Atom;

    // Create water molecule
    std::vector<Atom> atoms = {
        {8, 0.0, 0.0, 0.0},
        {1, 1.43, 1.11, 0.0},
        {1, -1.43, 1.11, 0.0}
    };

    auto basis = AOBasis::load(atoms, "def2-svp");

    occ::numint::GridSettings settings;
    settings.max_angular_points = 50;
    settings.radial_precision = 1e-5;

    MolecularGrid grid(basis, settings);
    const auto& grid_pts = grid.get_molecular_grid_points();

    SECTION("Hierarchy is lazily constructed") {
        REQUIRE_FALSE(grid_pts.has_hierarchy());

        const auto& hier = grid_pts.get_hierarchy();

        REQUIRE(grid_pts.has_hierarchy());
        REQUIRE(hier.num_leaves() > 0);
    }

    SECTION("Hierarchy is cached") {
        const auto& hier1 = grid_pts.get_hierarchy();
        const auto& hier2 = grid_pts.get_hierarchy();

        // Should return same object (pointer equality)
        REQUIRE(&hier1 == &hier2);
    }

    SECTION("Hierarchy preserves all points") {
        const auto& hier = grid_pts.get_hierarchy();

        REQUIRE(hier.sorted_points().cols() == grid_pts.points().cols());
        REQUIRE(hier.sorted_weights().sum() == Approx(grid_pts.weights().sum()).epsilon(1e-12));
    }

    SECTION("Custom settings work") {
        SpatialHierarchySettings custom;
        custom.target_leaf_size = 64;

        // Clear any existing hierarchy first
        const_cast<MolecularGridPoints&>(grid_pts).clear_hierarchy();

        const auto& hier = grid_pts.get_hierarchy(custom);

        // With smaller leaf size, should have more leaves
        size_t expected_min_leaves = grid_pts.points().cols() / custom.max_leaf_size;
        REQUIRE(hier.num_leaves() >= expected_min_leaves);
    }
}

TEST_CASE("HartreeFock with COSX exchange", "[hf][cosx]") {
    // Create a simple water molecule
    std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0},
                                       {1, 0.0, -0.757, 0.587},
                                       {1, 0.0, 0.757, 0.587}};

    auto basis = occ::gto::AOBasis::load(atoms, "6-31G");

    SECTION("COSX can be enabled") {
        occ::qm::HartreeFock hf(basis);
        REQUIRE_FALSE(hf.using_cosx());

        hf.set_cosx_exchange(occ::numint::COSXGridLevel::Grid1);
        REQUIRE(hf.using_cosx());

        fmt::print("COSX enabled successfully\n");
    }

    SECTION("COSX produces reasonable energies") {
        // Exact HF
        occ::qm::HartreeFock hf_exact(basis);
        occ::qm::SCF<occ::qm::HartreeFock> scf_exact(hf_exact);
        double e_exact = scf_exact.compute_scf_energy();

        // COSX HF with Grid3 (finest)
        occ::qm::HartreeFock hf_cosx(basis);
        hf_cosx.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
        occ::qm::SCF<occ::qm::HartreeFock> scf_cosx(hf_cosx);
        double e_cosx = scf_cosx.compute_scf_energy();

        fmt::print("Energy (exact): {:.10f} Hartree\n", e_exact);
        fmt::print("Energy (COSX Grid3): {:.10f} Hartree\n", e_cosx);
        fmt::print("Difference: {:.6e} Hartree\n", std::abs(e_exact - e_cosx));

        // COSX should be close to exact (within 1 mHartree for Grid3 with 6-31G)
        REQUIRE(std::abs(e_exact - e_cosx) < 1e-3);
    }

    SECTION("Different COSX grid levels") {
        occ::qm::HartreeFock hf_exact(basis);
        occ::qm::SCF<occ::qm::HartreeFock> scf_exact(hf_exact);
        double e_exact = scf_exact.compute_scf_energy();

        // Test all grid levels
        for (auto level : {occ::numint::COSXGridLevel::Grid1,
                           occ::numint::COSXGridLevel::Grid2,
                           occ::numint::COSXGridLevel::Grid3}) {
            occ::qm::HartreeFock hf_cosx(basis);
            hf_cosx.set_cosx_exchange(level);
            occ::qm::SCF<occ::qm::HartreeFock> scf_cosx(hf_cosx);
            double e_cosx = scf_cosx.compute_scf_energy();

            fmt::print("Energy (COSX {}): {:.10f} Hartree (error: {:.6e})\n",
                       occ::numint::cosx_grid_level_to_string(level),
                       e_cosx, std::abs(e_exact - e_cosx));

            // All grid levels should give reasonable results (< 10 mHartree)
            REQUIRE(std::abs(e_exact - e_cosx) < 0.01);
        }
    }
}

TEST_CASE("UHF with COSX exchange", "[uhf][cosx]") {
    // Use water for closed-shell UHF test (should match RHF)
    std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.116868},
                                       {1, 0.0, 0.763239, -0.467473},
                                       {1, 0.0, -0.763239, -0.467473}};

    auto basis = occ::gto::AOBasis::load(atoms, "STO-3G");

    SECTION("Restricted COSX for reference") {
        // Exact RHF
        occ::qm::HartreeFock hf_exact(basis);
        occ::qm::SCF<occ::qm::HartreeFock> scf_exact(hf_exact, occ::qm::SpinorbitalKind::Restricted);
        double e_exact = scf_exact.compute_scf_energy();

        // RHF with COSX Grid3
        occ::qm::HartreeFock hf_cosx(basis);
        hf_cosx.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
        occ::qm::SCF<occ::qm::HartreeFock> scf_cosx(hf_cosx, occ::qm::SpinorbitalKind::Restricted);
        double e_cosx = scf_cosx.compute_scf_energy();

        fmt::print("RHF water (STO-3G):\n");
        fmt::print("  Energy (exact):       {:.10f} Hartree\n", e_exact);
        fmt::print("  Energy (COSX Grid3):  {:.10f} Hartree\n", e_cosx);
        fmt::print("  Difference: {:.6e} Hartree\n", std::abs(e_exact - e_cosx));

        REQUIRE(std::abs(e_exact - e_cosx) < 1e-3);
    }

    SECTION("UHF COSX closed-shell (should match RHF)") {
        // Exact UHF on closed-shell water
        occ::qm::HartreeFock hf_exact(basis);
        occ::qm::SCF<occ::qm::HartreeFock> scf_exact(hf_exact, occ::qm::SpinorbitalKind::Unrestricted);
        double e_exact = scf_exact.compute_scf_energy();

        // UHF with COSX Grid3
        occ::qm::HartreeFock hf_cosx(basis);
        hf_cosx.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
        occ::qm::SCF<occ::qm::HartreeFock> scf_cosx(hf_cosx, occ::qm::SpinorbitalKind::Unrestricted);
        double e_cosx = scf_cosx.compute_scf_energy();

        fmt::print("UHF water closed-shell (STO-3G):\n");
        fmt::print("  Energy (exact):       {:.10f} Hartree\n", e_exact);
        fmt::print("  Energy (COSX Grid3):  {:.10f} Hartree\n", e_cosx);
        fmt::print("  Difference: {:.6e} Hartree\n", std::abs(e_exact - e_cosx));

        // COSX should be close to exact (within 1 mHartree)
        REQUIRE(std::abs(e_exact - e_cosx) < 1e-3);
    }
}

TEST_CASE("GHF with COSX exchange", "[ghf][cosx]") {
    // Use water for closed-shell GHF test (should match RHF)
    std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.116868},
                                       {1, 0.0, 0.763239, -0.467473},
                                       {1, 0.0, -0.763239, -0.467473}};

    auto basis = occ::gto::AOBasis::load(atoms, "STO-3G");

    SECTION("GHF COSX closed-shell (should match RHF)") {
        // Exact GHF on closed-shell water
        occ::qm::HartreeFock hf_exact(basis);
        occ::qm::SCF<occ::qm::HartreeFock> scf_exact(hf_exact, occ::qm::SpinorbitalKind::General);
        double e_exact = scf_exact.compute_scf_energy();

        // GHF with COSX Grid3
        occ::qm::HartreeFock hf_cosx(basis);
        hf_cosx.set_cosx_exchange(occ::numint::COSXGridLevel::Grid3);
        occ::qm::SCF<occ::qm::HartreeFock> scf_cosx(hf_cosx, occ::qm::SpinorbitalKind::General);
        double e_cosx = scf_cosx.compute_scf_energy();

        fmt::print("GHF water closed-shell (STO-3G):\n");
        fmt::print("  Energy (exact):       {:.10f} Hartree\n", e_exact);
        fmt::print("  Energy (COSX Grid3):  {:.10f} Hartree\n", e_cosx);
        fmt::print("  Difference: {:.6e} Hartree\n", std::abs(e_exact - e_cosx));

        // COSX should be close to exact (within 1 mHartree)
        REQUIRE(std::abs(e_exact - e_cosx) < 1e-3);
    }
}


TEST_CASE("Incremental Fock: DFT opts out because XC is not linear in D",
          "[scf][incremental]") {
  std::vector<occ::core::Atom> atoms{{8, -1.32695761, -0.10593856, 0.01878821},
                                     {1, -1.93166418, 1.60017351, -0.02171049},
                                     {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "6-31G");
  occ::dft::DFT dft("blyp", basis);
  auto properties = dft.fock_build_properties();
  REQUIRE_FALSE(properties.linear_in_density);
  REQUIRE_FALSE(occ::qm::supports_incremental_fock_build(properties));
}

TEST_CASE("ECPs read from a Gaussian fchk reproduce the Gaussian energy",
          "[dft][ecp][fchk]") {
  // [Mo4OCl4]2- RB3LYP from cclib's test data (data/FChk/basicGaussian09,
  // BSD-3). Mo and the four Cl atoms carry ECPs (the Cl share one set of
  // primitives in the file), O is all-electron.
  occ::io::FchkReader reader(std::string(OCC_TEST_DATA_DIR) +
                             "/fchk/Mo4OCl4-sp_g09.fchk");
  occ::qm::Wavefunction wfn(reader);
  REQUIRE(wfn.basis.have_ecps());
  REQUIRE(wfn.basis.ecp_electrons() == std::vector<int>{28, 0, 10, 10, 10, 10});

  // Mulliken charges stored by Gaussian
  occ::Vec charges = wfn.mulliken_charges();
  const std::vector<double> expected_charges{0.623319437,  -0.466094542,
                                             -0.539302802, -0.539306156,
                                             -0.539309780, -0.539306156};
  for (int i = 0; i < 6; i++) {
    REQUIRE(charges(i) == Approx(expected_charges[i]).margin(1e-6));
  }

  occ::dft::DFT dft("b3lyp", wfn.basis);
  occ::qm::SCF<occ::dft::DFT> scf(dft);
  scf.set_charge_multiplicity(-2, 1);
  double e = scf.compute_scf_energy();
  // Gaussian: -202.7136225752580; the difference is the integration grid
  REQUIRE(e == Approx(-202.7136225752580).margin(1e-4));
}

TEST_CASE("ECPs survive an fchk write/read round trip", "[dft][ecp][fchk]") {
  occ::io::FchkReader reader(std::string(OCC_TEST_DATA_DIR) +
                             "/fchk/Mo4OCl4-sp_g09.fchk");
  occ::qm::Wavefunction wfn(reader);
  std::ostringstream os;
  {
    occ::io::FchkWriter writer(os);
    wfn.save(writer);
    writer.write();
  }
  std::istringstream is(os.str());
  occ::io::FchkReader reader2(is);
  occ::qm::Wavefunction wfn2(reader2);

  const auto &ecp1 = wfn.basis.ecp_shells();
  const auto &ecp2 = wfn2.basis.ecp_shells();
  REQUIRE(ecp1.size() == ecp2.size());
  for (size_t i = 0; i < ecp1.size(); i++) {
    REQUIRE(ecp1[i].l == ecp2[i].l);
    REQUIRE(ecp1[i].exponents.isApprox(ecp2[i].exponents, 1e-7));
    REQUIRE(ecp1[i].contraction_coefficients.isApprox(
        ecp2[i].contraction_coefficients, 1e-7));
    REQUIRE(ecp1[i].ecp_r_exponents == ecp2[i].ecp_r_exponents);
  }
  REQUIRE(wfn2.basis.ecp_electrons() == wfn.basis.ecp_electrons());
  REQUIRE(occ::util::all_close(wfn2.mulliken_charges(), wfn.mulliken_charges(),
                               1e-6, 1e-6));
}

// Runs with OCC_INTEGRALS=emint-gpu: later builds add changes in single
// precision to the first, so they are checked as well.
TEST_CASE("V_xc from the integral backend", "[dft][integral_backend]") {
  using namespace occ::qm;
  const auto library = integral_library();
  if (library != IntegralLibrary::EmintGPU)
    return;
  const std::vector<occ::core::Atom> atoms{
      {8, -1.32695761, -0.10593856, 0.01878821},
      {1, -1.93166418, 1.60017351, -0.02171049},
      {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "def2-qzvp");
  basis.set_pure(true);
  const Eigen::Index n = basis.nbf();
  REQUIRE(n >= 100); // fewer stay on the CPU

  for (const auto kind :
       {SpinorbitalKind::Restricted, SpinorbitalKind::Unrestricted}) {
    const bool restricted = kind == SpinorbitalKind::Restricted;
    set_integral_library(IntegralLibrary::Libcint);
    HartreeFock hf(basis);
    SCF<HartreeFock> scf(hf, kind);
    scf.set_charge_multiplicity(restricted ? 0 : 1, restricted ? 1 : 2);
    scf.compute_scf_energy();
    for (const char *method : {"svwn5", "pbe", "r2scan"}) {
      INFO(method << (restricted ? " restricted" : " unrestricted"));
      set_integral_library(IntegralLibrary::Libcint);
      occ::dft::DFT reference(method, basis);
      set_integral_library(library);
      occ::dft::DFT backend(method, basis);
      auto mo = scf.ctx.mo;
      for (const double change : {0.0, 1e-3, 1e-2, 0.5}) {
        INFO("change " << change);
        mo.D = (1 + change) * scf.ctx.mo.D;
        const Mat V = reference.compute_vxc(mo), W = backend.compute_vxc(mo);
        CHECK((V - W).cwiseAbs().maxCoeff() < 1e-9 + 1e-6 * change);
        CHECK(std::abs(reference.exchange_correlation_energy() -
                       backend.exchange_correlation_energy()) <
              1e-9 + 1e-6 * change);
      }
      {
        mo.D = scf.ctx.mo.D;
        const Mat Co = cphf::occupied_orbitals(mo);
        std::vector<Mat> Cx;
        for (int k = 0; k < 3; k++)
          Cx.push_back(0.1 * Mat::Random(n, Co.cols()));
        const auto R = reference.compute_xc_response_occ(mo, Cx);
        for (const double tolerance : {0.0, 1e-5}) {
          backend.set_response_tolerance(tolerance);
          const auto S = backend.compute_xc_response_occ(mo, Cx);
          for (size_t k = 0; k < Cx.size(); k++) {
            const double scale = R[k].cwiseAbs().maxCoeff();
            CHECK((R[k] - S[k]).cwiseAbs().maxCoeff() <
                  (tolerance > 0 ? 1e-6 : 1e-9) * scale);
          }
        }
      }
      {
        // derivatives for moving atoms, with the full grid response
        const auto F = reference.compute_xc_derivative_fock_occ(mo),
                   G = backend.compute_xc_derivative_fock_occ(mo);
        REQUIRE(F.size() == G.size());
        for (size_t k = 0; k < F.size(); k++)
          CHECK((F[k] - G[k]).cwiseAbs().maxCoeff() < 1e-6);
        const Mat H = reference.compute_xc_hessian(mo),
                  K = backend.compute_xc_hessian(mo);
        CHECK(H.cwiseAbs().maxCoeff() > 1e-2);
        CHECK((H - K).cwiseAbs().maxCoeff() < 1e-6);
      }
      for (const bool grid_response : {true, false}) {
        reference.set_grid_response(grid_response);
        backend.set_grid_response(grid_response);
        const Mat3N g = reference.compute_xc_gradient(mo),
                    h = backend.compute_xc_gradient(mo);
        CHECK(g.cwiseAbs().maxCoeff() > 1e-2);
        CHECK((g - h).cwiseAbs().maxCoeff() < 1e-7);
      }
    }
  }
  set_integral_library(library);
}

// Changes in single precision must not keep an SCF from converging tightly.
TEST_CASE("Tight SCF convergence on the integral backend",
          "[dft][integral_backend]") {
  using namespace occ::qm;
  const auto library = integral_library();
  if (library != IntegralLibrary::EmintGPU)
    return;
  const std::vector<occ::core::Atom> atoms{
      {8, -1.32695761, -0.10593856, 0.01878821},
      {1, -1.93166418, 1.60017351, -0.02171049},
      {1, 0.48664409, 0.07959806, 0.00986248}};
  auto basis = occ::gto::AOBasis::load(atoms, "def2-qzvp");
  auto energy = [&](IntegralLibrary l) {
    set_integral_library(l);
    occ::dft::DFT dft("b3lyp", basis);
    dft.set_cosx_exchange();
    SCF<occ::dft::DFT> scf(dft, SpinorbitalKind::Restricted);
    scf.convergence_settings.energy_threshold = 1e-10;
    scf.convergence_settings.commutator_threshold = 1e-8;
    const double e = scf.compute_scf_energy();
    CHECK(scf.ctx.converged);
    fmt::print("converged {} iterations {} E {:.12f}\n", scf.ctx.converged,
               scf.iter, e);
    return e;
  };
  const double reference = energy(IntegralLibrary::Emint),
               other = energy(library);
  set_integral_library(library);
  CHECK(std::abs(reference - other) < 1e-8);
}

TEST_CASE("COSX gradients from the integral backend",
          "[gradient][integral_backend]") {
  using namespace occ::qm;
  const auto library = integral_library();
  if (library != IntegralLibrary::EmintGPU)
    return;
  const std::vector<occ::core::Atom> atoms{
      {8, -1.32695761, -0.10593856, 0.01878821},
      {1, -1.93166418, 1.60017351, -0.02171049},
      {1, 0.48664409, 0.07959806, 0.00986248}};
  for (const bool spherical : {true, false})
    for (const auto kind :
         {SpinorbitalKind::Restricted, SpinorbitalKind::Unrestricted}) {
      const bool restricted = kind == SpinorbitalKind::Restricted;
      auto basis = occ::gto::AOBasis::load(atoms, "def2-qzvp");
      basis.set_pure(spherical);
      REQUIRE(basis.nbf() >= 100); // fewer stay on the CPU
      set_integral_library(IntegralLibrary::Libcint);
      HartreeFock hf(basis);
      SCF<HartreeFock> scf(hf, kind);
      scf.set_charge_multiplicity(restricted ? 0 : 1, restricted ? 1 : 2);
      scf.compute_scf_energy();
      auto gradient = [&](IntegralLibrary l, double omega) {
        set_integral_library(l);
        cosx::SemiNumericalExchange exchange(
            basis, occ::numint::GridSettings::for_cosx(
                       occ::numint::COSXGridLevel::Grid1));
        exchange.set_use_esp(true);
        return exchange.compute_K_gradient(scf.ctx.mo, omega);
      };
      for (const double omega : {0.0, 0.3}) {
        INFO("spherical " << spherical << " restricted " << restricted
                          << " omega " << omega);
        const Mat3N a = gradient(IntegralLibrary::Libcint, omega),
                    b = gradient(library, omega);
        CHECK(a.cwiseAbs().maxCoeff() > 1e-2);
        CHECK((a - b).cwiseAbs().maxCoeff() < 1e-7);
      }
    }
  set_integral_library(library);
}
