#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <occ/core/atom.h>
#include <occ/core/data_directory.h>
#include <occ/core/molecule.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/dma/dma.h>
#include <occ/qm/hf.h>
#include <occ/qm/io/wavefunction_json.h>
#include <occ/qm/wavefunction.h>
#include <occ/xtb/xtb_calculator.h>
#include <filesystem>
#include <sstream>

#ifndef OCC_GFN2_DATA_DIR
#define OCC_GFN2_DATA_DIR "share"
#endif

using Catch::Approx;

namespace {

struct DataDirGuard {
  DataDirGuard() { occ::set_data_directory(OCC_GFN2_DATA_DIR); }
};
DataDirGuard _guard;

// Water geometry in Bohr — same atoms used throughout xtb_native_tests.cpp.
inline std::vector<occ::core::Atom> water_atoms_bohr() {
  return {
      {8, -1.3269576, -0.1059386, 0.0187882},
      {1, -1.9316642, 1.6001735, -0.0217105},
      {1, 0.4866441, 0.0795981, 0.0098625},
  };
}

// In-memory JSON round-trip — mirrors the existing pattern in
// tests/wavefunction_io_tests.cpp.
occ::qm::Wavefunction round_trip_json(const occ::qm::Wavefunction &wfn) {
  occ::io::JsonWavefunctionWriter writer;
  std::string json = writer.to_string(wfn);
  std::istringstream stream(json);
  occ::io::JsonWavefunctionReader reader(stream);
  return reader.wavefunction();
}

// A small grid of off-atom probe points (Bohr) for evaluating density. Any
// non-zero offsets work; we just need values that depend on every basis
// function, so we sample around the molecule.
occ::Mat3N probe_points() {
  occ::Mat3N pts(3, 5);
  pts.col(0) = occ::Vec3(0.0, 0.0, 0.0);
  pts.col(1) = occ::Vec3(0.5, 0.5, 0.5);
  pts.col(2) = occ::Vec3(-0.5, 0.7, -0.3);
  pts.col(3) = occ::Vec3(1.0, -0.2, 0.4);
  pts.col(4) = occ::Vec3(-1.2, -0.8, 0.6);
  return pts;
}

} // namespace

TEST_CASE("XtbCalculator(Molecule): to_wavefunction round-trips through JSON",
          "[xtb][wavefunction][io]") {
  using occ::core::Molecule;
  auto atoms = water_atoms_bohr();
  Molecule mol(atoms);

  occ::xtb::XtbCalculator calc(mol);
  (void)calc.single_point_energy();
  REQUIRE(calc.last_result().converged);

  occ::qm::Wavefunction wfn = calc.to_wavefunction();

  REQUIRE(wfn.method == "GFN2-xTB");
  REQUIRE(wfn.atoms.size() == 3);
  REQUIRE(wfn.nbf > 0);
  REQUIRE(wfn.mo.C.rows() == static_cast<Eigen::Index>(wfn.nbf));
  REQUIRE(wfn.mo.D.rows() == static_cast<Eigen::Index>(wfn.nbf));
  // GFN2 valence-only: H has 1 valence electron, O has 6 → 8 total for water.
  REQUIRE(wfn.num_electrons == 8);
  REQUIRE(wfn.charge() == 0);
  // Restricted MolecularOrbitals still count occupations per spin channel:
  // 1.0 per doubly-occupied orbital, summing to n_alpha.
  REQUIRE(wfn.mo.occupation.sum() == Approx(4.0));
  REQUIRE(wfn.mo.occupation.maxCoeff() == Approx(1.0));

  // xTB extras populated.
  REQUIRE(wfn.have_xtb_data);
  REQUIRE(wfn.xtb_converged);
  REQUIRE(wfn.xtb_n_iterations > 0);
  REQUIRE(wfn.xtb_atomic_charges.size() == 3);
  REQUIRE(std::abs(wfn.xtb_scc_energy + wfn.xtb_repulsion_energy +
                   wfn.xtb_dispersion_energy - wfn.energy.total) < 1e-10);

  auto wfn2 = round_trip_json(wfn);

  REQUIRE(wfn2.method == "GFN2-xTB");
  REQUIRE(wfn2.basis == wfn.basis);
  REQUIRE(wfn2.atoms.size() == wfn.atoms.size());
  REQUIRE(wfn2.nbf == wfn.nbf);
  REQUIRE(wfn2.num_electrons == wfn.num_electrons);
  REQUIRE(wfn2.mo.n_alpha == wfn.mo.n_alpha);
  REQUIRE(wfn2.mo.n_beta == wfn.mo.n_beta);
  // Linear-algebra fields are stored as Eigen matrices; require bit-equality
  // (JSON encodes doubles with full precision).
  REQUIRE((wfn2.mo.C - wfn.mo.C).cwiseAbs().maxCoeff() < 1e-12);
  REQUIRE((wfn2.mo.D - wfn.mo.D).cwiseAbs().maxCoeff() < 1e-12);
  REQUIRE((wfn2.mo.energies - wfn.mo.energies).cwiseAbs().maxCoeff() < 1e-12);

  // xTB extras survive the round-trip.
  REQUIRE(wfn2.have_xtb_data);
  REQUIRE(wfn2.xtb_scc_energy == wfn.xtb_scc_energy);
  REQUIRE(wfn2.xtb_repulsion_energy == wfn.xtb_repulsion_energy);
  REQUIRE(wfn2.xtb_dispersion_energy == wfn.xtb_dispersion_energy);
  REQUIRE(wfn2.xtb_converged == wfn.xtb_converged);
  REQUIRE(wfn2.xtb_n_iterations == wfn.xtb_n_iterations);
  REQUIRE((wfn2.xtb_atomic_charges - wfn.xtb_atomic_charges)
              .cwiseAbs()
              .maxCoeff() < 1e-12);

  // What downstream cube / isosurface tools actually call.
  occ::Mat3N pts = probe_points();
  occ::Vec rho1 = wfn.electron_density(pts);
  occ::Vec rho2 = wfn2.electron_density(pts);
  REQUIRE((rho1 - rho2).cwiseAbs().maxCoeff() < 1e-10);
  // Density is non-negative everywhere and non-trivial somewhere.
  REQUIRE(rho1.minCoeff() >= -1e-12);
  REQUIRE(rho1.maxCoeff() > 1e-3);
}

TEST_CASE("XtbCalculator: CAMM multipoles round-trip and give the far-field ESP",
          "[xtb][wavefunction][io][esp]") {
  occ::core::Molecule mol(water_atoms_bohr());
  occ::xtb::XtbCalculator calc(mol);
  (void)calc.single_point_energy();
  REQUIRE(calc.last_result().converged);
  const occ::qm::Wavefunction wfn = calc.to_wavefunction();
  REQUIRE(wfn.xtb_atomic_dipoles.cols() == 3);
  REQUIRE(wfn.xtb_atomic_quadrupoles.rows() == 6);
  REQUIRE(wfn.xtb_atomic_quadrupoles.cols() == 3);

  const auto wfn2 = round_trip_json(wfn);
  REQUIRE((wfn2.xtb_atomic_dipoles - wfn.xtb_atomic_dipoles)
              .cwiseAbs()
              .maxCoeff() < 1e-12);
  REQUIRE((wfn2.xtb_atomic_quadrupoles - wfn.xtb_atomic_quadrupoles)
              .cwiseAbs()
              .maxCoeff() < 1e-12);
  REQUIRE(wfn.xtb_multipole_radii.size() == 3);
  REQUIRE((wfn2.xtb_multipole_radii - wfn.xtb_multipole_radii)
              .cwiseAbs()
              .maxCoeff() < 1e-12);
  REQUIRE(wfn2.xtb_multipole_damping_exponents ==
          wfn.xtb_multipole_damping_exponents);

  // Next to a hydrogen the undamped dipole term (1/r²) beats its small
  // positive charge (1/r) and the ESP turns negative at the nucleus; GFN2's
  // damping keeps it positive, as the real potential near a proton is.
  for (int h = 1; h < 3; h++) {
    const occ::Vec3 pos(wfn.atoms[h].x, wfn.atoms[h].y, wfn.atoms[h].z);
    occ::Mat3N near(3, 6);
    for (int k = 0; k < 3; k++) {
      near.col(2 * k) = pos + 0.3 * occ::Vec3::Unit(k);
      near.col(2 * k + 1) = pos - 0.3 * occ::Vec3::Unit(k);
    }
    INFO("hydrogen " << h);
    REQUIRE(wfn.electric_potential(near).minCoeff() > 0.0);
  }

  // Far from the molecule the CAMM expansion must reproduce the ESP of the
  // valence density it partitions (valence nuclear charges O 6, H 1), and do
  // better than the charges alone.
  occ::Mat3N pts(3, 4);
  pts.col(0) = occ::Vec3(20.0, 0.0, 0.0);
  pts.col(1) = occ::Vec3(0.0, 20.0, 0.0);
  pts.col(2) = occ::Vec3(-14.0, 14.0, 0.0);
  pts.col(3) = occ::Vec3(0.0, -12.0, 16.0);
  occ::qm::HartreeFock hf(wfn.basis);
  occ::Vec reference =
      hf.electronic_electric_potential_contribution(wfn.mo, pts);
  const double z_valence[3] = {6.0, 1.0, 1.0};
  for (int a = 0; a < 3; a++) {
    const occ::Vec3 pos(wfn.atoms[a].x, wfn.atoms[a].y, wfn.atoms[a].z);
    reference.array() +=
        z_valence[a] / (pts.colwise() - pos).colwise().norm().array();
  }

  const occ::Vec esp = wfn.electric_potential(pts);
  auto charges_only = wfn;
  charges_only.xtb_atomic_dipoles.resize(3, 0);
  const occ::Vec esp_q = charges_only.electric_potential(pts);
  for (int i = 0; i < pts.cols(); i++) {
    INFO("point " << i << ": reference " << reference(i) << ", multipole "
                  << esp(i) << ", charges only " << esp_q(i));
    REQUIRE(std::abs(esp(i) - reference(i)) <
            0.02 * std::abs(reference(i)));
    REQUIRE(std::abs(esp(i) - reference(i)) <
            std::abs(esp_q(i) - reference(i)));
  }
}

TEST_CASE("DMA of a GFN2-xTB wavefunction is neutral and symmetric",
          "[xtb][wavefunction][dma]") {
  // Valence-only density in a spherical s/p basis: needs the core electrons
  // off the nuclear charges and the spherical p ordering handled.
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.2217},
                                     {1, 0.0, 1.4309, -0.8867},
                                     {1, 0.0, -1.4309, -0.8867}};
  occ::core::Molecule mol(atoms);
  occ::xtb::XtbCalculator calc(mol);
  (void)calc.single_point_energy();
  REQUIRE(calc.last_result().converged);

  occ::dma::DMACalculator dma(calc.to_wavefunction());
  auto settings = dma.settings();
  settings.max_rank = 1;
  dma.update_settings(settings);
  dma.set_radius_for_element(1, 0.35); // occ dma's hydrogen default
  const auto multipoles = dma.compute_multipoles().multipoles;

  const double q_o = multipoles[0].Q00(), q_h1 = multipoles[1].Q00(),
               q_h2 = multipoles[2].Q00();
  CHECK(q_o + q_h1 + q_h2 == Approx(0.0).margin(1e-6));
  CHECK(q_h1 == Approx(q_h2).margin(1e-6));
  CHECK(q_o < 0.0);
}

TEST_CASE("XtbCalculator: unrestricted wavefunction round-trips through JSON",
          "[xtb][wavefunction][io][unrestricted]") {
  using occ::core::Atom;
  using occ::core::Molecule;
  // Planar CH3 radical, C-H = 1.078 Å, positions in Bohr.
  const double r = 1.078 * occ::units::ANGSTROM_TO_BOHR;
  const double c = 0.8660254037844386 * r;
  std::vector<Atom> atoms = {
      {6, 0.0, 0.0, 0.0},
      {1, r, 0.0, 0.0},
      {1, -0.5 * r, c, 0.0},
      {1, -0.5 * r, -c, 0.0},
  };
  Molecule mol(atoms);
  mol.set_multiplicity(2);

  occ::xtb::XtbCalculator calc(mol);
  // The calculator picks the doublet up from the molecule.
  REQUIRE(calc.num_unpaired_electrons() == 1);
  (void)calc.single_point_energy();
  REQUIRE(calc.last_result().converged);

  occ::qm::Wavefunction wfn = calc.to_wavefunction();
  REQUIRE(wfn.mo.kind == occ::qm::SpinorbitalKind::Unrestricted);
  REQUIRE(wfn.num_electrons == 7);
  REQUIRE(wfn.mo.n_alpha == 4);
  REQUIRE(wfn.mo.n_beta == 3);
  REQUIRE(wfn.mo.C.rows() == 2 * static_cast<Eigen::Index>(wfn.nbf));
  // MolecularOrbitals occupations are per spin channel (0..1 per orbital),
  // so each block sums to that channel's electron count.
  REQUIRE(occ::qm::block::a(wfn.mo.occupation).sum() == Approx(4.0));
  REQUIRE(occ::qm::block::b(wfn.mo.occupation).sum() == Approx(3.0));

  auto wfn2 = round_trip_json(wfn);
  REQUIRE(wfn2.mo.kind == occ::qm::SpinorbitalKind::Unrestricted);
  REQUIRE(wfn2.num_electrons == wfn.num_electrons);
  REQUIRE(wfn2.mo.n_alpha == wfn.mo.n_alpha);
  REQUIRE(wfn2.mo.n_beta == wfn.mo.n_beta);
  REQUIRE((wfn2.mo.C - wfn.mo.C).cwiseAbs().maxCoeff() < 1e-12);
  REQUIRE((wfn2.mo.D - wfn.mo.D).cwiseAbs().maxCoeff() < 1e-12);
  REQUIRE((wfn2.mo.energies - wfn.mo.energies).cwiseAbs().maxCoeff() < 1e-12);

  // Density evaluation is what cube / isosurface consumers call; the total
  // density must integrate the same before and after the round-trip and stay
  // non-negative for an open-shell wavefunction too.
  occ::Mat3N pts = probe_points();
  occ::Vec rho1 = wfn.electron_density(pts);
  occ::Vec rho2 = wfn2.electron_density(pts);
  REQUIRE((rho1 - rho2).cwiseAbs().maxCoeff() < 1e-10);
  REQUIRE(rho1.minCoeff() >= -1e-12);
  REQUIRE(rho1.maxCoeff() > 1e-3);
}

TEST_CASE("XtbCalculator(Crystal): to_wavefunction returns a Γ-only snapshot",
          "[xtb][wavefunction][io][periodic]") {
  // Same water-in-an-8-Å-cube geometry as the existing periodic test in
  // xtb_native_tests.cpp.
  using occ::crystal::AsymmetricUnit;
  using occ::crystal::Crystal;
  using occ::crystal::SpaceGroup;
  using occ::crystal::UnitCell;

  occ::Mat3N positions_ang(3, 3);
  positions_ang.col(0) = occ::Vec3(1.0, 1.0, 1.0);
  positions_ang.col(1) = occ::Vec3(1.96, 1.0, 1.0);
  positions_ang.col(2) = occ::Vec3(0.76, 1.93, 1.0);
  occ::IVec Z(3);
  Z << 8, 1, 1;
  UnitCell cell = occ::crystal::cubic_cell(8.0);
  AsymmetricUnit asym(cell.to_fractional(positions_ang), Z);
  SpaceGroup sg(1);
  Crystal crystal(asym, sg, cell);

  occ::xtb::XtbCalculator calc(crystal);
  calc.set_include_multipoles(true);
  (void)calc.single_point_energy();
  REQUIRE(calc.last_result().converged);

  // Before the fix this throws (m_calc is unemplaced for the Crystal ctor).
  occ::qm::Wavefunction wfn = calc.to_wavefunction();

  REQUIRE(wfn.method == "GFN2-xTB");
  REQUIRE(wfn.atoms.size() == 3);
  REQUIRE(wfn.nbf > 0);
  REQUIRE(wfn.mo.C.rows() == static_cast<Eigen::Index>(wfn.nbf));
  REQUIRE(wfn.mo.D.rows() == static_cast<Eigen::Index>(wfn.nbf));
  REQUIRE(wfn.num_electrons == 8);

  REQUIRE(wfn.have_xtb_data);
  REQUIRE(wfn.xtb_converged);
  REQUIRE(wfn.xtb_n_iterations > 0);

  auto wfn2 = round_trip_json(wfn);

  REQUIRE(wfn2.basis == wfn.basis);
  REQUIRE(wfn2.atoms.size() == wfn.atoms.size());
  REQUIRE(wfn2.nbf == wfn.nbf);
  REQUIRE((wfn2.mo.C - wfn.mo.C).cwiseAbs().maxCoeff() < 1e-12);
  REQUIRE((wfn2.mo.D - wfn.mo.D).cwiseAbs().maxCoeff() < 1e-12);
  REQUIRE((wfn2.mo.energies - wfn.mo.energies).cwiseAbs().maxCoeff() < 1e-12);

  REQUIRE(wfn2.have_xtb_data);
  REQUIRE(wfn2.xtb_scc_energy == wfn.xtb_scc_energy);
  REQUIRE(wfn2.xtb_repulsion_energy == wfn.xtb_repulsion_energy);
  REQUIRE(wfn2.xtb_dispersion_energy == wfn.xtb_dispersion_energy);
  REQUIRE(wfn2.xtb_converged == wfn.xtb_converged);
  REQUIRE(wfn2.xtb_n_iterations == wfn.xtb_n_iterations);
  REQUIRE((wfn2.xtb_atomic_charges - wfn.xtb_atomic_charges)
              .cwiseAbs()
              .maxCoeff() < 1e-12);

  // Density evaluation works on the central-cell snapshot — that's what
  // makes the periodic GFN2 result consumable by `occ cube` / isosurface.
  // Probe near the central-cell oxygen (Bohr-converted Å positions).
  occ::Mat3N pts(3, 3);
  pts.col(0) =
      occ::Vec3(1.0, 1.0, 1.0) * occ::units::ANGSTROM_TO_BOHR;
  pts.col(1) =
      occ::Vec3(1.5, 1.0, 1.0) * occ::units::ANGSTROM_TO_BOHR;
  pts.col(2) =
      occ::Vec3(1.0, 1.5, 1.0) * occ::units::ANGSTROM_TO_BOHR;
  occ::Vec rho1 = wfn.electron_density(pts);
  occ::Vec rho2 = wfn2.electron_density(pts);
  REQUIRE((rho1 - rho2).cwiseAbs().maxCoeff() < 1e-10);
  REQUIRE(rho1.maxCoeff() > 1e-3);
}

TEST_CASE("GFN2-xTB wavefunctions keep their effective nuclear charges "
          "through fchk and molden",
          "[xtb][wavefunction][fchk][molden]") {
  occ::core::Molecule mol(water_atoms_bohr());
  occ::xtb::XtbCalculator calc(mol);
  (void)calc.single_point_energy();
  REQUIRE(calc.last_result().converged);
  const auto wfn = calc.to_wavefunction();

  auto oxygen_charge = [](const occ::qm::Wavefunction &w) {
    occ::dma::DMACalculator dma(w);
    auto settings = dma.settings();
    settings.max_rank = 0;
    dma.update_settings(settings);
    return dma.compute_multipoles().multipoles[0].Q00();
  };
  const double q_ref = oxygen_charge(wfn);

  const auto dir = std::filesystem::temp_directory_path();
  for (const std::string ext : {"fchk", "molden"}) {
    const auto path = (dir / ("occ_gfn2_water." + ext)).string();
    occ::qm::Wavefunction copy = wfn;
    copy.save(path);
    const auto read = occ::qm::Wavefunction::load(path);
    std::filesystem::remove(path);
    INFO(ext);
    const occ::Vec zeff = read.nuclear_charges();
    CHECK(zeff(0) == Approx(6.0));
    CHECK(zeff(1) == Approx(1.0));
    CHECK(oxygen_charge(read) == Approx(q_ref).margin(1e-6));
  }
}
