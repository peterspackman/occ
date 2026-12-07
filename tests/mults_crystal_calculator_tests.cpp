// The DMA force field as a LatticeCalculator: its strain derivative and
// spread torques against finite differences, and the chain rule through the
// crystal's symmetry operations.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/mults/crystal_calculator.h>
#include <occ/mults/multipole_source.h>
#include <Eigen/Geometry>

using Catch::Matchers::WithinAbs;
using occ::Mat3;
using occ::Mat3N;
using occ::Vec;
using occ::Vec3;

namespace {

// urea, P-42_1m, Z' = 1/4 (X23's UREAXX)
occ::crystal::Crystal urea() {
  Mat3N frac(3, 5);
  frac << 0.14508633, 0.23907353, 0.0, 0.14692894, 0.0, //
      0.64508633, 0.26092647, 0.5, 0.64692894, 0.5,      //
      0.45987055, 0.21649426, 0.82770195, 0.67793069, 0.09938680;
  occ::IVec numbers(5);
  numbers << 1, 1, 6, 7, 8;
  return occ::crystal::Crystal(
      occ::crystal::AsymmetricUnit(frac, numbers),
      occ::crystal::SpaceGroup("P -4 21 m"),
      occ::crystal::tetragonal_cell(5.50282247, 4.63849810));
}

// charges with a dipole, quadrupole and a C dipole off the axis: the
// energy turns with the molecules
occ::mults::CrystalEnergySetup setup(const occ::crystal::Crystal &c,
                                     bool ewald) {
  const auto &uc = c.unit_cell_molecules();
  const auto &unique = c.symmetry_unique_molecules();
  std::vector<occ::mults::MultipoleSource> sources;
  for (const auto &mol : uc) {
    const auto &um = unique[mol.asymmetric_molecule_idx()];
    const Vec3 com = um.center_of_mass();
    std::vector<occ::mults::MultipoleSource::BodySite> sites;
    for (int a = 0; a < um.size(); ++a) {
      occ::mults::MultipoleSource::BodySite s;
      s.multipole = occ::dma::Mult(2);
      const int z = um.atomic_numbers()(a);
      s.multipole.Q00() = z == 1 ? 0.35 : z == 6 ? 0.8 : z == 7 ? -0.8 : -0.6;
      if (z == 8)
        s.multipole.Q10() = 0.1;
      if (z == 7)
        s.multipole.Q20() = 0.3;
      if (z == 6)
        s.multipole.Q11c() = 0.05;
      s.offset = um.positions().col(a) - com;
      s.atomic_number = z;
      sites.push_back(s);
    }
    occ::mults::MultipoleSource src(sites);
    src.set_orientation(mol.asymmetric_unit_transformation().first,
                        mol.center_of_mass());
    sources.push_back(std::move(src));
  }
  auto s = occ::mults::from_crystal_and_multipoles(c, sources);
  s.use_ewald = ewald;
  return s;
}

} // namespace

TEST_CASE("DMA force field calculator: strain derivative and spread torques",
          "[mults][relax]") {
  const auto c = urea();
  for (int variant = 0; variant < 3; ++variant) {
    const bool ewald = variant > 0;
    // variant 2: a short cutoff with a wide pair switch, so that many pairs
    // are being switched off
    auto su = setup(c, ewald);
    if (variant == 2) {
      su.cutoff_radius = 9.0;
      su.pair_switch_width = 3.0;
      su.neighbor_skin = 2.0;
    }
    INFO("variant " << variant);
    occ::mults::CrystalCalculator calc(su);
    const auto s = calc.structure();
    REQUIRE(s.symmetry.size() == 8);
    const auto res = calc.compute(s.positions, s.lattice);
    const double h = 1e-5;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        Mat3 F = Mat3::Identity();
        F(i, j) += h;
        const double ep = calc.compute(F * s.positions, F * s.lattice).energy;
        F(i, j) -= 2 * h;
        const double em = calc.compute(F * s.positions, F * s.lattice).energy;
        INFO(i << j);
        CHECK_THAT(res.strain_derivative(i, j),
                   WithinAbs((ep - em) / (2 * h), 1e-7));
      }

    // rigid moves of every molecule (P1) and of the symmetry-unique one
    for (bool sym : {false, true}) {
      auto st = s;
      if (!sym)
        st.symmetry.clear();
      occ::crystal::SymmetricCoordinates q(st, occ::crystal::RelaxMode::Rigid,
                                           true);
      const Vec x = Vec::LinSpaced(q.size(), -0.1, 0.12);
      Mat3N r;
      Mat3 L;
      q.structure(x, r, L);
      const Vec g = q.gradient(x, calc.compute(r, L));
      for (int k = 0; k < x.size(); ++k) {
        Vec xp = x, xm = x;
        xp(k) += 1e-4;
        xm(k) -= 1e-4;
        q.structure(xp, r, L);
        const double ep = calc.compute(r, L).energy;
        q.structure(xm, r, L);
        const double em = calc.compute(r, L).energy;
        INFO("symmetry " << sym << " coordinate " << k);
        CHECK_THAT(g(k), WithinAbs((ep - em) / 2e-4, 1e-7));
      }
    }
  }
}

TEST_CASE("CrystalEnergy forces and torques with Ewald dipoles",
          "[mults][relax]") {
  // the Ewald sum's dipoles turn with their molecule
  const auto c = urea();
  occ::mults::CrystalCalculator calc(setup(c, true));
  const auto s = calc.structure();
  auto st = calc.states(s.positions, s.lattice);
  auto &E = calc.energy();
  const auto r = E.compute(st);
  for (int m = 0; m < 2; ++m) {
    for (int k = 0; k < 3; ++k) {
      auto sp = st, sm = st;
      sp[m].position(k) += 1e-5;
      sm[m].position(k) -= 1e-5;
      const double fd = (E.compute(sp).total_energy - E.compute(sm).total_energy) / 2e-5;
      INFO("mol " << m << " k " << k << " -force " << -r.forces[m](k) << " fd " << fd);
      CHECK(std::abs(-r.forces[m](k) - fd) < 1e-5);
    }
    for (int k = 0; k < 3; ++k) {
      auto rot = [&](double h) {
        auto sp = st;
        const Mat3 R = Eigen::AngleAxisd(h, Vec3::Unit(k)).toRotationMatrix() * st[m].rotation_matrix();
        sp[m] = occ::mults::MoleculeState::from_rotation(st[m].position, R);
        return E.compute(sp).total_energy;
      };
      const double fd = (rot(1e-5) - rot(-1e-5)) / 2e-5;
      INFO("mol " << m << " k " << k << " torque " << r.torques[m](k) << " fd " << fd);
      CHECK(std::abs(r.torques[m](k) - fd) < 1e-5);
    }
  }
}

TEST_CASE("CrystalEnergy strain gradient against finite differences",
          "[mults][relax]") {
  const auto c = urea();
  for (bool ewald : {false, true}) {
  occ::mults::CrystalCalculator calc(setup(c, ewald));
  const auto s = calc.structure();
  auto st = calc.states(s.positions, s.lattice);
  auto &E = calc.energy();
  const auto r = E.compute(st);
  const Mat3 L0 = s.lattice * occ::units::BOHR_TO_ANGSTROM;
  for (int k = 0; k < 6; ++k) {
    auto e = [&](double h) {
      Mat3 eps = Mat3::Zero();
      constexpr int ij[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
      eps(ij[k][0], ij[k][1]) += (k < 3 ? h : h / 2);
      if (k >= 3) eps(ij[k][1], ij[k][0]) += h / 2;
      const Mat3 F = Mat3::Identity() + eps;
      auto sp = st;
      for (auto &x : sp) x.position = F * x.position;
      const occ::crystal::Crystal cell(occ::crystal::AsymmetricUnit{}, occ::crystal::SpaceGroup("P1"),
          occ::crystal::UnitCell::from_lattice_vectors(F * L0));
      E.update_lattice(cell, sp);
      E.update_neighbors(sp);
      return E.compute(sp).total_energy;
    };
    const double fd = (e(1e-5) - e(-1e-5)) / 2e-5;
    INFO("ewald " << ewald << " k " << k << " analytic " << r.strain_gradient(k) << " fd " << fd);
    CHECK(std::abs(r.strain_gradient(k) - fd) < 1e-3);
  }
  }
}

TEST_CASE("DMA force field with the pair switch does not depend on its "
          "neighbour list", "[mults][relax]") {
  const auto c = urea();
  auto su = setup(c, true);
  su.cutoff_radius = 9.0;
  su.pair_switch_width = 3.0;
  su.neighbor_skin = 2.0;
  occ::mults::CrystalCalculator calc(su);
  const auto s = calc.structure();
  occ::crystal::SymmetricCoordinates q(s, occ::crystal::RelaxMode::Rigid,
                                       true);
  // a move within the skin: the list stands, and a fresh one agrees
  Mat3N r;
  Mat3 L;
  calc.update_neighbours(s.positions, s.lattice, true);
  q.structure(Vec::LinSpaced(q.size(), -0.2, 0.25), r, L);
  CHECK_FALSE(calc.update_neighbours(r, L));
  const auto kept = calc.compute(r, L);
  calc.update_neighbours(r, L, true);
  const auto fresh = calc.compute(r, L);
  CHECK_THAT(kept.energy, WithinAbs(fresh.energy, 1e-12));
  CHECK((kept.gradient - fresh.gradient).cwiseAbs().maxCoeff() < 1e-12);
  CHECK((kept.strain_derivative - fresh.strain_derivative)
            .cwiseAbs()
            .maxCoeff() < 1e-12);
}
