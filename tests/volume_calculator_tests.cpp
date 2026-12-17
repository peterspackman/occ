#include "test_utils.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <occ/isosurface/isosurface.h>
#include <occ/isosurface/void.h>
#include <occ/isosurface/point_functors.h>
#include <occ/isosurface/volume_calculator.h>
#include <occ/slater/slaterbasis.h>
#include <occ/qm/io/moldenreader.h>
#include <occ/qm/wavefunction.h>
#include <occ/core/molecule.h>
#include <occ/crystal/crystal.h>
#include <occ/io/load_geometry.h>
#include <sstream>

using namespace occ;
using namespace occ::isosurface;
using Catch::Approx;

TEST_CASE("VolumeCalculator property name conversions", "[volume_calculator]") {
    SECTION("property_from_string conversions") {
        REQUIRE(VolumeCalculator::property_from_string("electron_density") == VolumePropertyKind::ElectronDensity);
        REQUIRE(VolumeCalculator::property_from_string("density") == VolumePropertyKind::ElectronDensity);
        REQUIRE(VolumeCalculator::property_from_string("rho") == VolumePropertyKind::ElectronDensity);
        REQUIRE(VolumeCalculator::property_from_string("rho_alpha") == VolumePropertyKind::ElectronDensityAlpha);
        REQUIRE(VolumeCalculator::property_from_string("rho_beta") == VolumePropertyKind::ElectronDensityBeta);
        REQUIRE(VolumeCalculator::property_from_string("esp") == VolumePropertyKind::ElectricPotential);
        REQUIRE(VolumeCalculator::property_from_string("eeqesp") == VolumePropertyKind::EEQ_ESP);
        REQUIRE(VolumeCalculator::property_from_string("promolecule") == VolumePropertyKind::PromoleculeDensity);
        REQUIRE(VolumeCalculator::property_from_string("deformation_density") == VolumePropertyKind::DeformationDensity);
        REQUIRE(VolumeCalculator::property_from_string("xc") == VolumePropertyKind::XCDensity);
        REQUIRE(VolumeCalculator::property_from_string("void") == VolumePropertyKind::CrystalVoid);
        
        REQUIRE_THROWS_WITH(VolumeCalculator::property_from_string("unknown"), "Unknown property: unknown");
    }
    
    SECTION("property_to_string conversions") {
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::ElectronDensity) == "electron_density");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::ElectronDensityAlpha) == "rho_alpha");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::ElectronDensityBeta) == "rho_beta");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::ElectricPotential) == "esp");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::EEQ_ESP) == "eeqesp");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::PromoleculeDensity) == "promolecule");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::DeformationDensity) == "deformation_density");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::XCDensity) == "xc");
        REQUIRE(VolumeCalculator::property_to_string(VolumePropertyKind::CrystalVoid) == "void");
    }
    
    SECTION("spin_from_string conversions") {
        REQUIRE(VolumeCalculator::spin_from_string("both") == SpinComponent::Total);
        REQUIRE(VolumeCalculator::spin_from_string("total") == SpinComponent::Total);
        REQUIRE(VolumeCalculator::spin_from_string("alpha") == SpinComponent::Alpha);
        REQUIRE(VolumeCalculator::spin_from_string("beta") == SpinComponent::Beta);
        
        REQUIRE_THROWS_WITH(VolumeCalculator::spin_from_string("unknown"), "Unknown spin constraint: unknown");
    }
    
    SECTION("format_from_string conversions") {
        REQUIRE(VolumeCalculator::format_from_string("cube") == OutputFormat::Cube);
        REQUIRE(VolumeCalculator::format_from_string("ggrid") == OutputFormat::GGrid);
        REQUIRE(VolumeCalculator::format_from_string("pgrid") == OutputFormat::PGrid);
        
        REQUIRE_THROWS_WITH(VolumeCalculator::format_from_string("unknown"), "Unknown output format: unknown");
    }
}

TEST_CASE("VolumeCalculator requirements checking", "[volume_calculator]") {
    SECTION("wavefunction requirements") {
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::ElectronDensity) == true);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::ElectronDensityAlpha) == true);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::ElectronDensityBeta) == true);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::ElectricPotential) == true);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::DeformationDensity) == true);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::XCDensity) == true);
    }
    
    SECTION("no wavefunction requirements") {
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::EEQ_ESP) == false);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::PromoleculeDensity) == false);
        REQUIRE(VolumeCalculator::requires_wavefunction(VolumePropertyKind::CrystalVoid) == false);
    }
    
    SECTION("crystal requirements") {
        REQUIRE(VolumeCalculator::requires_crystal(VolumePropertyKind::CrystalVoid) == true);
        REQUIRE(VolumeCalculator::requires_crystal(VolumePropertyKind::ElectronDensity) == false);
    }
}

TEST_CASE("VolumeCalculator basic functionality", "[volume_calculator]") {
    VolumeCalculator calc;
    
    SECTION("molecule setting") {
        // Create a simple molecule
        std::vector<core::Atom> atoms = {
            {1, 0.0, 0.0, 0.0},  // H at origin
            {1, 0.0, 0.0, 1.4}   // H at 1.4 Bohr along z
        };
        core::Molecule mol(atoms);
        
        calc.set_molecule(mol);
        // With new functional interface, setting molecule doesn't change state
        // We just verify it doesn't throw
        REQUIRE_NOTHROW(calc.set_molecule(mol));
    }
}

TEST_CASE("VolumeCalculator validation", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    SECTION("validation without required wavefunction") {
        params.property = VolumePropertyKind::ElectronDensity;
        
        REQUIRE_THROWS_WITH(calc.compute_volume(params), 
                           "Property requires a wavefunction: electron_density");
    }
    
    SECTION("validation without required crystal") {
        params.property = VolumePropertyKind::CrystalVoid;
        
        REQUIRE_THROWS_WITH(calc.compute_volume(params),
                           "Property requires a crystal structure: void");
    }
    
    SECTION("MO index validation without wavefunction") {
        params.property = VolumePropertyKind::EEQ_ESP;
        params.mo_number = 5;
        
        std::vector<core::Atom> atoms = {{1, 0.0, 0.0, 0.0}};
        core::Molecule mol(atoms);
        calc.set_molecule(mol);
        
        REQUIRE_THROWS_WITH(calc.compute_volume(params),
                           "MO index specified but property does not use wavefunction");
    }
}

TEST_CASE("VolumeCalculator promolecule density computation", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    // Create a single H atom (minimal test)
    std::vector<core::Atom> atoms = {
        {1, 0.0, 0.0, 0.0}  // H at origin
    };
    core::Molecule mol(atoms);
    
    params.property = VolumePropertyKind::PromoleculeDensity;
    params.steps = {2, 2, 2};  // Minimal 2x2x2 grid for speed
    
    calc.set_molecule(mol);
    
    SECTION("computation completes successfully") {
        VolumeData volume = calc.compute_volume(params);
        
        REQUIRE(volume.steps(0) == 2);
        REQUIRE(volume.steps(1) == 2);
        REQUIRE(volume.steps(2) == 2);
        REQUIRE(volume.atoms.size() == 1);
        REQUIRE(volume.property == VolumePropertyKind::PromoleculeDensity);
        
        // Check that data is non-zero (promolecular density should be positive)
        bool has_positive_data = false;
        for (int i = 0; i < volume.nx(); i++) {
            for (int j = 0; j < volume.ny(); j++) {
                for (int k = 0; k < volume.nz(); k++) {
                    if (volume.data(i, j, k) > 0.0) {
                        has_positive_data = true;
                        break;
                    }
                }
                if (has_positive_data) break;
            }
            if (has_positive_data) break;
        }
        REQUIRE(has_positive_data == true);
    }
}

TEST_CASE("VolumeCalculator EEQ ESP computation", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    // Create a single H atom (minimal test)
    std::vector<core::Atom> atoms = {
        {1, 0.0, 0.0, 0.0}  // H at origin
    };
    core::Molecule mol(atoms);
    
    params.property = VolumePropertyKind::EEQ_ESP;
    params.steps = {2, 2, 2};  // Minimal 2x2x2 grid for speed
    
    calc.set_molecule(mol);
    
    SECTION("computation completes successfully") {
        VolumeData volume = calc.compute_volume(params);
        
        REQUIRE(volume.atoms.size() == 1);
        REQUIRE(volume.property == VolumePropertyKind::EEQ_ESP);
        
        // EEQ ESP can be positive or negative, just check it's not all zeros
        bool has_nonzero_data = false;
        for (int i = 0; i < volume.nx(); i++) {
            for (int j = 0; j < volume.ny(); j++) {
                for (int k = 0; k < volume.nz(); k++) {
                    if (std::abs(volume.data(i, j, k)) > 1e-10) {
                        has_nonzero_data = true;
                        break;
                    }
                }
                if (has_nonzero_data) break;
            }
            if (has_nonzero_data) break;
        }
        REQUIRE(has_nonzero_data == true);
    }
}

TEST_CASE("VolumeCalculator parameter application", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    std::vector<core::Atom> atoms = {{1, 0.0, 0.0, 0.0}};
    core::Molecule mol(atoms);
    calc.set_molecule(mol);
    
    SECTION("single step value applied to all dimensions") {
        params.property = VolumePropertyKind::PromoleculeDensity;
        params.steps = {3};  // Reduced from 7 to 3
        
        VolumeData volume = calc.compute_volume(params);
        
        REQUIRE(volume.steps(0) == 3);
        REQUIRE(volume.steps(1) == 3);
        REQUIRE(volume.steps(2) == 3);
    }
    
    SECTION("individual step values") {
        params.property = VolumePropertyKind::PromoleculeDensity;
        params.steps = {2, 2, 3};  // Reduced from {3, 4, 5}
        
        VolumeData volume = calc.compute_volume(params);
        
        REQUIRE(volume.steps(0) == 2);
        REQUIRE(volume.steps(1) == 2);
        REQUIRE(volume.steps(2) == 3);
    }
    
    SECTION("origin parameters") {
        params.property = VolumePropertyKind::PromoleculeDensity;
        params.steps = {2, 2, 2};  // Reduced from {3, 3, 3}
        params.origin = {1.0, 2.0, 3.0};
        
        VolumeData volume = calc.compute_volume(params);
        
        REQUIRE(volume.origin(0) == Approx(1.0));
        REQUIRE(volume.origin(1) == Approx(2.0));
        REQUIRE(volume.origin(2) == Approx(3.0));
    }
}

TEST_CASE("VolumeCalculator save functionality", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    std::vector<core::Atom> atoms = {{1, 0.0, 0.0, 0.0}};
    core::Molecule mol(atoms);
    
    params.property = VolumePropertyKind::PromoleculeDensity;
    params.steps = {2, 2, 2};  // Reduced from {3, 3, 3}
    
    calc.set_molecule(mol);
    
    SECTION("volume_as_cube_string produces valid output") {
        VolumeData volume = calc.compute_volume(params);
        std::string cube_str = calc.volume_as_cube_string(volume);
        REQUIRE(!cube_str.empty());
        
        // Should contain standard cube file elements
        REQUIRE(cube_str.find("Generated by OCC") != std::string::npos);
        REQUIRE(cube_str.find("1") != std::string::npos);  // Should contain the H atom
    }
}

// Note: Static convenience methods tested separately due to wavefunction setup complexity

TEST_CASE("VolumeCalculator custom points evaluation", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    std::vector<core::Atom> atoms = {{1, 0.0, 0.0, 0.0}};
    core::Molecule mol(atoms);
    
    params.property = VolumePropertyKind::PromoleculeDensity;
    calc.set_molecule(mol);
    
    SECTION("evaluate at custom points") {
        // Define just 2 test points instead of 3
        Mat3N points(3, 2);
        points.col(0) = Vec3(0.2, 0.0, 0.0);   // Near atom (0.2 Bohr away)
        points.col(1) = Vec3(2.0, 0.0, 0.0);   // Far away
        
        Vec values = calc.evaluate_at_points(points, params);
        
        REQUIRE(values.size() == 2);
        // Density should be highest at the atom position
        REQUIRE(values(0) > values(1));
        REQUIRE(values(1) >= 0.0);  // Should be non-negative
    }
}

// Test grid parameter edge cases that caused issues in the original implementation
TEST_CASE("VolumeCalculator grid parameter edge cases", "[volume_calculator]") {
    VolumeCalculator calc;
    VolumeGenerationParameters params;
    
    std::vector<core::Atom> atoms = {{1, 0.0, 0.0, 0.0}};
    core::Molecule mol(atoms);
    calc.set_molecule(mol);
    
    params.property = VolumePropertyKind::PromoleculeDensity;
    
    SECTION("empty parameter vectors use defaults") {
        // All parameter vectors empty - should use defaults
        VolumeData volume = calc.compute_volume(params);
        
        REQUIRE(volume.steps(0) == 11);  // Default
        REQUIRE(volume.steps(1) == 11);  // Default
        REQUIRE(volume.steps(2) == 11);  // Default
    }
    
    SECTION("da/db/dc parameters are not yet implemented in new interface") {
        // The new interface focuses on the core functionality first
        // Grid basis vectors are set to diagonal with 0.2 Bohr spacing by default
        params.steps = {3, 3, 3};
        
        VolumeData volume = calc.compute_volume(params);
        
        // Default 0.2 Bohr spacing in all directions
        REQUIRE(volume.basis(0, 0) == Approx(0.2));
        REQUIRE(volume.basis(1, 1) == Approx(0.2));
        REQUIRE(volume.basis(2, 2) == Approx(0.2));
        REQUIRE(volume.basis(0, 1) == Approx(0.0));
        REQUIRE(volume.basis(1, 2) == Approx(0.0));
        REQUIRE(volume.basis(0, 2) == Approx(0.0));
    }
}
TEST_CASE("VolumeCalculator MO amplitude and density", "[volume_calculator][mo]") {
  using occ::isosurface::VolumeCalculator;
  using occ::isosurface::VolumeGenerationParameters;
  using occ::isosurface::VolumePropertyKind;

  REQUIRE(VolumeCalculator::property_from_string("mo") == VolumePropertyKind::MO);
  REQUIRE(VolumeCalculator::property_from_string("orbital") == VolumePropertyKind::MO);
  REQUIRE(VolumeCalculator::property_from_string("mo_density") ==
          VolumePropertyKind::MODensity);
  REQUIRE(VolumeCalculator::property_from_string("orbital_density") ==
          VolumePropertyKind::MODensity);

  occ::io::MoldenReader reader(std::string(OCC_TEST_DATA_DIR) +
                               "/molden/water_uhf_sph.molden");
  occ::qm::Wavefunction wfn(reader);
  VolumeCalculator calc;
  calc.set_wavefunction(wfn);

  VolumeGenerationParameters params;
  params.property = VolumePropertyKind::MO;
  params.steps = {16, 16, 16};
  params.da = {0.4};
  params.db = {0.4};
  params.dc = {0.4};

  SECTION("needs an orbital") {
    REQUIRE_THROWS(calc.compute_volume(params));
  }

  // beta HOMO of the cation: a p-type lone pair, so both signs appear
  params.mo_number = static_cast<int>(wfn.mo.n_beta) - 1;
  params.spin = occ::isosurface::SpinComponent::Beta;
  auto mo = calc.compute_volume(params);
  Eigen::Tensor<double, 0> max_val = mo.data.maximum();
  Eigen::Tensor<double, 0> min_val = mo.data.minimum();
  REQUIRE(max_val() > 0.05);
  REQUIRE(min_val() < -0.05);

  params.property = VolumePropertyKind::MODensity;
  auto density = calc.compute_volume(params);
  Eigen::Tensor<double, 0> diff = (density.data - mo.data.square()).abs().maximum();
  REQUIRE(diff() < 1e-12);
}

TEST_CASE("Promolecule density holds its value at the nucleus",
          "[volume][promolecule]") {
  // an O atom at the origin and one 1 bohr away: the density at each nucleus
  // is close to the free atom's there, not its value 0.2 bohr out
  std::vector<occ::core::Atom> atoms{{8, 0.0, 0.0, 0.0}, {8, 1.0, 0.0, 0.0}};
  occ::isosurface::pointwise::PromolDensityFunctor func(atoms);
  occ::Mat3N points(3, 1);
  points << 0.0, 0.0, 0.0;
  occ::Vec values = occ::Vec::Zero(1);
  func(points, values);
  const auto basis = occ::slater::load_slaterbasis("thakkar");
  const auto &o = basis.at("O");
  const double expected = o.rho(0.0) + o.rho(1.0);
  REQUIRE(values(0) == Catch::Approx(expected).epsilon(1e-3));
}

TEST_CASE("Crystal void volume matches the fraction of the cell below the "
          "isovalue",
          "[volume][void]") {
  // urea's low-isovalue void runs through the cell edges: caps wound against
  // the marching-cubes surface gave 40.8 A^3 for a 23.3 A^3 void
  auto crystal =
      occ::io::load_crystal(std::string(OCC_TEST_DATA_DIR) + "/urea.cif");
  constexpr float iso = 0.002f;
  occ::isosurface::IsosurfaceGenerationParameters params;
  params.surface_kind = occ::isosurface::SurfaceKind::CrystalVoid;
  params.isovalue = iso;
  params.separation = 0.4;
  occ::isosurface::IsosurfaceCalculator calc;
  calc.set_crystal(crystal);
  calc.set_parameters(params);
  calc.compute();
  const double mesh_volume = calc.isosurface().volume();

  // the same field, sampled at cell-centred grid points
  occ::isosurface::VoidSurfaceFunctor field(crystal, 0.4f);
  constexpr int n = 40;
  occ::FMat3N frac(3, n * n * n);
  int k = 0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int l = 0; l < n; l++)
        frac.col(k++) = occ::FVec3(i + 0.5f, j + 0.5f, l + 0.5f) / n;
  occ::FVec values(frac.cols());
  field.batch(frac, values);
  const double fraction = (values.array() < iso).cast<double>().mean();
  const double grid_volume = fraction * crystal.unit_cell().volume();
  INFO("mesh " << mesh_volume << " grid " << grid_volume);
  REQUIRE(mesh_volume == Catch::Approx(grid_volume).epsilon(0.05));
}

TEST_CASE("Hirshfeld surface distances for fragments of fewer than six atoms",
          "[isosurface][hirshfeld]") {
  // BF4- and its first k atoms, in a cube of K+: the neighbour search asked
  // for six atoms and returned before assigning anything when there were
  // fewer
  const occ::Mat3N bf4 = (occ::Mat3N(3, 5) << 0.0, 0.81, -0.81, -0.81, 0.81,
                          0.0, 0.81, -0.81, 0.81, -0.81, 0.0, 0.81, 0.81,
                          -0.81, -0.81)
                             .finished();
  const occ::IVec bf4_z = (occ::IVec(5) << 5, 9, 9, 9, 9).finished();
  occ::Mat3N cube(3, 8);
  for (int i = 0; i < 8; i++)
    cube.col(i) = occ::Vec3((i & 1) ? 2.2 : -2.2, (i & 2) ? 2.2 : -2.2,
                            (i & 4) ? 2.2 : -2.2);
  const occ::core::Molecule env(occ::IVec::Constant(8, 19), cube);

  for (int k = 1; k <= 5; k++) {
    const occ::core::Molecule mol(bf4_z.head(k), bf4.leftCols(k));
    occ::isosurface::IsosurfaceGenerationParameters params;
    params.surface_kind = occ::isosurface::SurfaceKind::Hirshfeld;
    params.isovalue = 0.5;
    params.separation = 0.3;
    occ::isosurface::IsosurfaceCalculator calc;
    calc.set_molecule(mol);
    calc.set_environment(env);
    calc.set_parameters(params);
    calc.compute();
    const auto &surf = calc.isosurface();
    const auto &props = surf.properties;
    const auto *di = props.get<occ::FVec>("di");
    const auto *di_idx = props.get<occ::IVec>("di_idx");
    const auto *di_norm = props.get<occ::FVec>("di_norm");
    const auto *dnorm = props.get<occ::FVec>("dnorm");
    REQUIRE(di != nullptr);
    REQUIRE(di_idx != nullptr);
    REQUIRE(di_norm != nullptr);
    REQUIRE(dnorm != nullptr);
    const Eigen::Matrix3Xf pos = mol.positions().cast<float>();
    const Eigen::VectorXf vdw = mol.vdw_radii().cast<float>();
    const Eigen::Index nv = surf.vertices.cols();
    REQUIRE(nv > 0);
    int bad = 0;
    for (Eigen::Index v = 0; v < nv; v++) {
      // every atom of the fragment is among its nearest six
      float dmin = std::numeric_limits<float>::max(), nmin = dmin;
      for (int a = 0; a < k; a++) {
        const float d = (pos.col(a) - surf.vertices.col(v)).norm();
        dmin = std::min(dmin, d);
        nmin = std::min(nmin, (d - vdw(a)) / vdw(a));
      }
      const bool ok = (*di_idx)(v) >= 0 && (*di_idx)(v) < k &&
                      std::abs((*di)(v) - dmin) < 1e-4f &&
                      std::abs((*di_norm)(v) - nmin) < 1e-4f &&
                      std::isfinite((*dnorm)(v)) && std::abs((*dnorm)(v)) < 10.0f;
      bad += !ok;
    }
    INFO(k << " atoms: " << bad << " of " << nv << " vertices wrong");
    CHECK(bad == 0);
  }
}
