#include <filesystem>
#include <fmt/os.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/core/units.h>
#include <occ/io/cifwriter.h>
#include <occ/main/crystal_relax.h>
#include <occ/mults/crystal_optimizer.h>

namespace occ::main {

namespace {

constexpr double kKjPerMol = occ::units::AU_TO_KJ_PER_MOL;
constexpr double kAngstrom = occ::units::BOHR_TO_ANGSTROM;
/// Bohr: a relaxed crystal further than this from its space group is
/// written in P1
constexpr double kSymmetryTolerance = 2e-3;

double gpa_to_au(double p) {
  return p / (occ::units::AU_TO_JOULE /
              std::pow(occ::units::BOHR_TO_METER, 3) * occ::units::PA_TO_GPA);
}

/// Static and relaxed energies by term, per molecule in kJ/mol.
void log_energy_table(const occ::crystal::LatticeCalculatorResult &initial,
                      const occ::crystal::LatticeCalculatorResult &final_, int z) {
  const double k = kKjPerMol / z;
  occ::log::info("");
  occ::log::info("Lattice energy per molecule ({} in the cell), kJ/mol", z);
  occ::log::info("  {:<8s} {:>12s} {:>12s} {:>12s}", "term", "static",
                 "relaxed", "change");
  auto row = [&](const std::string &name, double a, double b) {
    occ::log::info("  {:<8s} {:>12.3f} {:>12.3f} {:>+12.3f}", name, a * k,
                   b * k, (b - a) * k);
  };
  for (const auto &[name, e] : initial.components) {
    double f = 0.0;
    for (const auto &[n2, e2] : final_.components)
      if (n2 == name)
        f = e2;
    row(name, e, f);
  }
  occ::log::info("  {}", std::string(47, '-'));
  row("total", initial.energy, final_.energy);
}

/// Initial and relaxed cell parameters.
void log_cell_table(const Mat3 &initial, const Mat3 &relaxed) {
  using occ::crystal::UnitCell;
  const auto u0 = UnitCell::from_lattice_vectors(initial * kAngstrom);
  const auto u1 = UnitCell::from_lattice_vectors(relaxed * kAngstrom);
  const Vec3 l0 = u0.lengths(), l1 = u1.lengths();
  const Vec3 a0 = u0.angles() * (180.0 / M_PI), a1 = u1.angles() * (180.0 / M_PI);
  occ::log::info("");
  occ::log::info("Cell");
  occ::log::info("  {:<10s} {:>12s} {:>12s} {:>12s}", "", "initial", "relaxed",
                 "change");
  auto row = [](const std::string &name, double a, double b, int prec) {
    occ::log::info("  {:<10s} {:>12.{}f} {:>12.{}f} {:>+11.2f}%", name, a, prec,
                   b, prec, 100.0 * (b - a) / a);
  };
  const char *len[] = {"a (A)", "b (A)", "c (A)"};
  const char *ang[] = {"alpha", "beta", "gamma"};
  for (int i = 0; i < 3; ++i)
    row(len[i], l0(i), l1(i), 4);
  for (int i = 0; i < 3; ++i)
    row(ang[i], a0(i), a1(i), 3);
  row("V (A^3)", u0.volume(), u1.volume(), 3);
}

std::string extxyz_frame(const IVec &numbers, const Mat3N &positions,
                         const Mat3 &lattice, double energy, int step) {
  const Mat3 L = lattice * kAngstrom;
  std::string out = fmt::format(
      "{}\nLattice=\"{:.10f} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f} "
      "{:.10f} {:.10f}\" Properties=species:S:1:pos:R:3 step={} "
      "energy={:.10f} pbc=\"T T T\"\n",
      numbers.size(), L(0, 0), L(1, 0), L(2, 0), L(0, 1), L(1, 1), L(2, 1),
      L(0, 2), L(1, 2), L(2, 2), step, energy * kKjPerMol);
  for (int i = 0; i < numbers.size(); ++i) {
    const Vec3 p = positions.col(i) * kAngstrom;
    out += fmt::format("{} {:.10f} {:.10f} {:.10f}\n",
                       occ::core::Element(numbers(i)).symbol(), p.x(), p.y(),
                       p.z());
  }
  return out;
}

occ::Mat3 voigt_stress_to_tensor(const occ::Vec6 &s) {
  occ::Mat3 sigma;
  sigma << s[0], s[5], s[4], s[5], s[1], s[3], s[4], s[3], s[2];
  return sigma;
}

/// The term the residual stress adds to the elastic constants at a
/// finitely stressed state (the "stress-corrected" constants).
occ::Mat6 finite_stress_correction_voigt(const occ::Vec6 &stress) {
  std::array<occ::Mat3, 6> B;
  for (auto &b : B)
    b.setZero();
  B[0](0, 0) = B[1](1, 1) = B[2](2, 2) = 1.0;
  B[3](1, 2) = B[3](2, 1) = 0.5;
  B[4](0, 2) = B[4](2, 0) = 0.5;
  B[5](0, 1) = B[5](1, 0) = 0.5;
  const occ::Mat3 sigma = voigt_stress_to_tensor(stress);
  occ::Mat6 correction = occ::Mat6::Zero();
  for (int a = 0; a < 6; ++a)
    for (int b = 0; b < 6; ++b) {
      double val = 0.0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          for (int k = 0; k < 3; ++k)
            for (int l = 0; l < 3; ++l) {
              const double A =
                  0.5 * ((i == k ? sigma(j, l) : 0.0) +
                         (j == k ? sigma(i, l) : 0.0) +
                         (i == l ? sigma(j, k) : 0.0) +
                         (j == l ? sigma(i, k) : 0.0) -
                         (k == l ? 2.0 * sigma(i, j) : 0.0));
              val += B[a](i, j) * A * B[b](k, l);
            }
      correction(a, b) = val;
    }
  return 0.5 * (correction + correction.transpose());
}

double au_to_gpa(double p) { return p / gpa_to_au(1.0); }

void print_mat6(const occ::Mat6 &C) {
  for (int i = 0; i < 6; ++i)
    occ::log::info("  {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} "
                   "{:>10.3f}",
                   C(i, 0), C(i, 1), C(i, 2), C(i, 3), C(i, 4), C(i, 5));
}

void report_elastic(const occ::crystal::ElasticConstants &C, bool converged,
                    const std::string &filename) {
  const occ::Vec6 stress = C.stress * au_to_gpa(1.0);
  const occ::Mat6 clamped_raw = C.clamped * au_to_gpa(1.0);
  const occ::Mat6 relaxed_raw = C.relaxed * au_to_gpa(1.0);
  const occ::Mat6 correction = finite_stress_correction_voigt(stress);
  const occ::Mat6 clamped = clamped_raw + correction;
  const occ::Mat6 relaxed = relaxed_raw + correction;
  occ::log::info("");
  occ::log::info("Elastic constants of the relaxed crystal (GPa; finite "
                 "differences of the gradient, {} evaluations):",
                 C.evaluations);
  occ::log::info("  Residual stress [s11,s22,s33,s23,s13,s12] (GPa): "
                 "[{:+.4f}, {:+.4f}, {:+.4f}, {:+.4f}, {:+.4f}, {:+.4f}]",
                 stress[0], stress[1], stress[2], stress[3], stress[4],
                 stress[5]);
  occ::log::info("  Clamped elastic constants C_ij (raw, without stress "
                 "correction):");
  print_mat6(clamped_raw);
  occ::log::info("  Clamped elastic constants C_ij (stress-corrected):");
  print_mat6(clamped);
  if (converged) {
    occ::log::info("  Relaxed elastic constants C_ij (raw, without stress "
                   "correction):");
    print_mat6(relaxed_raw);
    occ::log::info("  Relaxed elastic constants C_ij (stress-corrected):");
    print_mat6(relaxed);
    occ::log::info("  Relaxed: {} near-null internal mode(s) left out",
                   C.dropped_modes);
  } else {
    occ::log::warn("  Relaxed elastic constants left out: the structure is "
                   "not at a minimum");
  }
  if (filename.empty())
    return;
  if (std::filesystem::path(filename).extension() == ".json") {
    nlohmann::json j;
    auto rows = [](const occ::Mat6 &M) {
      nlohmann::json out = nlohmann::json::array();
      for (int i = 0; i < 6; ++i) {
        nlohmann::json row = nlohmann::json::array();
        for (int k = 0; k < 6; ++k)
          row.push_back(M(i, k));
        out.push_back(row);
      }
      return out;
    };
    j["clamped_gpa"] = rows(clamped);
    j["clamped_raw_gpa"] = rows(clamped_raw);
    if (converged) {
      j["relaxed_gpa"] = rows(relaxed);
      j["relaxed_raw_gpa"] = rows(relaxed_raw);
    }
    std::ofstream(filename) << j.dump(2) << "\n";
  } else {
    std::ofstream out(filename);
    const Eigen::IOFormat fmt(6, 0, "  ", "\n");
    out << "# Clamped elastic constants (GPa)\n"
        << clamped.format(fmt) << "\n";
    if (converged)
      out << "\n# Relaxed elastic constants (GPa)\n"
          << relaxed.format(fmt) << "\n";
  }
  occ::log::info("wrote the elastic constants to {}", filename);
}

} // namespace

void add_crystal_relax_options(CLI::App *app, CrystalRelaxOptions &o,
                               bool with_relax) {
  if (with_relax)
    app->add_flag("--relax", o.relax,
                  "relax the crystal (rigid molecules and the cell, under its "
                  "space group) and report the relaxed lattice energy too, "
                  "writing <basename>_relaxed.cif");
  app->add_flag("--fixed-cell", o.fixed_cell,
                "relax the molecules but keep the cell (implies --relax)");
  app->add_flag("--relax-atoms", o.relax_atoms,
                "relax every atom, not rigid molecules (implies --relax): "
                "only for energy models with intramolecular terms, which "
                "neither -m dma nor -m desxff has");
  app->add_flag("--no-symmetry", o.no_symmetry,
                "relax in P1, every molecule free: a check on whether the "
                "structure wants to break its symmetry");
  app->add_option("--pressure", o.pressure_gpa,
                  "external pressure (GPa) for --relax");
  app->add_option("--optimizer", o.optimizer,
                  "relaxation optimiser: trust-region (default), lbfgs or "
                  "mstmin")
      ->check(CLI::IsMember({"trust-region", "lbfgs", "mstmin"}));
  app->add_option("--gtol", o.gradient_tolerance,
                  "relaxation converged when every gradient component is "
                  "below this, kJ/mol/A per unit cell: forces, torques over "
                  "the molecule's radius of gyration, strain derivatives over "
                  "the longest cell edge (default 0.01)");
  app->add_option("--max-iter", o.max_iterations,
                  "relaxation: at most this many energy evaluations");
  app->add_flag("--elastic", o.elastic,
                "after a free-cell relaxation, the relaxed crystal's elastic "
                "constants, clamped and relaxed (by finite differences of the "
                "gradient; on by default for -m dma)");
  app->add_option("--write-elastic", o.elastic_tensor_file,
                  "write the elastic constants to this file (.json, or text "
                  "otherwise); implies --elastic");
  app->add_flag("--trajectory", o.trajectory,
                "write every accepted relaxation step to "
                "<basename>_trajectory.xyz (extended XYZ)");
}

occ::crystal::CrystalRelaxSettings
crystal_relax_settings(const CrystalRelaxOptions &o) {
  occ::crystal::CrystalRelaxSettings s;
  s.mode = o.relax_atoms ? occ::crystal::RelaxMode::Atoms
                         : occ::crystal::RelaxMode::Rigid;
  s.relax_cell = !o.fixed_cell;
  s.use_symmetry = !o.no_symmetry;
  s.pressure = gpa_to_au(o.pressure_gpa);
  // kJ/mol/A -> Hartree/Bohr
  s.gradient_tolerance = o.gradient_tolerance / kKjPerMol * kAngstrom;
  s.max_iterations = o.max_iterations;
  // the line-search minimisers stop on the trust region's test
  if (o.optimizer == "lbfgs")
    s.minimizer =
        occ::mults::line_search_minimizer(occ::mults::OptimizationMethod::LBFGS);
  else if (o.optimizer == "mstmin")
    s.minimizer = occ::mults::line_search_minimizer(
        occ::mults::OptimizationMethod::MSTMIN);
  return s;
}

CrystalRelaxReport relax_and_report(
    occ::crystal::LatticeCalculator &calculator,
    const occ::crystal::PeriodicStructure &structure,
    const occ::crystal::Crystal *reference, const CrystalRelaxOptions &options,
    int z, const std::string &basename, const std::string &cif_filename) {
  if (options.relax_atoms && !calculator.supports_atom_relaxation())
    throw std::runtime_error(
        "--relax-atoms needs an energy model whose energy holds each molecule "
        "together (intramolecular terms) and has a gradient for any move of "
        "any atom; -m dma treats molecules as rigid bodies, and -m desxff has "
        "no intramolecular terms (its molecules would come apart)");
  auto settings = crystal_relax_settings(options);
  occ::log::info("Relaxing {} with the {} optimiser, {} cell{}, gradient "
                 "tolerance {:.1e} kJ/mol/A",
                 options.relax_atoms ? "every atom" : "rigid molecules",
                 options.optimizer, options.fixed_cell ? "fixed" : "free",
                 options.no_symmetry ? ", no symmetry (P1)" : "",
                 options.gradient_tolerance);
  std::optional<fmt::ostream> trajectory;
  if (options.trajectory) {
    const auto name = basename + "_trajectory.xyz";
    trajectory.emplace(fmt::output_file(name));
    settings.on_step = [&](int step, double e, const Mat3N &r,
                           const Mat3 &L) {
      trajectory->print("{}",
                        extxyz_frame(structure.atomic_numbers, r, L, e, step));
    };
    occ::log::info("writing the relaxation trajectory to {}", name);
  }

  CrystalRelaxReport report;
  report.result =
      occ::crystal::relax_crystal(calculator, structure, settings);
  if (trajectory)
    trajectory->close();
  const auto &r = report.result;

  log_energy_table(r.initial, r.final, z);
  if (options.pressure_gpa != 0.0)
    occ::log::info("Enthalpy E + pV per molecule: {:.3f} -> {:.3f} kJ/mol",
                   r.initial_enthalpy * kKjPerMol / z,
                   r.enthalpy * kKjPerMol / z);
  log_cell_table(structure.lattice, r.lattice);
  occ::log::info("");
  occ::log::info("{} steps, {} energy evaluations, max gradient {:.2e} "
                 "kJ/mol/A: {}",
                 r.iterations, r.evaluations,
                 r.max_gradient * kKjPerMol / kAngstrom,
                 r.converged ? "converged" : "NOT converged (" +
                                                 r.termination + ")");
  if (!r.converged)
    occ::log::warn("relaxation not converged: {}", r.termination);

  if (reference) {
    auto out = occ::crystal::symmetrised_crystal(
        *reference, r.positions, r.lattice, &report.symmetry_deviation);
    report.kept_symmetry = report.symmetry_deviation <= kSymmetryTolerance;
    if (!report.kept_symmetry) {
      occ::log::warn("the relaxed structure broke {} ({:.1e} Bohr from it); "
                     "writing it in P1",
                     reference->space_group().symbol(),
                     report.symmetry_deviation);
      out = occ::crystal::Crystal(
          occ::crystal::AsymmetricUnit(r.lattice.inverse() * r.positions,
                                       structure.atomic_numbers),
          occ::crystal::SpaceGroup(1),
          occ::crystal::UnitCell::from_lattice_vectors(r.lattice *
                                                       kAngstrom));
    } else {
      occ::log::info("the relaxed structure keeps {} (to {:.1e} Bohr)",
                     reference->space_group().symbol(),
                     report.symmetry_deviation);
    }
    const auto filename =
        cif_filename.empty() ? basename + "_relaxed.cif" : cif_filename;
    occ::io::CifWriter writer;
    writer.write(filename, out, basename + "_relaxed");
    occ::log::info("wrote the relaxed structure to {}", filename);
    report.crystal = std::move(out);
  }

  if ((options.elastic || !options.elastic_tensor_file.empty()) &&
      !options.fixed_cell) {
    calculator.update_neighbours(r.positions, r.lattice, true);
    occ::crystal::PeriodicStructure relaxed = structure;
    relaxed.positions = r.positions;
    relaxed.lattice = r.lattice;
    report.elastic =
        occ::crystal::elastic_constants(calculator, relaxed, settings.mode);
    report_elastic(*report.elastic, r.converged, options.elastic_tensor_file);
  } else if (!options.elastic_tensor_file.empty()) {
    occ::log::warn("no elastic constants written to {}: they need a free-cell "
                   "relaxation (drop --fixed-cell)",
                   options.elastic_tensor_file);
  }
  return report;
}

} // namespace occ::main
