#include <optional>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <filesystem>
#include <fmt/core.h>
#include <fstream>
#include <occ/core/log.h>
#include <occ/core/molecule.h>
#include <occ/core/timings.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/core/vibration.h>
#include <occ/driver/geometry_optimization.h>
#include <occ/io/cifparser.h>
#include <occ/io/core_json.h>
#include <occ/xtb/smd_xtb.h>
#include <occ/io/dftb_gen.h>
#include <occ/io/load_geometry.h>
#include <occ/io/shelxfile.h>
#include <occ/io/occ_input.h>
#include <occ/io/xyz.h>
#include <occ/main/occ_tb.h>
#include <occ/main/version.h>
#include <occ/qm/wavefunction.h>
#include <occ/xtb/xtb_calculator.h>

namespace occ::main {

namespace {

namespace fs = std::filesystem;

// Save a converged GFN2 wavefunction next to the input geometry, one file
// per requested format. `<stem><suffix>.owf.<fmt>` (e.g. water.owf.json or
// water_opt.owf.json). Empty entries in `formats` are skipped; formats not
// understood by `Wavefunction::save` log a warning from save() itself.
void write_wavefunction(const occ::qm::Wavefunction &wfn,
                        const std::string &input_path,
                        const std::vector<std::string> &formats,
                        const std::string &suffix = "") {
  if (formats.empty())
    return;
  fs::path base(input_path);
  fs::path parent = base.parent_path();
  const std::string stem = base.stem().string();
  for (const auto &fmt_ext : formats) {
    if (fmt_ext.empty())
      continue;
    fs::path path =
        parent / fmt::format("{}{}.owf.{}", stem, suffix, fmt_ext);
    if (fmt_ext != "json")
      occ::log::warn("{} keeps GFN2-xTB's valence orbitals and effective "
                     "nuclear charges, not its atomic multipoles: properties "
                     "computed from it will not match GFN2's own",
                     path.filename().string());
    occ::qm::Wavefunction copy = wfn; // save() is non-const
    copy.save(path.string());          // save() logs the path on success
  }
}

// Decide whether `filename` resolves to a Crystal or a Molecule.
// CIF → always crystal. .gen → either (parser detects). .xyz → molecular.
enum class Kind { Molecule, Crystal };

Kind classify(const std::string &filename) {
  if (occ::io::CifParser::is_likely_cif_filename(filename) ||
      occ::io::ShelxFile::is_likely_shelx_filename(filename))
    return Kind::Crystal;
  if (occ::io::DftbGenFormat::is_likely_gen_filename(filename)) {
    // DftbGenFormat::is_periodic() is declared but undefined; probe by
    // attempting to extract a crystal — gen-as-cluster yields nullopt.
    occ::io::DftbGenFormat g;
    g.parse(filename);
    return g.crystal().has_value() ? Kind::Crystal : Kind::Molecule;
  }
  if (occ::io::XyzFileReader::is_likely_xyz_filename(filename))
    return Kind::Molecule;
  throw std::runtime_error(fmt::format(
      "occ tb: unsupported input '{}' (expect .xyz / .cif / .res / .gen)",
      filename));
}

void run_periodic(const TbConfig &cfg) {
  auto crystal = occ::io::load_crystal(cfg.filename);
  if (!cfg.solvent.empty() || cfg.optimize || cfg.frequencies)
    throw std::runtime_error(
        "occ tb: -s/--solvent, --opt and --freq are for molecules; a crystal "
        "gets a single-point periodic calculation");
  if (cfg.multiplicity != 1) {
    throw std::runtime_error(
        "occ tb: the periodic GFN2 SCC is restricted only; --multiplicity is "
        "supported for molecular inputs");
  }
  occ::xtb::XtbCalculator calc(crystal);
  calc.set_charge(cfg.charge);
  calc.set_temperature(cfg.electronic_temperature);
  calc.set_include_multipoles(cfg.include_multipoles);
  calc.set_include_dispersion(cfg.include_dispersion);
  if (cfg.kpoints[0] != 1 || cfg.kpoints[1] != 1 || cfg.kpoints[2] != 1) {
    calc.set_kpoints(cfg.kpoints[0], cfg.kpoints[1], cfg.kpoints[2]);
  }
  occ::log::info("{:-<72s}", "GFN2-xTB periodic ");
  occ::log::info("input          : {}", cfg.filename);
  occ::log::info("atoms          : {}", calc.num_atoms());
  occ::log::info("k-points       : {} × {} × {}", cfg.kpoints[0],
                  cfg.kpoints[1], cfg.kpoints[2]);
  occ::log::info("multipoles     : {}", cfg.include_multipoles ? "on" : "off");
  occ::log::info("dispersion     : {}", cfg.include_dispersion ? "on" : "off");
  occ::log::info("charge         : {:+.3f} e", cfg.charge);

  const double e_total = calc.single_point_energy();
  if (!calc.last_result().converged) {
    occ::log::error("SCC did not converge.");
    return;
  }
  occ::log::info("");
  calc.print_summary();
  occ::log::info("");
  occ::log::info("Energy decomposition  ----------------");
  occ::log::info("  SCC                : {:>20.12f} Ha", calc.scc_energy());
  occ::log::info("  Repulsion          : {:>20.12f} Ha",
                  calc.repulsion_energy());
  occ::log::info("  Dispersion         : {:>20.12f} Ha",
                  calc.dispersion_energy());
  occ::log::info("  Total              : {:>20.12f} Ha", e_total);

  // Periodic GFN2 wavefunction: Γ-only central-cell snapshot, suitable
  // for cube / isosurface visualisation. `--lattice-energy` adds per-
  // monomer SCCs below but their wavefunctions are not persisted to
  // keep the output set predictable — run them as standalone `occ tb`
  // jobs if you need their files.
  write_wavefunction(calc.to_wavefunction(), cfg.filename, cfg.formats);

  if (cfg.lattice_energy) {
    // Lattice energy = E_crystal − Σ_i E_mol_i over the unit cell, where
    // each unit-cell molecule's energy is taken from its symmetry-unique
    // representative. Reported per molecule in kJ/mol.
    const auto &uc_mols = crystal.unit_cell_molecules();
    const auto &uniq_mols = crystal.symmetry_unique_molecules();
    const int n_uniq = static_cast<int>(uniq_mols.size());
    const int n_uc = static_cast<int>(uc_mols.size());
    occ::log::info("");
    occ::log::info("{:-<72s}", "Lattice energy via molecular GFN2 ");
    occ::log::info("unit-cell molecules : {}", n_uc);
    occ::log::info("symmetry-unique     : {}", n_uniq);

    std::vector<double> e_unique(n_uniq, 0.0);
    for (int i = 0; i < n_uniq; ++i) {
      occ::xtb::XtbCalculator mol_calc(uniq_mols[i]);
      mol_calc.set_charge(cfg.charge);
      mol_calc.set_include_multipoles(cfg.include_multipoles);
      mol_calc.set_include_dispersion(cfg.include_dispersion);
      const double e_mol = mol_calc.single_point_energy();
      if (!mol_calc.last_result().converged) {
        occ::log::error("Molecular SCC for unique mol {} did not converge.", i);
        return;
      }
      e_unique[i] = e_mol;
      occ::log::info("  unique mol {:>2d}  ({:>3d} atoms)  E = {:>20.12f} Ha",
                      i, mol_calc.num_atoms(), e_mol);
    }

    double e_mol_sum = 0.0;
    for (const auto &m : uc_mols) {
      const int idx = m.asymmetric_molecule_idx();
      e_mol_sum += e_unique[idx];
    }
    const double e_lat_cell = e_total - e_mol_sum;
    const double e_lat_per_mol_ha = e_lat_cell / std::max(n_uc, 1);
    const double e_lat_per_mol_kjmol =
        e_lat_per_mol_ha * occ::units::AU_TO_KJ_PER_MOL;
    occ::log::info("  Σ molecular        = {:>20.12f} Ha", e_mol_sum);
    occ::log::info("  E_lattice / cell   = {:>20.12f} Ha", e_lat_cell);
    occ::log::info("  E_lattice / mol    = {:>20.12f} Ha   ({:>+8.2f} kJ/mol)",
                    e_lat_per_mol_ha, e_lat_per_mol_kjmol);
  }
}

// Save the vibrational analysis next to the input geometry as
// `<stem>_freq.json`, the same layout `occ scf --driver=opt --freq` writes
// (frequencies, mass-weighted normal modes, Hessian).
void write_frequencies(const occ::core::VibrationalModes &modes,
                       const TbConfig &cfg) {
  fs::path base(cfg.filename);
  fs::path path =
      base.parent_path() / fmt::format("{}_freq.json", base.stem().string());
  nlohmann::json j;
  occ::core::to_json(j, modes);
  j["method"] = "gfn2";
  j["step_size_bohr"] = cfg.freq_step_bohr;
  j["projected_tr_rot"] = cfg.freq_project_tr_rot;
  std::ofstream file(path);
  if (!file) {
    throw std::runtime_error(
        fmt::format("occ tb: could not open '{}' for writing", path.string()));
  }
  file << j.dump(4);
  occ::log::info("Vibrational analysis written to {}", path.string());
}

void run_frequencies(occ::xtb::XtbCalculator &calc, const TbConfig &cfg) {
  // Numerical Hessian via FD of the (multipole-on) analytical gradient,
  // then mass-weighted diagonalisation with optional t/r projection. Cost
  // ≈ 6N analytical-gradient evaluations.
  occ::log::info("");
  occ::log::info("{:-<72s}", "Vibrational analysis ");
  occ::log::info("Hessian step    : {:.4f} Bohr", cfg.freq_step_bohr);
  occ::log::info("Project T/R     : {}",
                  cfg.freq_project_tr_rot ? "yes (ORCA-style)" : "no");
  auto modes = calc.compute_vibrational_modes(cfg.freq_step_bohr,
                                               cfg.freq_project_tr_rot);
  write_frequencies(modes, cfg);
  occ::log::info("");
  // Sorted ascending — translations + rotations come first (≈0 with t/r
  // projection on, otherwise some imaginary "soft" modes).
  auto sorted = modes.get_all_frequencies();
  occ::log::info("{:>6s} {:>14s} {:>14s}", "Mode", "Freq (cm⁻¹)",
                  "Freq (meV)");
  occ::log::info("{:-<38s}", "");
  constexpr double cm_to_meV = 0.1239841974;
  for (Eigen::Index i = 0; i < sorted.size(); ++i) {
    occ::log::info("{:6d} {:14.2f} {:14.2f}", i + 1, sorted(i),
                    sorted(i) * cm_to_meV);
  }
  // Pull out the (likely) vibrational modes — the largest 3N-6 (or 3N-5
  // for linear). Reported separately for convenience.
  const auto N = static_cast<int>(modes.n_atoms());
  const int n_vib = std::max(0, 3 * N - 6);
  if (n_vib > 0) {
    occ::log::info("");
    occ::log::info("Vibrational modes (top {}):", n_vib);
    for (Eigen::Index i = sorted.size() - n_vib; i < sorted.size(); ++i) {
      occ::log::info("  {:14.2f} cm⁻¹", sorted(i));
    }
  }
}

void run_molecular(const TbConfig &cfg) {
  auto mol = occ::io::load_molecule(cfg.filename);

  if (cfg.optimize && (!cfg.include_multipoles || !cfg.include_dispersion))
    throw std::runtime_error(
        "occ tb: --no-multipoles and --no-dispersion are not available with "
        "--opt (the optimiser's gradient includes both)");

  if (cfg.optimize) {
    // Build a minimal OccInput and route through the existing
    // `geometry_optimization` driver. The driver's MethodKind::GFN2 branch
    // calls `XtbCalculator::compute_energy_and_gradient(numerical=false)`,
    // which is the analytical multipole-on gradient validated in
    // tests/xtb_native_tests.cpp.
    occ::io::OccInput input;
    input.method.name = "gfn2";
    input.geometry.set_molecule(mol);
    input.electronic.charge = cfg.charge;
    input.electronic.multiplicity = cfg.multiplicity;
    input.electronic.spin_polarization = cfg.spin_polarization;
    input.electronic.electronic_temperature = cfg.electronic_temperature;
    input.solvent.solvent_name = cfg.solvent;
    input.optimization.max_iterations = cfg.opt_max_iterations;
    input.filename = cfg.filename;
    occ::log::info("{:-<72s}", "GFN2-xTB molecular optimization ");
    occ::log::info("input          : {}", cfg.filename);
    occ::log::info("atoms          : {}", mol.size());
    occ::log::info("multipoles     : on (analytical gradient)");
    occ::log::info("charge         : {:+.3f} e", cfg.charge);
    occ::log::info("multiplicity   : {}", cfg.multiplicity);
    occ::log::info("solvent        : {}",
                   cfg.solvent.empty() ? "none (gas phase)" : cfg.solvent);
    occ::log::info("");
    auto wfn = occ::driver::geometry_optimization(input);
    if (!cfg.solvent.empty()) {
      // the solvation free energy at the optimised geometry
      occ::core::Molecule opt_mol(wfn.atoms);
      occ::xtb::XtbCalculator gas(opt_mol);
      gas.set_charge(cfg.charge);
      gas.set_num_unpaired_electrons(cfg.multiplicity - 1);
      gas.set_spin_polarization(cfg.spin_polarization);
      gas.set_temperature(cfg.electronic_temperature);
      const double dg = (wfn.energy.total - gas.single_point_energy()) *
                        occ::units::AU_TO_KJ_PER_MOL;
      occ::log::info("dG(solv) at the optimised geometry: {:.3f} kJ/mol "
                     "({:.3f} kcal/mol)",
                     dg, dg * occ::units::KJ_TO_KCAL);
    }
    // Save the converged wavefunction at the optimised geometry. The
    // driver already returned it from `to_wavefunction()`, so no extra
    // SCC is needed.
    write_wavefunction(wfn, cfg.filename, cfg.formats, "_opt");
    if (cfg.frequencies) {
      // Vibrational analysis on the optimized geometry. The optimizer
      // returns a Wavefunction with the converged atoms baked in; rebuild
      // an XtbCalculator from those atoms.
      occ::core::Molecule opt_mol(wfn.atoms);
      occ::xtb::XtbCalculator opt_calc(opt_mol);
      opt_calc.set_charge(cfg.charge);
      opt_calc.set_num_unpaired_electrons(cfg.multiplicity - 1);
      opt_calc.set_spin_polarization(cfg.spin_polarization);
      opt_calc.set_temperature(cfg.electronic_temperature);
      opt_calc.set_include_multipoles(cfg.include_multipoles);
      opt_calc.set_include_dispersion(cfg.include_dispersion);
      if (!cfg.solvent.empty()) {
        // The geometry was optimised in solvent; the Hessian has to be too.
        opt_calc.set_solvation_model(
            std::make_shared<occ::xtb::SmdSolvationModel>(cfg.solvent));
      }
      run_frequencies(opt_calc, cfg);
    }
    return;
  }

  occ::xtb::XtbCalculator calc(mol);
  calc.set_charge(cfg.charge);
  calc.set_num_unpaired_electrons(cfg.multiplicity - 1);
  calc.set_spin_polarization(cfg.spin_polarization);
  calc.set_temperature(cfg.electronic_temperature);
  calc.set_include_multipoles(cfg.include_multipoles);
  calc.set_include_dispersion(cfg.include_dispersion);
  occ::log::info("{:-<72s}", "GFN2-xTB molecular ");
  occ::log::info("input          : {}", cfg.filename);
  occ::log::info("atoms          : {}", calc.num_atoms());
  occ::log::info("multipoles     : {}", cfg.include_multipoles ? "on" : "off");
  occ::log::info("dispersion     : {}", cfg.include_dispersion ? "on" : "off");
  occ::log::info("charge         : {:+.3f} e", cfg.charge);
  occ::log::info("multiplicity   : {}{}", cfg.multiplicity,
                  cfg.multiplicity > 1 ? " (spin-unrestricted)" : "");

  const double e_total = calc.single_point_energy();
  if (!calc.last_result().converged) {
    occ::log::error("SCC did not converge.");
    return;
  }
  occ::log::info("");
  calc.print_summary();
  occ::log::info("");
  occ::log::info("Total energy        : {:>20.12f} Ha", e_total);

  // With a solvent, the solvated calculation is the result: its wavefunction
  // is the one saved and its Hessian gives the frequencies.
  std::optional<occ::xtb::XtbCalculator> solvated_calc;
  if (!cfg.solvent.empty()) {
    // A second SCC with the reaction field on: the difference is the solvation
    // free energy, and the model reports its electrostatic and CDS parts.
    auto &solvated = solvated_calc.emplace(mol);
    solvated.set_charge(cfg.charge);
    solvated.set_num_unpaired_electrons(cfg.multiplicity - 1);
    solvated.set_spin_polarization(cfg.spin_polarization);
    solvated.set_temperature(cfg.electronic_temperature);
    solvated.set_include_multipoles(cfg.include_multipoles);
    solvated.set_include_dispersion(cfg.include_dispersion);
    auto smd = std::make_shared<occ::xtb::SmdSolvationModel>(cfg.solvent);
    solvated.set_solvation_model(smd);
    const double e_solvated = solvated.single_point_energy();
    if (!solvated.last_result().converged) {
      occ::log::error("Solvated SCC did not converge.");
    } else {
      const double dg = (e_solvated - e_total) * occ::units::AU_TO_KJ_PER_MOL;
      occ::log::info("");
      occ::log::info("Solvation: {}", smd->name());
      occ::log::info("  E(solvated)       : {:>20.12f} Ha", e_solvated);
      occ::log::info("  dG(solv)          : {:>10.3f} kJ/mol ({:.3f} kcal/mol)",
                     dg, dg * occ::units::KJ_TO_KCAL);
      if (auto surfaces = smd->surfaces()) {
        double parts = 0.0;
        if (surfaces->coulomb) {
          const double e = surfaces->coulomb->energies.sum() *
                           occ::units::AU_TO_KJ_PER_MOL;
          parts += e;
          occ::log::info("    electrostatic   : {:>10.3f} kJ/mol", e);
        }
        if (surfaces->cds) {
          const double e =
              surfaces->cds->energies.sum() * occ::units::AU_TO_KJ_PER_MOL;
          parts += e;
          occ::log::info("    CDS             : {:>10.3f} kJ/mol", e);
        }
        // the rest: the cost of polarising the solute's own density
        occ::log::info("    polarisation    : {:>10.3f} kJ/mol", dg - parts);
      }
    }
  }

  auto &result_calc =
      (solvated_calc && solvated_calc->last_result().converged)
          ? *solvated_calc
          : calc;
  if (solvated_calc && &result_calc == &calc)
    throw std::runtime_error("occ tb: the solvated SCC did not converge");
  write_wavefunction(result_calc.to_wavefunction(), cfg.filename, cfg.formats);

  if (cfg.frequencies) {
    run_frequencies(result_calc, cfg);
  }
}

} // namespace

CLI::App *add_tb_subcommand(CLI::App &app) {
  auto cfg = std::make_shared<TbConfig>();
  CLI::App *tb = app.add_subcommand(
      "tb", "Run a tight-binding (GFN2-xTB) single point on .xyz / .cif / .gen");
  tb->fallthrough();

  auto *input_opt = tb->add_option("input", cfg->filename,
                                     "Geometry file (.xyz / .cif / .gen)");
  input_opt->required()->check(CLI::ExistingFile);
  tb->add_option("-c,--charge", cfg->charge, "Net charge (e)");
  tb->add_option("--multiplicity", cfg->multiplicity,
                  "Spin multiplicity 2S+1 (default 1). Values above 1 run the "
                  "spin-unrestricted SCC. Molecular inputs only.")
      ->check(CLI::PositiveNumber);
  tb->add_option("--spin-polarization", cfg->spin_polarization,
                  "Scale on the on-site spin-polarization constants (default "
                  "1). Pass 0 to reproduce plain `xtb --uhf`, where α and β "
                  "share one Hamiltonian and differ only in occupation.");
  tb->add_option("--etemp", cfg->electronic_temperature,
                  "Electronic temperature in K for Fermi smearing of the "
                  "orbital occupations (default 300). Raise it if the SCC "
                  "oscillates on near-degenerate frontier orbitals. "
                  "Molecular inputs only.");
  tb->add_option("-s,--solvent", cfg->solvent,
                 "SMD solvent name; also reports the solvation free energy "
                 "(molecular inputs only)");
  tb->add_flag("--no-multipoles{false}", cfg->include_multipoles,
                "Disable CAMM multipoles + anisotropic ES (charge-only SCC)");
  tb->add_flag("--no-dispersion{false}", cfg->include_dispersion,
                "Disable D4 dispersion");
  tb->add_option("-k,--kpoints", cfg->kpoints, "k-mesh (n1 n2 n3, default Γ-only)")
      ->expected(3);
  tb->add_flag("-L,--lattice-energy", cfg->lattice_energy,
                "After periodic SCC, compute molecular SCC for each "
                "symmetry-unique molecule and report lattice energy per "
                "molecule (kJ/mol). Crystal input only.");
  tb->add_flag("--opt", cfg->optimize,
                "Geometry optimization (TRIC coordinates). "
                "Molecular only. Writes <input>_opt.xyz on convergence and "
                "<input>_trj.xyz with the trajectory.");
  tb->add_option("--opt-max-iterations,--opt_max_iterations",
                  cfg->opt_max_iterations,
                  "Maximum number of optimization steps (default 100)")
      ->check(CLI::PositiveNumber);
  tb->add_flag("--freq,--frequencies", cfg->frequencies,
                "After SCC, compute the numerical Hessian (FD of the "
                "multipole-on analytical gradient, ~6N gradient calls) and "
                "report vibrational frequencies. Molecular only. Writes "
                "<input>_freq.json with the frequencies and normal modes.");
  tb->add_option("--freq-step", cfg->freq_step_bohr,
                  "Hessian FD step size in Bohr (default 0.005).");
  tb->add_flag("--no-project-tr-rot{false}", cfg->freq_project_tr_rot,
                "Disable translation/rotation projection of the mass-"
                "weighted Hessian (default on).");
  tb->add_option(
      "-o,--output", cfg->formats,
      "Wavefunction output formats (json, fchk; default json). Writes "
      "`<input>.owf.<fmt>` (and `<input>_opt.owf.<fmt>` with --opt). "
      "Periodic inputs save a Γ-only central-cell snapshot. Pass an "
      "empty value to disable.");

  tb->callback([cfg]() { run_tb_subcommand(*cfg); });
  return tb;
}

void run_tb_subcommand(const TbConfig &config) {
  occ::main::print_header();
  occ::log::info("");
  const Kind kind = classify(config.filename);
  if (kind == Kind::Crystal) {
    run_periodic(config);
  } else {
    run_molecular(config);
  }
}

} // namespace occ::main
