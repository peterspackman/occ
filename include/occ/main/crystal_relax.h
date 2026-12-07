#pragma once
/// The command-line front end of occ::crystal::relax_crystal, shared by
/// every energy model that can relax a crystal (`occ elat --relax`, `occ
/// desxff relax`, the `occ ropt` alias): options, logging, the relaxed CIF
/// and the trajectory.
#include <CLI/App.hpp>
#include <occ/crystal/crystal.h>
#include <occ/crystal/crystal_relax.h>
#include <optional>
#include <string>

namespace occ::main {

struct CrystalRelaxOptions {
  bool relax{false};
  bool fixed_cell{false};  ///< relax the molecules only (implies relax)
  /// every atom free rather than rigid molecules (implies relax); only for
  /// calculators that supports_atom_relaxation()
  bool relax_atoms{false};
  bool no_symmetry{false}; ///< P1: a check for symmetry breaking
  double pressure_gpa{0.0};
  std::string optimizer{"trust-region"}; ///< or lbfgs, mstmin
  /// kJ/mol/Angstrom per cell, on the scaled coordinates (see
  /// CrystalRelaxSettings::gradient_tolerance)
  double gradient_tolerance{0.01};
  int max_iterations{500};               ///< energy evaluations
  /// after a free-cell relaxation, the elastic constants (finite
  /// differences of the gradient: occ::crystal::elastic_constants)
  bool elastic{false};
  std::string elastic_tensor_file; ///< .json or text; implies elastic
  bool trajectory{false};          ///< <basename>_trajectory.xyz
  bool active() const { return relax || fixed_cell || relax_atoms; }
};

/// --relax (unless !with_relax: the command always relaxes), --fixed-cell,
/// --relax-atoms, --no-symmetry, --pressure, --optimizer, --gtol, --max-iter,
/// --elastic, --write-elastic, --trajectory
void add_crystal_relax_options(CLI::App *app, CrystalRelaxOptions &options,
                               bool with_relax = true);

/// The optimiser settings the options ask for.
occ::crystal::CrystalRelaxSettings
crystal_relax_settings(const CrystalRelaxOptions &options);

struct CrystalRelaxReport {
  occ::crystal::CrystalRelaxResult result;
  std::optional<occ::crystal::ElasticConstants> elastic;
  /// The relaxed crystal (when relaxed from one): in the original space
  /// group if the structure kept it, else in P1.
  std::optional<occ::crystal::Crystal> crystal;
  double symmetry_deviation{0.0}; ///< Bohr, from the original space group
  bool kept_symmetry{true};
};

/// Relax `structure` with `calculator` and log the static and relaxed
/// energies per molecule (`z` in the cell) by component, the cell and the
/// convergence. With `reference` (the crystal `structure` is
/// periodic_structure() of), write the relaxed crystal to `cif_filename`
/// (default <basename>_relaxed.cif). With options.elastic (or a
/// --write-elastic file) and a free cell, log (and write) the relaxed
/// crystal's elastic constants.
CrystalRelaxReport
relax_and_report(occ::crystal::LatticeCalculator &calculator,
                 const occ::crystal::PeriodicStructure &structure,
                 const occ::crystal::Crystal *reference,
                 const CrystalRelaxOptions &options, int z,
                 const std::string &basename,
                 const std::string &cif_filename = "");

} // namespace occ::main
