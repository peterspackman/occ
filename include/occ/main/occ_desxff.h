#pragma once
#include <CLI/App.hpp>
#include <occ/core/molecule.h>
#include <occ/desxff/derive.h>
#include <occ/desxff/evaluator.h>
#include <occ/main/crystal_relax.h>
#include <occ/qm/wavefunction.h>
#include <string>

namespace occ::crystal {
class Crystal;
}

namespace occ::main {

struct DesxffEvalConfig {
  std::string model_filename;
  std::string frames_filename; ///< extended XYZ, or a crystal (CIF)
  std::string output_filename; ///< empty: stdout
};

struct DesxffRelaxConfig {
  std::string model_filename;
  std::string frames_filename; ///< extended XYZ, or a crystal (CIF)
  /// relaxed structures: extended XYZ, or a CIF (from a CIF)
  std::string output_filename;
  CrystalRelaxOptions relax; ///< relax is implied
};

struct DesxffDeriveConfig {
  std::string geometry_filename; ///< .xyz (Angstrom) or a wavefunction
  std::string output_filename;   ///< model file; default <stem>_model0.json
  std::string name;              ///< template name; default the file stem
  int charge{0};                 ///< of a monomer given as geometry
  bool exact_integrals{false};
  occ::desxff::Model0Settings settings;
};

/// `occ desxff`: DES-XFF models (Donchev et al., arXiv 2611.41399).
///   occ desxff eval model.json frames.extxyz   per-term energies, CSV
///   occ desxff derive molecule.xyz              model0 from one monomer SCF
///   occ desxff relax model.json crystals.extxyz rigid molecules, free cell
/// (eval and relax also take a crystal as a CIF in place of the frames)
CLI::App *add_desxff_subcommand(CLI::App &app);
void run_desxff_eval(const DesxffEvalConfig &config);
void run_desxff_derive(const DesxffDeriveConfig &config);
void run_desxff_relax(const DesxffRelaxConfig &config);

/// The monomer wavefunction model0 is derived from: the driver's SCF (with
/// its default acceleration unless `exact_integrals`) at settings.method /
/// settings.basis, converged to a 1e-8 commutator (1e-7 with COSX, whose grid
/// noise stalls it near 3e-8; see derive_model0). Throws before the SCF
/// unless the molecule is closed-shell.
occ::qm::Wavefunction
model0_wavefunction(const occ::core::Molecule &molecule,
                    const occ::desxff::Model0Settings &settings,
                    bool exact_integrals = false);

struct DesxffLatticeSettings {
  /// one template per symmetry-unique molecule, in occ's atom order; empty
  /// derives model0 and writes it to `<basename>_desxff_model.json`
  std::string model_filename;
  CrystalRelaxOptions relax; ///< inactive: the static energy only
};

/// `occ elat -m desxff`: the DES-XFF lattice energy of a crystal of rigid
/// molecules, as the energy of the periodic cell, logged per molecule by
/// term. `unique` are the crystal's symmetry-unique molecules (with their
/// charges). With `relax` active, the relaxed energy too (under the space
/// group unless --no-symmetry), and the relaxed structure written to
/// `<basename>_relaxed.cif`.
void run_desxff_lattice_energy(const occ::crystal::Crystal &crystal,
                               const std::vector<occ::core::Molecule> &unique,
                               const DesxffLatticeSettings &settings,
                               const std::string &basename);

} // namespace occ::main
