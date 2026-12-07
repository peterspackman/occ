#pragma once
/// Rigid-molecule crystal relaxation with the DMA force field, as the
/// language bindings have always offered it: a thin front end to
/// occ::mults::CrystalCalculator and occ::crystal::relax_crystal (the
/// optimiser `occ elat -m dma --relax` uses), which hold all the logic.
#include <occ/crystal/crystal_relax.h>
#include <occ/mults/crystal_calculator.h>
#include <string>
#include <vector>

namespace occ::mults {

enum class OptimizationMethod {
  MSTMIN,      ///< DMACRYS-style quasi-Newton line search
  LBFGS,       ///< L-BFGS line search
  TrustRegion, ///< relax_crystal's trust-region BFGS (the default of elat)
  /// the same (the name of the old gradient-only trust region, kept for
  /// the bindings)
  TrustRegionBFGS,
};

/// A line-search minimiser over relax_crystal's scaled coordinates, for
/// CrystalRelaxSettings::minimizer: it stops when every gradient component
/// is within the tolerance it is given (the trust region's test).
/// TrustRegion gives an empty function (relax_crystal's own optimiser).
std::function<std::pair<Vec, bool>(
    const occ::crystal::CrystalRelaxSettings::Objective &, const Vec &, double,
    int)>
line_search_minimizer(OptimizationMethod method);

struct CrystalOptimizerSettings {
  OptimizationMethod method{OptimizationMethod::TrustRegion};
  /// every scaled gradient component below this, kJ/mol/Angstrom per cell
  /// (as `occ elat --gtol`)
  double gradient_tolerance{0.01};
  double energy_tolerance{0.0}; ///< unused: convergence is on the gradient
  int max_iterations{500};      ///< energy evaluations
  double neighbor_radius{20.0}; ///< Angstrom
  ForceFieldType force_field{ForceFieldType::BuckinghamDE};
  bool optimize_cell{false};
  /// false: P1, every molecule free
  bool use_symmetry{true};
  bool use_ewald{true};
  int max_interaction_order{4};
  double external_pressure_gpa{0.0};
  /// Angstrom (CrystalEnergy::set_pair_switch): smooth cutoffs, so the
  /// relaxation converges; 0 for DMACRYS's hard ones
  double switch_width{1.0};
  double neighbor_skin{2.0};
};

struct CrystalOptimizerResult {
  /// kJ/mol per molecule
  double final_energy{0.0};
  double electrostatic_energy{0.0};
  double repulsion_dispersion_energy{0.0};
  double pressure_volume_energy{0.0}; ///< pV, kJ/mol per molecule
  double initial_energy{0.0};
  int iterations{0};           ///< accepted steps
  int function_evaluations{0}; ///< energy evaluations
  bool converged{false};
  std::string termination_reason;
  std::vector<MoleculeState> final_states; ///< every molecule in the cell
  occ::crystal::CrystalRelaxResult relaxation; ///< the optimiser's own
};

class CrystalOptimizer {
public:
  /// The setup's settings are overridden by `settings` where they overlap
  /// (cutoff, Ewald, interaction order, force field).
  CrystalOptimizer(CrystalEnergySetup setup,
                   const CrystalOptimizerSettings &settings = {});

  CrystalOptimizerResult optimize();

  /// Every molecule's state: initially, and after optimize().
  const std::vector<MoleculeState> &states() const { return m_states; }
  const std::vector<MoleculeState> &initial_states() const {
    return m_initial_states;
  }
  CrystalEnergy &energy_calculator() { return m_calculator.energy(); }
  const CrystalEnergy &energy_calculator() const {
    return m_calculator.energy();
  }
  CrystalCalculator &calculator() { return m_calculator; }
  const CrystalOptimizerSettings &settings() const { return m_settings; }
  /// The relaxation's free coordinates (symmetry-reduced unless
  /// use_symmetry is false).
  int num_parameters() const;

private:
  static CrystalEnergySetup apply(CrystalEnergySetup setup,
                                  const CrystalOptimizerSettings &settings);
  CrystalOptimizerSettings m_settings;
  CrystalCalculator m_calculator;
  occ::crystal::PeriodicStructure m_structure;
  std::vector<MoleculeState> m_states, m_initial_states;
};

} // namespace occ::mults
