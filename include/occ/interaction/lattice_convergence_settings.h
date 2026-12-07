#pragma once
#include <occ/interaction/pair_energy.h>

namespace occ::interaction {

struct LatticeConvergenceSettings {
  double min_radius{3.8};       // angstroms
  double max_radius{30.0};      // angstroms
  double radius_increment{3.8}; // angstroms
  double energy_tolerance{1.0}; // kj/mol
  bool wolf_sum{false};
  bool crystal_field_polarization{false};
  bool write_all_pairs{false};
  std::string model_name{"ce-b3lyp"};
  std::string crystal_filename{""};
  std::string output_json_filename{""};
  bool spherical_basis{false};
  std::string charge_string;
  std::string multiplicity_string;
  std::string external_command{""};
  bool normalize_hydrogens{false};
  /// Keep converged pair energies in `<basename>_<model>_dimers/`, so a repeat
  /// run reuses them. Off keeps them in memory for this run only.
  bool cache_pair_energies{true};

  /// "desxff" model: the model file (one template per symmetry-unique
  /// molecule, in occ's atom order); empty derives model0.
  std::string desxff_model_filename{};

  // Elastic fitting options
  bool run_elastic_fitting{false};
  std::string elastic_output_file{"elastic_tensor.txt"};
};

} // namespace occ::interaction
