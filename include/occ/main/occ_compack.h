#pragma once
#include <CLI/App.hpp>
#include <string>
#include <vector>

namespace occ::main {

struct CompackConfig {
  /// Crystal structure files (cif, res/ins); every data block of a CIF is a
  /// structure of its own
  std::vector<std::string> structure_filenames{};
  std::string method{"compack"};
  int neighbours{15};
  /// Rigid and overlay: per-molecule RMSD (Angstrom) within which a neighbour
  /// matches
  double tolerance{1.0};
  /// Compack: relative tolerance on intermolecular distances
  double distance_tolerance{0.2};
  double max_rmsd{0.0};
  double radius{14.0};
  bool all_atoms{false};
  /// auto: allowed when either crystal has an improper symmetry operation
  std::string inversion{"auto"};
  bool matrix{false};
  /// Browse the comparisons in the terminal viewer
  bool view{false};
  /// In the viewer, half blocks rather than inline images
  bool blocks{false};
  std::string style{"ball-and-stick"};
  double line_width{2.0};
  std::string json_filename{};
};

CLI::App *add_compack_subcommand(CLI::App &app);
void run_compack_subcommand(CompackConfig const &);

} // namespace occ::main
