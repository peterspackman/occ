#pragma once
#include <CLI/App.hpp>
#include <string>
#include <vector>

namespace occ::main {

struct ViewConfig {
  /// Molecules (xyz, ...) or crystals (cif, res/ins); every data block of a
  /// CIF is a frame of its own
  std::vector<std::string> structure_filenames{};
  bool once{false};
  std::string direction{};
  int cols{0};
  int rows{0};
  std::string style{"ball-and-stick"};
  std::string shading{"toon"};
  int cells{1};
  double line_width{2.0};
  bool blocks{false};
  bool ansi256{false};
  bool no_color{false};
};

CLI::App *add_view_subcommand(CLI::App &app);
void run_view_subcommand(const ViewConfig &);

} // namespace occ::main
