#include <filesystem>
#include <fmt/core.h>
#include <occ/core/log.h>
#include <occ/io/cifparser.h>
#include <occ/io/load_geometry.h>
#include <occ/io/shelxfile.h>
#include <occ/main/occ_view.h>
#include <occ/tui/terminal.h>
#include <occ/tui/viewer.h>
#include <stdexcept>

namespace occ::main {

namespace {

std::vector<occ::tui::Frame>
load_frames(const std::vector<std::string> &files) {
  std::vector<occ::tui::Frame> frames;
  for (const auto &filename : files) {
    const auto stem = std::filesystem::path(filename).stem().string();
    if (occ::io::CifParser::is_likely_cif_filename(filename) ||
        occ::io::ShelxFile::is_likely_shelx_filename(filename)) {
      occ::io::for_each_crystal_block(
          filename, [&](occ::io::CrystalBlock &&block) {
            if (!block.crystal) {
              occ::log::warn("skipping {}:{}: {}", stem, block.name,
                             block.error);
              return;
            }
            occ::tui::Frame f;
            f.title = block.name;
            f.source = filename;
            f.crystal = std::move(*block.crystal);
            frames.push_back(std::move(f));
          });
    } else {
      occ::tui::Frame f;
      f.title = stem;
      f.source = filename;
      f.molecule = occ::io::load_molecule(filename);
      frames.push_back(std::move(f));
    }
  }
  if (frames.empty())
    throw std::runtime_error("no structures to view");
  return frames;
}

std::optional<occ::tui::Shade> shade_for(const ViewConfig &config) {
  if (config.shading == "lit")
    return occ::tui::Shade::Lit;
  if (config.shading == "toon")
    return occ::tui::Shade::Toon;
  if (config.shading == "flat")
    return occ::tui::Shade::Flat;
  return std::nullopt; // the terminal decides
}

occ::tui::Terminal terminal_for(const ViewConfig &config) {
  using occ::tui::ColorDepth;
  if (config.no_color)
    return {ColorDepth::None, false};
  if (config.ansi256)
    return {ColorDepth::Ansi256, false};
  return occ::tui::Terminal::detect(!config.blocks);
}

} // namespace

CLI::App *add_view_subcommand(CLI::App &app) {
  CLI::App *view =
      app.add_subcommand("view", "view molecules and crystals in the terminal");
  auto config = std::make_shared<ViewConfig>();
  view->add_option("structures", config->structure_filenames,
                   "structure files: xyz for molecules, cif or res/ins for "
                   "crystals")
      ->required();
  view->add_flag("--once", config->once,
                 "render each structure to stdout and exit, instead of "
                 "running interactively");
  view->add_option("-d,--direction", config->direction,
                   "view direction: a, b, c, x, y, z, a*, [uvw] or (hkl)");
  view->add_option("--cols", config->cols,
                   "width in columns (default: the "
                   "terminal's)");
  view->add_option("--rows", config->rows,
                   "height in rows, for --once (default: the structure's "
                   "shape)");
  view->add_option("--style", config->style)
      ->check(CLI::IsMember({"ball-and-stick", "space-filling", "wireframe"}))
      ->capture_default_str();
  view->add_option("--shading", config->shading,
                   "toon (the default): flat bands and outlines; lit: smooth "
                   "light; flat: constant colour")
      ->check(CLI::IsMember({"auto", "lit", "toon", "flat"}))
      ->capture_default_str()
      ->capture_default_str();
  view->add_option("--cells", config->cells,
                   "unit cells along each axis, for a crystal")
      ->check(CLI::Range(1, 5))
      ->capture_default_str();
  view->add_option("--line-width", config->line_width,
                   "wireframe line width in half-block pixels ([ and ] adjust "
                   "it)")
      ->check(CLI::Range(0.5, 8.0))
      ->capture_default_str();
  view->add_flag("--blocks", config->blocks,
                 "draw with half blocks, not inline images");
  view->add_flag("--256", config->ansi256, "force 256-colour output");
  view->add_flag("--no-color", config->no_color, "disable colour");
  view->callback([config]() { run_view_subcommand(*config); });
  return view;
}

void run_view_subcommand(const ViewConfig &config) {
  if (!config.direction.empty())
    occ::tui::parse_direction(config.direction); // fail before loading
  auto frames = load_frames(config.structure_filenames);
  const auto terminal = terminal_for(config);
  const auto style =
      config.style == "space-filling" ? occ::tui::Style::SpaceFilling
      : config.style == "wireframe"   ? occ::tui::Style::Wireframe
                                      : occ::tui::Style::BallAndStick;
  if (config.once || !occ::tui::terminal::interactive()) {
    occ::tui::RenderOptions o;
    o.cols = config.cols > 0
                 ? config.cols
                 : std::min(occ::tui::terminal::size(82, 24).first - 2, 100);
    o.rows = config.rows;
    if (!config.direction.empty())
      o.direction = config.direction;
    o.style = style;
    o.shade = shade_for(config);
    o.cells = config.cells;
    o.line_width = config.line_width;
    o.terminal = terminal;
    for (const auto &f : frames) {
      if (frames.size() > 1)
        fmt::print("{}  ({})\n", f.title, f.source);
      fmt::print("{}\n", occ::tui::render_frame(f, o));
    }
    return;
  }
  occ::tui::ViewerOptions o;
  o.style = style;
  o.shade = shade_for(config);
  o.cells = config.cells;
  o.line_width = config.line_width;
  if (!config.direction.empty())
    o.direction = config.direction;
  o.terminal = terminal;
  occ::tui::run_viewer(std::move(frames), o);
}

} // namespace occ::main
