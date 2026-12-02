#pragma once
#include <functional>
#include <occ/core/molecule.h>
#include <occ/crystal/crystal.h>
#include <occ/tui/scene.h>
#include <optional>
#include <string>
#include <vector>

/// The interactive terminal viewer: step through frames, turn them, look
/// along lattice directions, and (for crystals) see the powder pattern.
namespace occ::tui {

/// One thing to look at.
struct Frame {
  std::string title;  ///< what the file calls it (a CIF data block)
  std::string label;  ///< what tells it from its neighbours, if anything
  std::string source; ///< where it came from
  std::optional<crystal::Crystal> crystal;
  std::optional<core::Molecule> molecule;
  /// A ready-made scene, drawn as it is in place of the structure's own.
  std::optional<Scene> scene;
  /// Or one made for each style, so the style key works on it too.
  std::function<Scene(Style)> make_scene;
  bool has_scene() const { return scene.has_value() || bool(make_scene); }
  /// A line of extra detail under the title (e.g. a comparison's result).
  std::string detail;
  /// A few characters beside the title in the frame list.
  std::string summary;
  /// What the colours of a ready-made scene mean.
  std::vector<std::pair<std::string, Color>> legend;
};

struct ViewerOptions {
  Style style{Style::BallAndStick};
  /// Toon unless set.
  std::optional<Shade> shade;
  double line_width{2.0}; ///< wireframe lines, in half-block pixels
  int cells{1};
  std::optional<std::string> direction;
  std::optional<Terminal> terminal; ///< detected when unset
};

/// Run the viewer over `frames` until the user quits. Returns 0.
/// \throws std::runtime_error without an interactive terminal.
int run_viewer(std::vector<Frame> frames, const ViewerOptions &options = {});

/// The frame as a string to print: what the viewer shows, without it.
std::string render_frame(const Frame &frame, const RenderOptions &options);

/// A powder pattern of the crystal as a stick plot on a character grid.
Canvas powder_plot(const crystal::Crystal &crystal, int cols, int height,
                   const Theme &theme);

} // namespace occ::tui
