#pragma once
#include <occ/core/molecule.h>
#include <occ/crystal/crystal.h>
#include <occ/tui/canvas.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/// What a terminal view draws: spheres, rods and lines around a pivot,
/// decoupled from chemistry, and the builders that make one from a molecule
/// or a crystal.
namespace occ::tui {

enum class Style {
  BallAndStick,
  SpaceFilling,
  /// Bonds as lines, each half in its atom's colour; unbonded atoms as dots.
  Wireframe,
};

struct Bond {
  Vec3 a, b;
  Color color_a, color_b;
  double radius;     ///< 0: a line, not a rod
  double width{1.0}; ///< a line's width relative to the scene's
};

struct Arrow {
  Vec3 start, end;
  Color color;
};

struct Scene {
  Mat3N centers;
  Vec radii;
  std::vector<Color> colors;
  std::vector<Bond> bonds;
  std::vector<std::pair<Vec3, Vec3>> edges; ///< hairlines (cell edges)
  std::vector<Arrow> axes;                  ///< cell vectors
  Vec3 origin{Vec3::Zero()};                ///< the rotation pivot

  /// (shaft, head) radii for the cell vectors.
  std::pair<double, double> arrow_size() const;
  /// Half-width and half-height about the pivot needed for this view.
  std::pair<double, double> view_extent(const Mat3 &rotation,
                                        double margin = 1.04) const;
  /// Add another scene's atoms, bonds, edges and arrows.
  void append(const Scene &other);
};

/// Jmol's CPK colour for an element.
Color element_color(int atomic_number);

/// Rotation from yaw (about screen y), pitch (about screen x) and roll.
Mat3 rotation_matrix(double yaw, double pitch, double roll = 0.0);

/// Bonds by occ's covalent criterion.
std::vector<std::pair<int, int>> guess_bonds(const IVec &atomic_numbers,
                                             const Mat3N &positions);

/// Atoms and (ball and stick) bonds at the given positions.
Scene atoms_scene(const IVec &atomic_numbers, const Mat3N &positions,
                  Style style = Style::BallAndStick);

/// A molecule in its principal axis frame, the longest dimension across the
/// screen.
Scene molecule_scene(const core::Molecule &molecule,
                     Style style = Style::BallAndStick);

/// A block of cells x cells x cells unit cells, with each cell outlined and
/// the cell vectors drawn. A molecular crystal is drawn as whole molecules;
/// a framework (bonding that runs through the lattice) as the atoms of the
/// block.
Scene crystal_scene(const crystal::Crystal &crystal, int cells = 1,
                    Style style = Style::BallAndStick);

/// Whether covalent bonding runs through the lattice: a framework, chain or
/// layer rather than finite molecules.
bool bonding_percolates(const crystal::Crystal &crystal);

struct RenderSettings {
  Mat3 rotation{Mat3::Identity()};
  int width{88}, height{88}; ///< pixels
  double zoom{1.0};
  /// Framing half extents; by default a tight fit for this view.
  std::optional<std::pair<double, double>> extent;
  Theme theme{theme_for()};
  Shade shade{Shade::Toon};
  /// Image pixels per half-block pixel: 1 for half blocks, more for a real
  /// image. Outlines and lines keep their look across both.
  int oversample{1};
  /// Line thickness (wireframe), in half-block pixels.
  double line_width{2.0};
  bool depth_cue{true};
};

Pixels render_scene(const Scene &scene, const RenderSettings &settings);

/// A view direction: a [uvw] zone axis, an (hkl) plane normal, or a
/// Cartesian axis.
struct Direction {
  enum class Kind { Uvw, Hkl, Cartesian };
  IVec3 indices{0, 0, 1};
  Kind kind{Kind::Uvw};
};

/// Parse "[uvw]", "(hkl)", bare digits ("1-10" is [1,-1,0]; spaced or comma
/// separated for multi-digit indices), a/b/c, a*/b*/c* or x/y/z.
/// \throws std::invalid_argument when it cannot.
Direction parse_direction(const std::string &text);
std::string format_direction(const Direction &direction);

/// Rotation putting `direction` out of the screen; `up` fixes the roll.
Mat3 look_along(const Vec3 &direction,
                const std::optional<Vec3> &up = std::nullopt);

/// Rotation looking along a direction, resolved against the lattice when a
/// crystal is given; the roll is fixed by the cell vector closest to
/// perpendicular to the view, as it would be drawn on paper.
Mat3 view_rotation(const Direction &direction,
                   const crystal::Crystal *crystal = nullptr);

struct RenderOptions {
  int cols{80};
  int rows{0}; ///< 0: from the shape of the structure in this view
  std::optional<std::string> direction;
  Style style{Style::BallAndStick};
  /// Toon unless set.
  std::optional<Shade> shade;
  double line_width{2.0}; ///< wireframe lines, in half-block pixels
  int cells{1};
  std::optional<Terminal> terminal; ///< detected when unset
};

/// The default shading: toon, which reads best at terminal resolution and
/// keeps the same look in real images.
Shade default_shade(const Terminal &terminal);

/// A structure rendered to a string ready to print, with no terminal state
/// touched: for scripts and logs as much as terminals.
std::string render(const crystal::Crystal &crystal,
                   const RenderOptions &options = {});
std::string render(const core::Molecule &molecule,
                   const RenderOptions &options = {});

} // namespace occ::tui
