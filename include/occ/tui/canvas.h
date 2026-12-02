#pragma once
#include <array>
#include <occ/core/linear_algebra.h>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// Drawing in a terminal: a character grid with colours, an RGB pixel plane
/// shown two pixels per character cell (or as an inline image), and a
/// z-buffered software rasteriser for spheres and cylinders.
///
/// After chmpy's terminal viewer.
namespace occ::tui {

/// An RGB colour, components 0-255.
using Color = Eigen::Vector3d;

enum class ColorDepth { None, Ansi256, TrueColor };

/// A character grid where each cell has a glyph (one UTF-8 character) and
/// optional foreground and background colours.
class Canvas {
public:
  Canvas(int rows, int cols);

  int rows() const { return m_rows; }
  int cols() const { return m_cols; }

  void put(int r, int c, std::string_view glyph,
           const std::optional<Color> &fg = std::nullopt,
           const std::optional<Color> &bg = std::nullopt);
  /// Write UTF-8 text from (r, c), one cell per character.
  void text(int r, int c, std::string_view s,
            const std::optional<Color> &fg = std::nullopt,
            const std::optional<Color> &bg = std::nullopt);
  const std::string &glyph(int r, int c) const;

  /// Blank a rectangle to a background colour (clipped to the grid).
  void fill(int r, int c, int rows, int cols, const Color &bg);
  /// Copy another canvas in with its top left at (r, c), clipped.
  void blit(const Canvas &other, int r, int c);

  /// The grid as text, with escape sequences for `colors`.
  std::string render(ColorDepth colors = ColorDepth::TrueColor) const;
  /// One row of it.
  std::string render_row(int r,
                         ColorDepth colors = ColorDepth::TrueColor) const;

private:
  struct Cell {
    std::string glyph{" "};
    std::array<short, 3> fg{-1, -1, -1}, bg{-1, -1, -1};
  };
  int m_rows, m_cols;
  std::vector<Cell> m_cells;
};

/// An RGB image with a coverage mask, shown two rows per text line.
class Pixels {
public:
  Pixels(int height, int width);

  int height() const { return m_height; }
  int width() const { return m_width; }
  Color &rgb(int r, int c) { return m_rgb[r * m_width + c]; }
  const Color &rgb(int r, int c) const { return m_rgb[r * m_width + c]; }
  bool covered(int r, int c) const { return m_alpha[r * m_width + c]; }
  void set(int r, int c, const Color &color) {
    m_rgb[r * m_width + c] = color;
    m_alpha[r * m_width + c] = 1;
  }

  /// Half blocks: the upper pixel in the foreground, the lower in the
  /// background, so the pixels come out square.
  Canvas to_canvas() const;

private:
  int m_height, m_width;
  std::vector<Color> m_rgb;
  std::vector<unsigned char> m_alpha;
};

/// Pixels as shaded characters, for output that carries no colour: half
/// blocks say nothing without it. Vertical pairs are averaged, keeping the
/// aspect ratio of every other mode.
std::string ascii_art(const Pixels &pixels);

/// A depth buffer for the rasteriser, +z toward the viewer.
struct ZBuffer {
  ZBuffer(int height, int width);
  int width;
  std::vector<double> z;
  double &at(int r, int c) { return z[r * width + c]; }
  double at(int r, int c) const { return z[r * width + c]; }
};

/// How surfaces are shaded.
enum class Shade {
  Lit,  ///< diffuse and specular light: for real images
  Toon, ///< a few flat bands and dark outlines: crisp at terminal resolution
  Flat, ///< constant colour with a darkened rim
};

struct Shading {
  double ambient{0.30};
  double specular{0.45};
  double shininess{18.0};
  Shade shade{Shade::Lit};
  /// (near, far) depths for aerial perspective, or none.
  std::optional<std::pair<double, double>> depth_cue;
  /// What distant surfaces fade toward (the terminal background), or toward
  /// black when unknown.
  std::optional<Color> fade_to;
};

/// The screen mapping: `scale` pixels per world unit, and the world point at
/// pixel (0, 0), screen y increasing downward.
struct Projection {
  double scale{1.0};
  double x0{0.0}, y0{0.0};
};

/// Shaded spheres, z-buffered. Centres are 3 x N in view space.
void draw_spheres(Pixels &px, ZBuffer &zbuffer, const Mat3N &centers,
                  const Vec &radii, const std::vector<Color> &colors,
                  const Projection &projection, const Shading &shading);

/// Shaded cylinders by exact ray intersection, z-buffered: a bond reads as a
/// rod, not a string of beads. Each half takes its end's colour.
void draw_cylinders(Pixels &px, ZBuffer &zbuffer, const Mat3N &starts,
                    const Mat3N &ends, const Vec &radii,
                    const std::vector<Color> &colors0,
                    const std::vector<Color> &colors1,
                    const Projection &projection, const Shading &shading);

/// A solid line from a to b (view space), `width` pixels wide, each half in
/// its end's colour, z-buffered like any surface.
void draw_segment(Pixels &px, ZBuffer &zbuffer, const Vec3 &a, const Vec3 &b,
                  const Color &color_a, const Color &color_b,
                  const Projection &projection, int width,
                  const Shading &shading);

/// A hairline from a to b (view space), composited where it is in front of
/// what is drawn.
void draw_line(Pixels &px, const ZBuffer &zbuffer, const Vec3 &a, const Vec3 &b,
               const Projection &projection, const Color &color,
               double alpha = 0.45);

/// What the attached terminal can do.
struct Terminal {
  ColorDepth colors{ColorDepth::TrueColor};
  /// The Kitty graphics protocol (kitty, ghostty, wezterm).
  bool graphics{false};

  /// From the environment, not by querying the terminal (a query needs raw
  /// mode and a timeout, which misbehaves when output is piped).
  static Terminal detect(bool allow_graphics = true);
};

/// Nearest xterm-256 index.
int to_256(const Color &rgb);

struct KittyOptions {
  /// Image id: transmitting under an id replaces that image, so a viewer can
  /// alternate two ids and never show an empty frame. 0: none.
  unsigned id{0};
  /// Leave the cursor where it was, so the image cannot scroll the screen.
  bool keep_cursor{false};
  /// Send the pixels through a temporary file rather than inline: far less
  /// through the terminal, for a terminal on this machine.
  bool via_file{false};
};

/// The image as a Kitty graphics protocol escape sequence, `cols` cells
/// wide; uncovered pixels transparent unless `background` is given.
std::string kitty_image(const Pixels &pixels, int cols,
                        const std::optional<Color> &background = std::nullopt,
                        const KittyOptions &options = {});

/// Whether images can go through a temporary file: the terminal must be on
/// this machine (not over ssh). OCC_KITTY_TRANSFER=inline or =file forces it.
bool kitty_file_transfer();

/// The image in the best form the terminal supports.
std::string display(const Pixels &pixels, const Terminal &terminal, int cols);

/// Chrome colours that read against the terminal's background.
struct Theme {
  std::optional<Color> background; ///< unknown when the terminal did not say
  Color text, dim, accent, edge, warn;
  Color bar;       ///< header and footer background
  Color select;    ///< the selected row of a list
  Color good, bad; ///< matched and unmatched, in comparisons
  Color fill() const { return background.value_or(Color(13, 17, 23)); }
};

Theme theme_for(const std::optional<Color> &background = std::nullopt);

/// Pixels per column when the terminal shows real images: render larger and
/// let it scale down.
constexpr int graphics_oversample = 8;

} // namespace occ::tui
