#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fmt/core.h>
#include <limits>
#include <numeric>
#include <occ/tui/canvas.h>

#if !defined(_WIN32) && !defined(_WIN64)
#include <unistd.h>
#endif

namespace occ::tui {

namespace {

constexpr const char *upper_half = "▀";
constexpr const char *lower_half = "▄";
constexpr const char *reset = "\x1b[0m";
constexpr const char *default_bg = "\x1b[49m";

std::array<short, 3> to_cell(const Color &c) {
  std::array<short, 3> out;
  for (int i = 0; i < 3; i++)
    out[i] = static_cast<short>(std::clamp(std::lround(c(i)), 0L, 255L));
  return out;
}

Color from_cell(const std::array<short, 3> &c) {
  return Color(c[0], c[1], c[2]);
}

double luminance(const Color &c) {
  return 0.299 * c(0) + 0.587 * c(1) + 0.114 * c(2);
}

// Each UTF-8 character of s, as its own string.
std::vector<std::string_view> characters(std::string_view s) {
  std::vector<std::string_view> out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = s[i];
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    out.push_back(s.substr(i, n));
    i += n;
  }
  return out;
}

// light from the upper left, a little toward the viewer
const Vec3 light = Vec3(-0.45, 0.55, 0.70).normalized();
const Vec3 half_vector = (light + Vec3(0, 0, 1)).normalized();

Color shade(const Vec3 &normal, const Color &base, double z, const Shading &s) {
  Color rgb;
  if (s.shade == Shade::Toon) {
    // three flat bands of light, so shapes read without gradients that
    // half blocks cannot resolve
    const double lambert = normal.dot(light);
    const double band = lambert > 0.55 ? 1.0 : lambert > 0.1 ? 0.8 : 0.62;
    rgb = base * band;
  } else if (s.shade == Shade::Flat) {
    // a darkened rim where the surface turns away keeps touching atoms apart
    const double rim = std::clamp((normal.z() - 0.15) / 0.35, 0.0, 1.0);
    rgb = base * (0.55 + 0.45 * rim);
  } else {
    const double lambert = std::clamp(normal.dot(light), 0.0, 1.0);
    const double spec =
        std::pow(std::clamp(normal.dot(half_vector), 0.0, 1.0), s.shininess);
    // a damped highlight on bright colours (white hydrogen) keeps their
    // shading instead of clipping to a flat blob
    const double strength = s.specular * (1.0 - 0.75 * luminance(base) / 255.0);
    rgb = base * (s.ambient + (1 - s.ambient) * lambert) +
          Color::Constant(255 * strength * spec);
  }
  if (s.depth_cue) {
    const auto [near, far] = *s.depth_cue;
    double f = std::clamp((z - far) / std::max(near - far, 1e-9), 0.0, 1.0);
    f = 0.35 + 0.65 * f;
    // aerial perspective: distant surfaces recede toward the background
    rgb = s.fade_to ? Color(rgb * f + *s.fade_to * (1 - f)) : Color(rgb * f);
  }
  return rgb.cwiseMax(0.0).cwiseMin(255.0);
}

std::string base64(const unsigned char *data, size_t n) {
  static const char *table =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(4 * ((n + 2) / 3));
  for (size_t i = 0; i < n; i += 3) {
    const unsigned v = (data[i] << 16) | (i + 1 < n ? data[i + 1] << 8 : 0) |
                       (i + 2 < n ? data[i + 2] : 0);
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += i + 1 < n ? table[(v >> 6) & 63] : '=';
    out += i + 2 < n ? table[v & 63] : '=';
  }
  return out;
}

bool env_set(const char *name) {
  const char *v = std::getenv(name);
  return v && *v;
}

std::string env(const char *name) {
  const char *v = std::getenv(name);
  return v ? std::string(v) : std::string();
}

} // namespace

// --- Canvas -----------------------------------------------------------------

Canvas::Canvas(int rows, int cols)
    : m_rows(rows), m_cols(cols), m_cells(rows * cols) {}

void Canvas::put(int r, int c, std::string_view glyph,
                 const std::optional<Color> &fg,
                 const std::optional<Color> &bg) {
  if (r < 0 || r >= m_rows || c < 0 || c >= m_cols)
    return;
  auto &cell = m_cells[r * m_cols + c];
  cell.glyph = glyph;
  if (fg)
    cell.fg = to_cell(*fg);
  if (bg)
    cell.bg = to_cell(*bg);
}

void Canvas::text(int r, int c, std::string_view s,
                  const std::optional<Color> &fg,
                  const std::optional<Color> &bg) {
  for (const auto ch : characters(s))
    put(r, c++, ch, fg, bg);
}

const std::string &Canvas::glyph(int r, int c) const {
  return m_cells[r * m_cols + c].glyph;
}

void Canvas::fill(int r, int c, int rows, int cols, const Color &bg) {
  for (int i = std::max(r, 0); i < std::min(r + rows, m_rows); i++)
    for (int j = std::max(c, 0); j < std::min(c + cols, m_cols); j++) {
      auto &cell = m_cells[i * m_cols + j];
      cell.glyph = " ";
      cell.fg = {-1, -1, -1};
      cell.bg = to_cell(bg);
    }
}

void Canvas::blit(const Canvas &other, int r, int c) {
  for (int i = 0; i < other.m_rows; i++)
    for (int j = 0; j < other.m_cols; j++) {
      const int rr = r + i, cc = c + j;
      if (rr < 0 || rr >= m_rows || cc < 0 || cc >= m_cols)
        continue;
      m_cells[rr * m_cols + cc] = other.m_cells[i * other.m_cols + j];
    }
}

std::string Canvas::render_row(int r, ColorDepth colors) const {
  std::string out;
  if (colors == ColorDepth::None) {
    for (int c = 0; c < m_cols; c++)
      out += m_cells[r * m_cols + c].glyph;
    out.erase(out.find_last_not_of(' ') + 1);
    return out;
  }
  const bool wide = colors == ColorDepth::TrueColor;
  auto fg_code = [&](const std::array<short, 3> &c) {
    return wide ? fmt::format("\x1b[38;2;{};{};{}m", c[0], c[1], c[2])
                : fmt::format("\x1b[38;5;{}m", to_256(from_cell(c)));
  };
  auto bg_code = [&](const std::array<short, 3> &c) {
    return wide ? fmt::format("\x1b[48;2;{};{};{}m", c[0], c[1], c[2])
                : fmt::format("\x1b[48;5;{}m", to_256(from_cell(c)));
  };
  std::optional<std::array<short, 3>> fg, bg;
  for (int c = 0; c < m_cols; c++) {
    const auto &cell = m_cells[r * m_cols + c];
    const auto f = cell.fg[0] < 0
                       ? std::nullopt
                       : std::optional<std::array<short, 3>>(cell.fg);
    const auto b = cell.bg[0] < 0
                       ? std::nullopt
                       : std::optional<std::array<short, 3>>(cell.bg);
    if (f != fg) {
      out += f ? fg_code(*f) : std::string(reset);
      if (!f)
        bg.reset(); // the reset cleared the background too
      fg = f;
    }
    if (b != bg) {
      out += b ? bg_code(*b) : std::string(default_bg);
      bg = b;
    }
    out += cell.glyph;
  }
  out += reset;
  return out;
}

std::string Canvas::render(ColorDepth colors) const {
  std::string out;
  for (int r = 0; r < m_rows; r++) {
    if (r > 0)
      out += '\n';
    out += render_row(r, colors);
  }
  return out;
}

// --- Pixels -----------------------------------------------------------------

Pixels::Pixels(int height, int width)
    : m_height(height), m_width(width), m_rgb(height * width, Color::Zero()),
      m_alpha(height * width, 0) {}

Canvas Pixels::to_canvas() const {
  Canvas canvas((m_height + 1) / 2, m_width);
  for (int r = 0; r < canvas.rows(); r++)
    for (int c = 0; c < m_width; c++) {
      const int top = 2 * r, bottom = 2 * r + 1;
      const bool t = covered(top, c);
      const bool b = bottom < m_height && covered(bottom, c);
      if (t && b)
        canvas.put(r, c, upper_half, rgb(top, c), rgb(bottom, c));
      else if (t)
        canvas.put(r, c, upper_half, rgb(top, c));
      else if (b)
        canvas.put(r, c, lower_half, rgb(bottom, c));
    }
  return canvas;
}

std::string ascii_art(const Pixels &px) {
  static const std::string ramp = " .:-=+*#%@";
  const int rows = (px.height() + 1) / 2;
  std::vector<double> lum(rows * px.width(), 0.0);
  std::vector<char> covered(rows * px.width(), 0);
  double top = 0.0;
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < px.width(); c++) {
      double sum = 0.0;
      bool any = false;
      for (int k = 0; k < 2; k++) {
        const int pr = 2 * r + k;
        if (pr < px.height() && px.covered(pr, c)) {
          sum += luminance(px.rgb(pr, c));
          any = true;
        }
      }
      lum[r * px.width() + c] = sum / 2;
      covered[r * px.width() + c] = any;
      if (any)
        top = std::max(top, sum / 2);
    }
  top = top > 0 ? top : 1.0;
  std::string out;
  for (int r = 0; r < rows; r++) {
    std::string line;
    for (int c = 0; c < px.width(); c++) {
      const int i = r * px.width() + c;
      int index = 0;
      if (covered[i]) {
        index = static_cast<int>(std::lround(
            std::clamp(lum[i] / top, 0.0, 1.0) * (ramp.size() - 1)));
        // a dark atom is never indistinguishable from empty space
        index = std::max(index, 1);
      }
      line += ramp[index];
    }
    line.erase(line.find_last_not_of(' ') + 1);
    out += line;
    if (r + 1 < rows)
      out += '\n';
  }
  return out;
}

// --- rasterisation -----------------------------------------------------------

ZBuffer::ZBuffer(int height, int w)
    : width(w), z(height * w, -std::numeric_limits<double>::infinity()) {}

void draw_spheres(Pixels &px, ZBuffer &zbuffer, const Mat3N &centers,
                  const Vec &radii, const std::vector<Color> &colors,
                  const Projection &proj, const Shading &shading) {
  const int h = px.height(), w = px.width();
  // nearest first, so the depth test rejects occluded pixels early
  std::vector<int> order(centers.cols());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return centers(2, a) + radii(a) > centers(2, b) + radii(b);
  });
  for (int k : order) {
    const double pr = radii(k) * proj.scale;
    if (!(pr > 0))
      continue;
    const double cx = (centers(0, k) - proj.x0) * proj.scale;
    const double cy = (proj.y0 - centers(1, k)) * proj.scale;
    const int c0 = std::clamp(static_cast<int>(std::floor(cx - pr)), 0, w);
    const int c1 = std::clamp(static_cast<int>(std::ceil(cx + pr)) + 1, 0, w);
    const int r0 = std::clamp(static_cast<int>(std::floor(cy - pr)), 0, h);
    const int r1 = std::clamp(static_cast<int>(std::ceil(cy + pr)) + 1, 0, h);
    for (int r = r0; r < r1; r++)
      for (int c = c0; c < c1; c++) {
        // unit-sphere coordinates of this pixel
        const double dx = (c + 0.5 - cx) / pr;
        const double dy = (cy - r - 0.5) / pr;
        const double d2 = dx * dx + dy * dy;
        if (d2 > 1.0)
          continue;
        const double dz = std::sqrt(1.0 - d2);
        const double z = centers(2, k) + dz * radii(k);
        if (z <= zbuffer.at(r, c))
          continue;
        zbuffer.at(r, c) = z;
        px.set(r, c, shade(Vec3(dx, dy, dz), colors[k], z, shading));
      }
  }
}

void draw_cylinders(Pixels &px, ZBuffer &zbuffer, const Mat3N &starts,
                    const Mat3N &ends, const Vec &radii,
                    const std::vector<Color> &colors0,
                    const std::vector<Color> &colors1, const Projection &proj,
                    const Shading &shading) {
  const int h = px.height(), w = px.width();
  std::vector<int> order(starts.cols());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return std::max(starts(2, a), ends(2, a)) + radii(a) >
           std::max(starts(2, b), ends(2, b)) + radii(b);
  });
  for (int k : order) {
    const Vec3 s0 = starts.col(k);
    const Vec3 axis = ends.col(k) - s0;
    const double dd = axis.squaredNorm();
    if (dd < 1e-12)
      continue;
    // the ray runs along +z: an axis parallel to it is a disc, which the end
    // atoms cover anyway
    const double denom = 1.0 - axis.z() * axis.z() / dd;
    if (denom <= 1e-6)
      continue;
    const double rad = radii(k);
    const double pr = rad * proj.scale;
    const double sx = (s0.x() - proj.x0) * proj.scale;
    const double sy = (proj.y0 - s0.y()) * proj.scale;
    const double ex = (ends(0, k) - proj.x0) * proj.scale;
    const double ey = (proj.y0 - ends(1, k)) * proj.scale;
    const int c0 =
        std::clamp(static_cast<int>(std::floor(std::min(sx, ex) - pr)), 0, w);
    const int c1 = std::clamp(
        static_cast<int>(std::ceil(std::max(sx, ex) + pr)) + 1, 0, w);
    const int r0 =
        std::clamp(static_cast<int>(std::floor(std::min(sy, ey) - pr)), 0, h);
    const int r1 = std::clamp(
        static_cast<int>(std::ceil(std::max(sy, ey) + pr)) + 1, 0, h);
    for (int r = r0; r < r1; r++)
      for (int c = c0; c < c1; c++) {
        // from the cylinder start to this pixel's ray origin (z = 0)
        const Vec3 wv(proj.x0 + (c + 0.5) / proj.scale - s0.x(),
                      proj.y0 - (r + 0.5) / proj.scale - s0.y(), -s0.z());
        const double wa = wv.dot(axis);
        const double qb = 2.0 * (wv.z() - axis.z() * wa / dd);
        const double qc = wv.squaredNorm() - wa * wa / dd - rad * rad;
        const double disc = qb * qb - 4.0 * denom * qc;
        if (disc < 0)
          continue;
        const double s = (-qb + std::sqrt(disc)) / (2.0 * denom);
        const double t = (wa + s * axis.z()) / dd;
        if (t < 0.0 || t > 1.0 || s <= zbuffer.at(r, c))
          continue;
        Vec3 n(wv.x() - t * axis.x(), wv.y() - t * axis.y(),
               wv.z() + s - t * axis.z());
        const double len = n.norm();
        if (len > 0)
          n /= len;
        zbuffer.at(r, c) = s;
        px.set(r, c, shade(n, t < 0.5 ? colors0[k] : colors1[k], s, shading));
      }
  }
}

void draw_segment(Pixels &px, ZBuffer &zbuffer, const Vec3 &a, const Vec3 &b,
                  const Color &color_a, const Color &color_b,
                  const Projection &proj, int width, const Shading &shading) {
  const int h = px.height(), w = px.width();
  const double x0 = (a.x() - proj.x0) * proj.scale;
  const double y0 = (proj.y0 - a.y()) * proj.scale;
  const double x1 = (b.x() - proj.x0) * proj.scale;
  const double y1 = (proj.y0 - b.y()) * proj.scale;
  const int samples =
      2 *
      (static_cast<int>(std::max(std::abs(x1 - x0), std::abs(y1 - y0))) + 1);
  // a line has no surface to light: only depth cueing applies
  Shading flat = shading;
  flat.shade = Shade::Lit;
  flat.ambient = 1.0;
  flat.specular = 0.0;
  const int lo = -(width - 1) / 2, hi = width / 2;
  for (int i = 0; i < samples; i++) {
    const double t = samples > 1 ? double(i) / (samples - 1) : 0.0;
    const int c = static_cast<int>(std::lround(x0 + t * (x1 - x0)));
    const int r = static_cast<int>(std::lround(y0 + t * (y1 - y0)));
    const double z = a.z() + t * (b.z() - a.z());
    const Color colour =
        shade(Vec3(0, 0, 1), t < 0.5 ? color_a : color_b, z, flat);
    for (int dr = lo; dr <= hi; dr++)
      for (int dc = lo; dc <= hi; dc++) {
        const int rr = r + dr, cc = c + dc;
        if (rr < 0 || rr >= h || cc < 0 || cc >= w || z <= zbuffer.at(rr, cc))
          continue;
        zbuffer.at(rr, cc) = z;
        px.set(rr, cc, colour);
      }
  }
}

void draw_line(Pixels &px, const ZBuffer &zbuffer, const Vec3 &a, const Vec3 &b,
               const Projection &proj, const Color &color, double alpha) {
  const int h = px.height(), w = px.width();
  const double x0 = (a.x() - proj.x0) * proj.scale;
  const double y0 = (proj.y0 - a.y()) * proj.scale;
  const double x1 = (b.x() - proj.x0) * proj.scale;
  const double y1 = (proj.y0 - b.y()) * proj.scale;
  const int n =
      static_cast<int>(std::max(std::abs(x1 - x0), std::abs(y1 - y0))) + 1;
  const int samples = 2 * n;
  for (int i = 0; i < samples; i++) {
    const double t = samples > 1 ? double(i) / (samples - 1) : 0.0;
    const int c = static_cast<int>(std::lround(x0 + t * (x1 - x0)));
    const int r = static_cast<int>(std::lround(y0 + t * (y1 - y0)));
    if (r < 0 || r >= h || c < 0 || c >= w)
      continue;
    // only where the line is in front of what is already drawn
    if (a.z() + t * (b.z() - a.z()) < zbuffer.at(r, c))
      continue;
    if (px.covered(r, c))
      px.set(r, c, (1 - alpha) * px.rgb(r, c) + alpha * color);
    else
      px.set(r, c, color * 0.55);
  }
}

// --- terminal ----------------------------------------------------------------

Terminal Terminal::detect(bool allow_graphics) {
#if defined(__EMSCRIPTEN__)
  // In the browser there is no tty to ask: colour comes from the TERM and
  // COLORTERM the page sets for its terminal (xterm.js and the like), and
  // there are no inline graphics.
  (void)allow_graphics;
  if (std::getenv("NO_COLOR"))
    return {ColorDepth::None, false};
  const std::string term = env("TERM");
  const std::string colorterm = env("COLORTERM");
  if (colorterm == "truecolor" || colorterm == "24bit")
    return {ColorDepth::TrueColor, false};
  if (term.empty() || term == "dumb")
    return {ColorDepth::None, false};
  return {ColorDepth::Ansi256, false};
#else
#if defined(_WIN32) || defined(_WIN64)
  const bool interactive = false;
#else
  const bool interactive = isatty(STDOUT_FILENO);
#endif
  if (std::getenv("NO_COLOR"))
    return {ColorDepth::None, false};
  if (!interactive && !env_set("OCC_FORCE_COLOR"))
    return {ColorDepth::None, false};

  const std::string term = env("TERM");
  std::string program = env("TERM_PROGRAM");
  std::transform(program.begin(), program.end(), program.begin(), ::tolower);
  const std::string colorterm = env("COLORTERM");

  Terminal t;
  if (colorterm == "truecolor" || colorterm == "24bit")
    t.colors = ColorDepth::TrueColor;
  else if (term.find("256color") != std::string::npos ||
           program == "iterm.app" || program == "ghostty" ||
           program == "wezterm")
    t.colors = ColorDepth::Ansi256;
  else if (term.empty() || term == "dumb")
    t.colors = ColorDepth::None;
  else
    t.colors = ColorDepth::Ansi256;

  auto contains = [&](const std::string &s, const char *what) {
    return s.find(what) != std::string::npos;
  };
  bool graphics =
      allow_graphics &&
      (contains(term, "kitty") || contains(term, "ghostty") ||
       contains(term, "wezterm") || program == "kitty" ||
       program == "ghostty" || program == "wezterm" ||
       env_set("KITTY_WINDOW_ID") || env_set("GHOSTTY_RESOURCES_DIR") ||
       env_set("WEZTERM_EXECUTABLE"));
  // multiplexers rewrite escape sequences and pass the protocol through only
  // when configured to; the vendor variables leak through from outside
  const bool multiplexed = env_set("TMUX") || env_set("STY") ||
                           term.rfind("screen", 0) == 0 ||
                           term.rfind("tmux", 0) == 0;
  if (graphics && multiplexed)
    graphics = env_set("OCC_FORCE_GRAPHICS");
  t.graphics = graphics;
  return t;
#endif
}

int to_256(const Color &rgb) {
  static const int cube[] = {0, 95, 135, 175, 215, 255};
  int idx[3];
  double cube_err = 0.0;
  for (int i = 0; i < 3; i++) {
    int best = 0;
    for (int k = 1; k < 6; k++)
      if (std::abs(cube[k] - rgb(i)) < std::abs(cube[best] - rgb(i)))
        best = k;
    idx[i] = best;
    cube_err += (cube[best] - rgb(i)) * (cube[best] - rgb(i));
  }
  // the grey ramp often beats the cube for desaturated colours
  const double grey = (rgb(0) + rgb(1) + rgb(2)) / 3;
  const int step =
      std::clamp(static_cast<int>(std::lround((grey - 8) / 10)), 0, 23);
  const double gv = 8 + 10 * step;
  const double grey_err = (gv - rgb(0)) * (gv - rgb(0)) +
                          (gv - rgb(1)) * (gv - rgb(1)) +
                          (gv - rgb(2)) * (gv - rgb(2));
  return grey_err < cube_err ? 232 + step
                             : 16 + 36 * idx[0] + 6 * idx[1] + idx[2];
}

std::string kitty_image(const Pixels &px, int cols,
                        const std::optional<Color> &background,
                        const KittyOptions &options) {
  // raw RGBA (f=32), so no image encoder is needed; uncovered pixels are
  // transparent, so the image sits on the terminal's own background
  std::vector<unsigned char> data(4 * px.width() * px.height());
  for (int r = 0; r < px.height(); r++)
    for (int c = 0; c < px.width(); c++) {
      unsigned char *p = &data[4 * (r * px.width() + c)];
      const bool on = px.covered(r, c);
      const Color col = on ? px.rgb(r, c) : background.value_or(Color::Zero());
      for (int i = 0; i < 3; i++)
        p[i] = static_cast<unsigned char>(
            std::clamp(std::lround(col(i)), 0L, 255L));
      p[3] = on || background ? 255 : 0;
    }
  cols = cols > 0 ? cols : px.width();
  // cells are about twice as tall as they are wide
  const int rows =
      std::max(1, static_cast<int>(std::lround(double(cols) * px.height() /
                                               px.width() / 2)));
  // q=2: no replies, which would arrive as keystrokes
  std::string control = fmt::format("a=T,f=32,s={},v={},c={},r={},q=2",
                                    px.width(), px.height(), cols, rows);
  if (options.id)
    control += fmt::format(",i={}", options.id);
  if (options.keep_cursor)
    control += ",C=1";

  if (options.via_file) {
    // t=t: a temporary file the terminal deletes once read; its name must
    // say tty-graphics-protocol for the terminal to accept it
    static std::atomic<unsigned> counter{0};
    const auto path = std::filesystem::temp_directory_path() /
                      fmt::format("occ-tty-graphics-protocol-{}-{}.rgba",
#if defined(_WIN32) || defined(_WIN64)
                                  0,
#else
                                  static_cast<long>(getpid()),
#endif
                                  counter++);
    if (FILE *f = std::fopen(path.string().c_str(), "wb")) {
      const bool ok =
          std::fwrite(data.data(), 1, data.size(), f) == data.size();
      std::fclose(f);
      if (ok) {
        const std::string name = path.string();
        return fmt::format(
            "\x1b_G{},t=t;{}\x1b\\", control,
            base64(reinterpret_cast<const unsigned char *>(name.data()),
                   name.size()));
      }
    }
    // fall back to inline
  }

  const std::string encoded = base64(data.data(), data.size());
  std::string out;
  constexpr size_t chunk = 4096;
  for (size_t i = 0; i < encoded.size() || i == 0; i += chunk) {
    const bool more = i + chunk < encoded.size();
    if (i == 0)
      out += fmt::format("\x1b_G{},m={};", control, more ? 1 : 0);
    else
      out += fmt::format("\x1b_Gm={};", more ? 1 : 0);
    out += encoded.substr(i, chunk);
    out += "\x1b\\";
    if (encoded.empty())
      break;
  }
  return out;
}

bool kitty_file_transfer() {
  const std::string forced = env("OCC_KITTY_TRANSFER");
  if (forced == "inline")
    return false;
  if (forced == "file")
    return true;
  // a file here means nothing to a terminal on another machine
  return !env_set("SSH_CONNECTION") && !env_set("SSH_TTY") &&
         !env_set("SSH_CLIENT");
}

std::string display(const Pixels &px, const Terminal &terminal, int cols) {
  if (terminal.graphics)
    return kitty_image(px, cols);
  if (terminal.colors == ColorDepth::None)
    return ascii_art(px);
  return px.to_canvas().render(terminal.colors);
}

Theme theme_for(const std::optional<Color> &background) {
  Theme t;
  t.background = background;
  if (background && luminance(*background) >= 128) {
    t.text = Color(35, 38, 48);
    t.dim = Color(120, 122, 135);
    t.accent = Color(30, 90, 170);
    t.edge = Color(70, 72, 90);
    t.warn = Color(150, 90, 10);
    t.bar = Color(226, 228, 234);
    t.select = Color(200, 214, 236);
    t.good = Color(40, 140, 70);
    t.bad = Color(190, 50, 50);
  } else {
    t.text = Color(200, 200, 215);
    t.dim = Color(110, 110, 125);
    t.accent = Color(150, 200, 255);
    t.edge = Color(215, 220, 235);
    t.warn = Color(240, 180, 90);
    t.bar = Color(30, 34, 42);
    t.select = Color(44, 60, 86);
    t.good = Color(110, 210, 130);
    t.bad = Color(240, 100, 100);
  }
  return t;
}

} // namespace occ::tui
