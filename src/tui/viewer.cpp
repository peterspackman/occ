#include <Eigen/Geometry>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fmt/core.h>
#include <map>
#include <occ/core/element.h>
#include <occ/core/units.h>
#include <occ/crystal/powder.h>
#include <occ/tui/terminal.h>
#include <occ/tui/viewer.h>
#include <stdexcept>
#if !defined(_WIN32) && !defined(_WIN64)
#include <unistd.h>
#endif

namespace occ::tui {

namespace {

namespace term = occ::tui::terminal;

// a tap turns 15 degrees, which divides 90, so taps land on axis views
constexpr double step_angle = occ::units::PI / 12;
// per repeat while a key is held: finer, for smooth turning
constexpr double held_step = occ::units::PI / 36;
// images while the view moves: a quarter of the pixels of a settled one
constexpr int motion_oversample = 4;
// frames while easing
constexpr double frame_interval = 1.0 / 60;
// how often to notice the window was resized
constexpr double idle_timeout = 0.4;

enum class View { Structure, Powder };

const char *view_name(View v) {
  return v == View::Structure ? "structure" : "powder";
}

Direction quick_axis(bool crystal, int i) {
  Direction d;
  d.indices = IVec3::Unit(i);
  d.kind = crystal ? Direction::Kind::Uvw : Direction::Kind::Cartesian;
  return d;
}

std::string formula(const Frame &f) {
  if (f.crystal)
    return f.crystal->asymmetric_unit().chemical_formula();
  if (f.molecule)
    return core::chemical_formula(f.molecule->elements());
  return "";
}

// display width of UTF-8 text: one cell per character
int cells(const std::string &s) {
  int n = 0;
  for (unsigned char c : s)
    n += (c & 0xC0) != 0x80;
  return n;
}

// at most `width` cells of s, with an ellipsis when cut
std::string fit(const std::string &s, int width) {
  if (width <= 0)
    return "";
  if (cells(s) <= width)
    return s;
  std::string out;
  int n = 0;
  for (size_t i = 0; i < s.size() && n < width - 1; n++) {
    const unsigned char c = s[i];
    const size_t len = c < 0x80         ? 1
                       : (c >> 5) == 6  ? 2
                       : (c >> 4) == 14 ? 3
                                        : 4;
    out += s.substr(i, len);
    i += len;
  }
  return out + "…";
}

struct State {
  std::vector<Frame> frames;
  int index{0};
  View view{View::Structure};
  Mat3 rotation{Mat3::Identity()}; ///< what is shown
  /// where the view is going: turns ease toward it rather than jump
  Mat3 target{Mat3::Identity()};
  std::string direction; ///< the aimed view, blank once freely turned
  std::optional<std::string> prompt;
  double zoom{1.0};
  Style style{Style::BallAndStick};
  Shade shade{Shade::Toon};
  double line_width{2.0};
  int cells{1};
  std::optional<std::pair<double, double>> extent; ///< framing, expand-only
  std::string message;
  Theme theme{theme_for()};
  bool show_list{true};
  bool help{false};
  double last_ms{0.0};
  std::map<std::tuple<int, int, int>, Scene> scenes;
  // what is on the terminal, row by row, so only changed rows are resent
  std::vector<std::string> screen;
  std::pair<int, int> screen_size{0, 0};
  // the image on screen alternates between two ids: the new one is placed
  // before the old one goes, so there is never an empty frame
  unsigned image_id{0};
  // where a mouse drag last was, in cells
  std::optional<std::pair<int, int>> drag;

  const Frame &frame() const { return frames[index]; }
  bool is_crystal() const {
    return frame().crystal.has_value() && !frame().has_scene();
  }
  std::vector<View> views() const {
    if (is_crystal())
      return {View::Structure, View::Powder};
    return {View::Structure};
  }

  void default_view() {
    if (is_crystal()) {
      const Direction d{{0, 0, 1}, Direction::Kind::Uvw};
      target = view_rotation(d, &*frame().crystal);
      direction = format_direction(d);
    } else {
      target = Mat3::Identity();
      direction = frame().has_scene() ? "" : "z";
    }
    extent.reset();
  }

  void aim(const Direction &d) {
    target = view_rotation(d, is_crystal() ? &*frame().crystal : nullptr);
    direction = format_direction(d);
    extent.reset(); // a new direction deserves a fresh tight fit
  }

  /// Turn by r, from wherever the view is heading.
  void turn(const Mat3 &r) {
    target = r * target;
    direction.clear();
  }
  /// Show the target at once.
  void snap() { rotation = target; }
  bool settled() const { return rotation.isApprox(target, 1e-9); }

  // Move the shown rotation toward the target: exponential easing with a
  // time constant of `tau` seconds, so a turn glides and a held key's steps
  // blend into one motion.
  void ease(double dt, double tau = 0.07) {
    const double f = 1.0 - std::exp(-std::max(dt, 0.0) / tau);
    const Eigen::Quaterniond from(rotation), to(target);
    if (from.angularDistance(to) < 1e-3) {
      rotation = target;
      return;
    }
    rotation = from.slerp(f, to).normalized().toRotationMatrix();
  }

  // Through the frames, stopping at the ends. The view survives the move:
  // comparing frames is the point.
  void go(int target) {
    target = std::clamp(target, 0, static_cast<int>(frames.size()) - 1);
    if (target == index)
      return;
    const bool was_crystal = is_crystal();
    const bool had_scene = frame().has_scene();
    index = target;
    if (is_crystal() != was_crystal || frame().has_scene() != had_scene)
      default_view();
    if (std::find(views().begin(), views().end(), view) == views().end())
      view = View::Structure;
  }

  const Scene &scene() {
    const auto key = std::make_tuple(index, static_cast<int>(style), cells);
    auto it = scenes.find(key);
    if (it != scenes.end())
      return it->second;
    if (scenes.size() > 8)
      scenes.clear();
    const Frame &f = frame();
    Scene s = f.make_scene ? f.make_scene(style)
              : f.scene    ? *f.scene
              : f.crystal  ? crystal_scene(*f.crystal, cells, style)
                           : molecule_scene(*f.molecule, style);
    return scenes.emplace(key, std::move(s)).first->second;
  }
};

// Where everything goes, 0-based rows and columns.
struct Layout {
  int cols{0}, rows{0};
  int detail_row{-1}; ///< the frame's detail line, if it has one
  bool list{false};
  int list_width{0};
  int body_top{1}, body_left{0}, body_width{0}, body_height{0};
  int footer{0};
};

Layout layout(const State &state, std::pair<int, int> size) {
  Layout l;
  l.cols = std::max(size.first, 30);
  l.rows = std::max(size.second, 8);
  l.footer = l.rows - 1;
  int top = 1;
  if (!state.frame().detail.empty())
    l.detail_row = top++;
  // the list earns its place only with several frames and room to spare
  l.list = state.show_list && state.frames.size() > 1 && l.cols >= 90;
  l.list_width = l.list ? std::clamp(l.cols / 4, 26, 44) : 0;
  l.body_top = top;
  l.body_left = l.list ? l.list_width + 1 : 0;
  l.body_width = l.cols - l.body_left;
  l.body_height = l.footer - top;
  return l;
}

void draw_header(Canvas &screen, const State &state, const Terminal &terminal,
                 const Layout &l) {
  const Theme &t = state.theme;
  screen.fill(0, 0, 1, l.cols, t.bar);
  // the indicators on the right keep their place; dropped first for room
  std::vector<std::pair<std::string, Color>> right;
  if (!state.direction.empty() && state.view == View::Structure)
    right.push_back({"along " + state.direction, t.accent});
  right.push_back({terminal.graphics                        ? "images"
                   : terminal.colors == ColorDepth::Ansi256 ? "256 colours"
                                                            : "blocks",
                   t.dim});
  auto width = [&]() {
    int w = 0;
    for (const auto &[s, _] : right)
      w += cells(s) + 3;
    return w;
  };
  while (!right.empty() && width() > l.cols / 3)
    right.pop_back();
  int limit = l.cols - 1;
  for (auto it = right.rbegin(); it != right.rend(); ++it) {
    limit -= cells(it->first);
    screen.text(0, limit, it->first, it->second, t.bar);
    limit -= 3;
  }

  const Frame &f = state.frame();
  std::vector<std::pair<std::string, Color>> segments{{f.title, t.text}};
  if (!f.label.empty() && f.label != f.title)
    segments.push_back({f.label, t.accent});
  const auto chem = formula(f);
  if (!chem.empty() && chem != f.title)
    segments.push_back({chem, t.dim});
  if (f.crystal) {
    segments.push_back({f.crystal->space_group().symbol(), t.dim});
    const auto &uc = f.crystal->unit_cell();
    segments.push_back(
        {fmt::format("{:.2f} {:.2f} {:.2f} Å  {:.1f} {:.1f} {:.1f}°", uc.a(),
                     uc.b(), uc.c(), uc.alpha() * 180 / occ::units::PI,
                     uc.beta() * 180 / occ::units::PI,
                     uc.gamma() * 180 / occ::units::PI),
         t.dim});
  }
  int x = 1;
  for (size_t i = 0; i < segments.size(); i++) {
    const auto &[text, colour] = segments[i];
    if (text.empty())
      continue;
    const int room = limit - 2 - x - (i ? 3 : 0);
    if (i && cells(text) > room)
      break; // whole segments, not halves of them
    if (i) {
      screen.text(0, x, " · ", t.dim, t.bar);
      x += 3;
    }
    const auto shown = fit(text, std::max(room, 1));
    screen.text(0, x, shown, colour, t.bar);
    x += cells(shown);
  }
}

void draw_list(Canvas &screen, const State &state, const Layout &l) {
  const Theme &t = state.theme;
  const int n = static_cast<int>(state.frames.size());
  const int height = l.body_height + (l.detail_row >= 0 ? 1 : 0);
  const int top = 1;
  // keep the selection in view, a third of the way down
  int first = std::clamp(state.index - height / 3, 0, std::max(0, n - height));
  const int digits = static_cast<int>(fmt::format("{}", n).size());
  for (int row = 0; row < height && first + row < n; row++) {
    const int k = first + row;
    const Frame &f = state.frames[k];
    const bool selected = k == state.index;
    const std::optional<Color> bg =
        selected ? std::optional<Color>(t.select) : std::nullopt;
    if (selected)
      screen.fill(top + row, 0, 1, l.list_width, t.select);
    const auto number = fmt::format("{:>{}} ", k + 1, digits);
    screen.text(top + row, 1, number, selected ? t.accent : t.dim, bg);
    const int summary_width = cells(f.summary);
    const int title_width = l.list_width - 2 - cells(number) -
                            (summary_width ? summary_width + 1 : 0);
    screen.text(top + row, 1 + cells(number), fit(f.title, title_width),
                selected ? t.text : t.dim, bg);
    if (summary_width)
      screen.text(top + row, l.list_width - 1 - summary_width, f.summary,
                  selected ? t.text : t.dim, bg);
  }
  for (int row = 0; row < height; row++)
    screen.put(top + row, l.list_width, "│", t.bar);
}

void draw_footer(Canvas &screen, const State &state, const Layout &l) {
  const Theme &t = state.theme;
  const int r = l.footer;
  screen.fill(r, 0, 1, l.cols, t.bar);
  int x = 1;
  if (state.prompt) {
    screen.text(r, x, "view along ", t.text, t.bar);
    x += 11;
    screen.text(r, x, *state.prompt + "▏", t.accent, t.bar);
    const std::string hint =
        state.is_crystal() ? "[uvw]  (hkl)  a b c  a* b* c*   ⏎ aim  esc cancel"
                           : "[uvw]  x y z   ⏎ aim  esc cancel";
    screen.text(r, std::max(x + 8, l.cols - 1 - cells(hint)), hint, t.dim,
                t.bar);
    return;
  }
  const auto views = state.views();
  if (views.size() > 1) {
    for (auto v : views) {
      const bool on = v == state.view;
      const std::string label = fmt::format(" {} ", view_name(v));
      screen.text(r, x, label, on ? t.text : t.dim, on ? t.select : t.bar);
      x += cells(label);
    }
    x += 2;
  }
  std::string keys = state.view == View::Structure
                         ? "drag or ←↑↓→ turn   +/- zoom"
                         : "tab view";
  if (state.frames.size() > 1)
    keys += "   n/p frame";
  keys += "   ? keys   q quit";

  // the right side: a message, else the frame's colour key
  int right = l.cols - 1;
  if (!state.message.empty()) {
    const auto m = fit(state.message, l.cols / 2);
    right -= cells(m);
    screen.text(r, right, m, t.warn, t.bar);
  } else if (state.view == View::Structure) {
    for (auto it = state.frame().legend.rbegin();
         it != state.frame().legend.rend(); ++it) {
      const int w = cells(it->first) + 2;
      if (right - w < x + 20)
        break;
      right -= w;
      screen.text(r, right, "■", it->second, t.bar);
      screen.text(r, right + 2, it->first, t.dim, t.bar);
      right -= 2;
    }
  }
  screen.text(r, x, fit(keys, right - x - 2), t.dim, t.bar);
}

void draw_help(Canvas &screen, const State &state, const Layout &l) {
  const Theme &t = state.theme;
  const std::vector<std::pair<std::string, std::string>> lines{
      {"turn", "drag, or ← ↑ ↓ → / h j k l (hold for fine steps)"},
      {"zoom", "wheel, or + -"},
      {"look along", state.is_crystal()
                         ? "1 2 3 for a b c,  d for any [uvw] or (hkl)"
                         : "1 2 3 for x y z,  d for any direction"},
      {"reset", "r"},
      {"", ""},
      {"style",
       "s ball and stick / space filling / wireframe,  f lit / toon / flat"},
      {"lines", "[ ] thinner, thicker (wireframe)"},
      {"cells",
       state.is_crystal() ? "c 1, 2 or 3 along each axis" : "(crystals)"},
      {"views", "tab, shift-tab"},
      {"", ""},
      {"frames", "n p,  pgdn pgup ten at a time,  g G first last"},
      {"list", "L show or hide,  click to pick"},
      {"", ""},
      {"quit", "q or esc"},
  };
  int width = 0;
  for (const auto &[k, v] : lines)
    width = std::max(width, 16 + cells(v) + 3); // key column, text, border
  width = std::min(width, l.body_width - 2);
  const int height = static_cast<int>(lines.size()) + 4;
  const int top = l.body_top + std::max(0, (l.body_height - height) / 2);
  const int left = l.body_left + std::max(0, (l.body_width - width) / 2);
  screen.fill(top, left, height, width, t.bar);
  for (int c = 1; c < width - 1; c++) {
    screen.put(top, left + c, "─", t.dim, t.bar);
    screen.put(top + height - 1, left + c, "─", t.dim, t.bar);
  }
  for (int r = 1; r < height - 1; r++) {
    screen.put(top + r, left, "│", t.dim, t.bar);
    screen.put(top + r, left + width - 1, "│", t.dim, t.bar);
  }
  screen.put(top, left, "╭", t.dim, t.bar);
  screen.put(top, left + width - 1, "╮", t.dim, t.bar);
  screen.put(top + height - 1, left, "╰", t.dim, t.bar);
  screen.put(top + height - 1, left + width - 1, "╯", t.dim, t.bar);
  screen.text(top, left + 2, " keys ", t.text, t.bar);
  for (size_t i = 0; i < lines.size(); i++) {
    screen.text(top + 2 + i, left + 3, lines[i].first, t.accent, t.bar);
    screen.text(top + 2 + i, left + 16, fit(lines[i].second, width - 19),
                t.text, t.bar);
  }
  const auto ms = fmt::format(" last frame {:.0f} ms ", state.last_ms);
  screen.text(top + height - 1, left + width - 2 - cells(ms), ms, t.dim, t.bar);
}

void draw(State &state, const Terminal &terminal, int oversample,
          std::pair<int, int> size) {
  const Layout l = layout(state, size);
  Canvas screen(l.rows, l.cols);
  draw_header(screen, state, terminal, l);
  if (l.detail_row >= 0)
    screen.text(l.detail_row, l.body_left + 1,
                fit(state.frame().detail, l.body_width - 2), state.theme.text);
  if (l.list)
    draw_list(screen, state, l);

  // the body: a picture of the structure, or the powder pattern
  const auto t0 = std::chrono::steady_clock::now();
  std::string image;
  if (state.view == View::Powder) {
    screen.blit(powder_plot(*state.frame().crystal, l.body_width - 1,
                            std::max(6, l.body_height - 5), state.theme),
                l.body_top, l.body_left + 1);
  } else if (!state.help || !terminal.graphics) {
    const int factor = terminal.graphics ? oversample : 1;
    const Scene &scene = state.scene();
    // start tight, then only grow: a fit recomputed each frame would make the
    // structure swell and shrink as it turns
    const auto needed = scene.view_extent(state.rotation);
    state.extent =
        state.extent
            ? std::make_pair(std::max(state.extent->first, needed.first),
                             std::max(state.extent->second, needed.second))
            : needed;
    RenderSettings s;
    s.rotation = state.rotation;
    s.width = l.body_width * factor;
    s.height = l.body_height * 2 * factor;
    s.zoom = state.zoom;
    s.extent = state.extent;
    s.theme = state.theme;
    s.shade = state.shade;
    s.oversample = factor;
    s.line_width = state.line_width;
    const Pixels px = render_scene(scene, s);
    if (terminal.graphics) {
      KittyOptions k;
      k.id = state.image_id == 1 ? 2 : 1;
      k.keep_cursor = true;
      k.via_file = kitty_file_transfer();
      image = kitty_image(px, l.body_width, std::nullopt, k);
    } else {
      screen.blit(px.to_canvas(), l.body_top, l.body_left);
    }
  }
  state.last_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  if (state.help)
    draw_help(screen, state, l);
  draw_footer(screen, state, l);

  // Every row by absolute position, no trailing newline: a newline scrolls
  // the screen when the content is one row too tall. Only rows that changed
  // are sent, and the whole frame is one synchronized update, so the
  // terminal never shows half of it.
  std::string out = "\x1b[?2026h";
  if (state.screen_size != size) {
    out += "\x1b[2J";
    state.screen.assign(l.rows, std::string(1, '\0'));
    state.screen_size = size;
  }
  for (int r = 0; r < l.rows; r++) {
    std::string row = screen.render_row(r, terminal.colors);
    if (row == state.screen[r])
      continue;
    out += term::go_to(r + 1) + row;
    state.screen[r] = std::move(row);
  }
  const unsigned previous = state.image_id;
  if (!image.empty()) {
    state.image_id = previous == 1 ? 2 : 1;
    out += term::go_to(l.body_top + 1, l.body_left + 1) + image;
  } else {
    state.image_id = 0;
  }
  if (previous && previous != state.image_id)
    out += fmt::format("\x1b_Ga=d,d=I,i={},q=2\x1b\\", previous);
  out += "\x1b[?2026l";
  std::fwrite(out.data(), 1, out.size(), stdout);
  std::fflush(stdout);
}

// Returns false to quit.
bool handle(State &state, const std::string &key, std::pair<int, int> size,
            double step = step_angle) {
  if (state.prompt) {
    if (key == "enter") {
      const std::string text = *state.prompt;
      state.prompt.reset();
      if (!text.empty()) {
        try {
          state.aim(parse_direction(text));
        } catch (const std::exception &e) {
          state.message = e.what();
        }
      }
    } else if (key == "escape") {
      state.prompt.reset();
    } else if (key == "backspace") {
      if (!state.prompt->empty())
        state.prompt->pop_back();
    } else if (key.size() == 1 &&
               std::isprint(static_cast<unsigned char>(key[0]))) {
      *state.prompt += key;
    }
    return true;
  }
  if (state.help) {
    // any key closes the keys, and only q quits from them
    state.help = false;
    return key != "q" && key != "ctrl-c";
  }

  state.message.clear();
  const Layout l = layout(state, size);
  const auto views = state.views();
  const int current = static_cast<int>(
      std::find(views.begin(), views.end(), state.view) - views.begin());

  if (key.rfind("mouse:", 0) == 0) {
    int b = 0, x = 0, y = 0;
    char kind = 'M';
    std::sscanf(key.c_str() + 6, "%d:%d:%d:%c", &b, &x, &y, &kind);
    const bool in_list = l.list && x - 1 < l.list_width;
    if (b == 64 || b == 65) { // the wheel
      if (in_list)
        state.go(state.index + (b == 64 ? -1 : 1));
      else if (state.view == View::Structure)
        state.zoom = b == 64 ? std::min(state.zoom * 1.1, 12.0)
                             : std::max(state.zoom / 1.1, 0.2);
    } else if (kind == 'm') {
      state.drag.reset();
    } else if ((b & 3) == 0 && in_list && !(b & 32)) { // a click picks
      const int n = static_cast<int>(state.frames.size());
      const int height = l.body_height + (l.detail_row >= 0 ? 1 : 0);
      const int first =
          std::clamp(state.index - height / 3, 0, std::max(0, n - height));
      const int row = y - 2;
      if (row >= 0 && first + row < n)
        state.go(first + row);
    } else if ((b & 3) == 0 && !in_list && state.view == View::Structure) {
      if (state.drag && (b & 32)) {
        // a cell is about twice as tall as wide: a row turns twice as far
        const double dx = (x - state.drag->first) * occ::units::PI / 90;
        const double dy = (y - state.drag->second) * occ::units::PI / 45;
        // a drag is the motion itself: follow the hand, no easing
        state.turn(rotation_matrix(dx, dy));
        state.snap();
      }
      state.drag = std::make_pair(x, y);
    }
    return true;
  }

  const Mat3 yaw = rotation_matrix(step, 0.0);
  const Mat3 pitch = rotation_matrix(0.0, step);
  if (key == "q" || key == "ctrl-c" || key == "escape")
    return false;
  if (key == "?")
    state.help = true;
  else if (key == "tab")
    state.view = views[(current + 1) % views.size()];
  else if (key == "shift-tab")
    state.view = views[(current + views.size() - 1) % views.size()];
  else if (key == "n")
    state.go(state.index + 1);
  else if (key == "p")
    state.go(state.index - 1);
  else if (key == "pgdn" || key == "N")
    state.go(state.index + 10);
  else if (key == "pgup" || key == "P")
    state.go(state.index - 10);
  else if (key == "g")
    state.go(0);
  else if (key == "G")
    state.go(static_cast<int>(state.frames.size()) - 1);
  else if (key == "L")
    state.show_list = !state.show_list;
  else if (key == "r") {
    state.default_view();
    state.zoom = 1.0;
  } else if (state.view == View::Structure) {
    if (key == "left" || key == "h") {
      state.turn(yaw.transpose());
    } else if (key == "right" || key == "l") {
      state.turn(yaw);
    } else if (key == "up" || key == "k") {
      state.turn(pitch.transpose());
    } else if (key == "down" || key == "j") {
      state.turn(pitch);
    } else if (key == "d") {
      state.prompt = "";
    } else if (key == "1" || key == "2" || key == "3") {
      state.aim(quick_axis(state.is_crystal(), key[0] - '1'));
    } else if (key == "+" || key == "=") {
      state.zoom = std::min(state.zoom * 1.2, 12.0);
    } else if (key == "-" || key == "_") {
      state.zoom = std::max(state.zoom / 1.2, 0.2);
    } else if (key == "s") {
      state.style = state.style == Style::BallAndStick   ? Style::SpaceFilling
                    : state.style == Style::SpaceFilling ? Style::Wireframe
                                                         : Style::BallAndStick;
      state.extent.reset();
    } else if (key == "[" || key == "]") {
      state.line_width =
          std::clamp(state.line_width + (key == "]" ? 0.5 : -0.5), 0.5, 8.0);
      state.message = fmt::format("lines {:g} wide", state.line_width);
    } else if (key == "f") {
      state.shade = state.shade == Shade::Lit    ? Shade::Toon
                    : state.shade == Shade::Toon ? Shade::Flat
                                                 : Shade::Lit;
    } else if (key == "c" && state.is_crystal()) {
      state.cells = state.cells % 3 + 1;
      state.extent.reset();
    }
  }
  return true;
}

// Round 1, 2, 2.5 or 5 x 10^n ticks covering [lo, hi].
std::vector<double> nice_ticks(double lo, double hi, int target = 6) {
  const double span = std::max(hi - lo, 1e-9);
  const double magnitude =
      std::pow(10.0, std::floor(std::log10(span / target)));
  double step = magnitude;
  for (double mult : {1.0, 2.0, 2.5, 5.0, 10.0}) {
    step = mult * magnitude;
    if (span / step <= target)
      break;
  }
  std::vector<double> ticks;
  for (double t = std::ceil(lo / step) * step; t <= hi + 1e-9; t += step)
    ticks.push_back(t);
  return ticks;
}

} // namespace

Canvas powder_plot(const crystal::Crystal &crystal, int ncols, int height,
                   const Theme &theme) {
  crystal::PowderPatternSettings settings;
  settings.two_theta_min = 5.0;
  settings.two_theta_max = 55.0;
  const auto pattern = crystal::compute_powder_pattern(crystal, settings);
  const double lo = settings.two_theta_min, hi = settings.two_theta_max;
  const int gutter = 5; // the y tick labels, before the axis column
  const int plot_w = std::max(8, ncols - gutter - 1);
  auto column_of = [&](double tt) {
    return static_cast<int>(std::lround((tt - lo) / (hi - lo) * (plot_w - 1)));
  };
  double top = 0.0;
  for (const auto &p : pattern.peaks())
    top = std::max(top, p.intensity);
  std::vector<double> heights(plot_w, 0.0);
  for (const auto &p : pattern.peaks()) {
    const int c = column_of(p.two_theta);
    if (c >= 0 && c < plot_w && top > 0)
      heights[c] = std::max(heights[c], p.intensity / top);
  }

  const int label_rows = 2, body_top = label_rows;
  const int bottom = body_top + height - 1;
  Canvas cv(body_top + height + 3, ncols);
  // a stick per reflection; below half a row it is not resolvable, so it is
  // honest to leave it out rather than draw a picket fence along the axis
  for (int c = 0; c < plot_w; c++) {
    const int rows = static_cast<int>(std::lround(heights[c] * height));
    for (int i = 0; i < rows; i++)
      cv.put(bottom - i, gutter + 1 + c, "│", theme.accent);
  }
  for (double frac : {0.0, 0.25, 0.5, 0.75, 1.0}) {
    const int row = bottom - static_cast<int>(std::lround(frac * (height - 1)));
    const auto label = fmt::format("{:.0f}", frac * 100);
    cv.text(row, gutter - static_cast<int>(label.size()), label, theme.dim);
    cv.put(row, gutter, "┤", theme.dim);
  }
  for (int row = body_top; row <= bottom; row++)
    if (cv.glyph(row, gutter) == " ")
      cv.put(row, gutter, "│", theme.dim);

  const int axis = bottom + 1;
  cv.put(axis, gutter, "└", theme.dim);
  for (int c = 0; c < plot_w; c++)
    cv.put(axis, gutter + 1 + c,
           std::lround(heights[c] * height) > 0 ? "┴" : "─", theme.dim);
  for (double v : nice_ticks(lo, hi)) {
    const int col = gutter + 1 + column_of(v);
    cv.put(axis, col, "┬", theme.dim);
    const auto label = fmt::format("{:g}", v);
    cv.text(axis + 1, col - static_cast<int>(label.size()) / 2, label,
            theme.dim);
  }

  // hkl labels above the strongest reflections, without overlapping
  std::vector<crystal::PowderPeak> strongest = pattern.peaks();
  std::sort(
      strongest.begin(), strongest.end(),
      [](const auto &a, const auto &b) { return a.intensity > b.intensity; });
  std::vector<char> occupied(ncols + 2, 0);
  for (size_t i = 0; i < strongest.size() && i < 8; i++) {
    const auto &p = strongest[i];
    // the Friedel mate with a positive leading index keeps labels sign-free
    int h = p.hkl.h, k = p.hkl.k, l = p.hkl.l;
    const int lead = h ? h : k ? k : l;
    if (lead < 0) {
      h = -h;
      k = -k;
      l = -l;
    }
    const auto text = fmt::format("{}{}{}", h, k, l);
    const int col = gutter + 1 + column_of(p.two_theta);
    const int start =
        std::max(gutter + 1, std::min(ncols - static_cast<int>(text.size()),
                                      col - static_cast<int>(text.size()) / 2));
    bool clash = false;
    for (int s = start - 1; s <= start + static_cast<int>(text.size()); s++)
      clash = clash ||
              (s >= 0 && s < static_cast<int>(occupied.size()) && occupied[s]);
    if (clash)
      continue;
    for (int s = start - 1; s <= start + static_cast<int>(text.size()); s++)
      if (s >= 0 && s < static_cast<int>(occupied.size()))
        occupied[s] = 1;
    cv.text(0, start, text, theme.dim);
    cv.put(1, col, "╵", theme.dim);
  }
  cv.text(axis + 2, gutter + 1,
          fmt::format("2θ / °      λ = {:.4f} Å", pattern.wavelength()),
          theme.dim);
  return cv;
}

std::string render_frame(const Frame &frame, const RenderOptions &options) {
  if (frame.has_scene()) {
    RenderOptions o = options;
    const Scene scene =
        frame.make_scene ? frame.make_scene(o.style) : *frame.scene;
    const Terminal terminal = o.terminal ? *o.terminal : Terminal::detect();
    const int factor = terminal.graphics ? graphics_oversample : 1;
    const Mat3 rotation = o.direction
                              ? view_rotation(parse_direction(*o.direction))
                              : Mat3::Identity();
    int rows = o.rows;
    if (rows <= 0) {
      const auto [ex, ey] = scene.view_extent(rotation);
      rows = std::clamp(static_cast<int>(std::lround(o.cols * ey / ex / 2)), 4,
                        2 * o.cols);
    }
    RenderSettings s;
    s.rotation = rotation;
    s.width = o.cols * factor;
    s.height = rows * 2 * factor;
    s.shade = o.shade.value_or(default_shade(terminal));
    s.oversample = factor;
    s.line_width = o.line_width;
    return display(render_scene(scene, s), terminal, o.cols);
  }
  if (frame.crystal)
    return render(*frame.crystal, options);
  return render(*frame.molecule, options);
}

namespace {

// Image files the terminal should have read and deleted: one that does not
// speak the file transfer it claimed to would leave them behind.
void remove_leftover_images() {
#if !defined(_WIN32) && !defined(_WIN64)
  std::error_code ec;
  const auto prefix =
      fmt::format("occ-tty-graphics-protocol-{}-", static_cast<long>(getpid()));
  for (const auto &entry : std::filesystem::directory_iterator(
           std::filesystem::temp_directory_path(), ec))
    if (entry.path().filename().string().rfind(prefix, 0) == 0)
      std::filesystem::remove(entry.path(), ec);
#endif
}

} // namespace

int run_viewer(std::vector<Frame> frames, const ViewerOptions &options) {
  if (frames.empty())
    throw std::runtime_error("nothing to view");
  if (!term::interactive())
    throw std::runtime_error(
        "the viewer needs a terminal for keyboard input; use --once to "
        "render a frame instead");
  const Terminal terminal =
      options.terminal ? *options.terminal : Terminal::detect();

  State state;
  state.frames = std::move(frames);
  state.style = options.style;
  state.shade = options.shade.value_or(default_shade(terminal));
  state.line_width = options.line_width;
  state.cells = options.cells;
  state.theme = theme_for(term::query_background());
  state.default_view();
  if (options.direction)
    state.aim(parse_direction(*options.direction));

  {
    term::Fullscreen screen;
    // Full resolution once the view settles; while it moves, a lighter
    // image every frame, so turning glides instead of stepping.
    state.snap();
    int oversample = graphics_oversample;
    bool dirty = true, moving = false;
    auto size = term::size();
    std::string last_key;
    auto last_time = std::chrono::steady_clock::now();
    auto last_frame = last_time;
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      if (!state.settled()) {
        // from the last frame, but no more than two frames' worth: after an
        // idle spell that would be seconds, and the turn would jump
        state.ease(
            std::min(std::chrono::duration<double>(now - last_frame).count(),
                     2 * frame_interval));
        moving = dirty = true;
        oversample = motion_oversample;
      }
      if (dirty) {
        size = term::size();
        last_frame = now;
        draw(state, terminal, oversample, size);
        dirty = false;
      }
      const double timeout = !state.settled() ? frame_interval
                             : moving         ? 0.12
                                              : idle_timeout;
      const auto key = term::read_key(timeout);
      if (!key) {
        if (state.settled() && moving) {
          // come to rest at full quality
          moving = false;
          oversample = graphics_oversample;
          dirty = true;
        } else if (term::size() != size) {
          dirty = true;
        }
        continue;
      }
      // A held key turns in fine steps, as many as its repeats that queued
      // up while the last frame drew, so the speed follows the key repeat
      // rate rather than the frame rate; a tap turns 15 degrees, landing on
      // axes. What is typed into the direction prompt is never dropped.
      const auto pressed = std::chrono::steady_clock::now();
      const int dropped = state.prompt ? 0 : term::drain(*key);
      const bool held =
          dropped > 0 || (*key == last_key &&
                          pressed - last_time < std::chrono::milliseconds(200));
      last_key = *key;
      last_time = pressed;
      const double step =
          held ? std::min(held_step * (1 + dropped), 2 * step_angle)
               : step_angle;
      if (!handle(state, *key, size, step))
        break;
      moving = true;
      oversample = motion_oversample;
      dirty = true;
    }
  }
  remove_leftover_images();
  return 0;
}

} // namespace occ::tui
