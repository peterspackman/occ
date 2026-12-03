#include <chrono>
#include <cstdio>
#include <deque>
#include <fmt/core.h>
#include <map>
#include <occ/tui/terminal.h>
#include <regex>
#include <stdexcept>

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__EMSCRIPTEN__)
#define OCC_TUI_POSIX 1
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace occ::tui::terminal {

namespace {

// keys read ahead (by drain, or while waiting for the terminal to answer a
// query), returned before anything new
std::deque<std::string> queued;

void write(const std::string &s) {
  std::fwrite(s.data(), 1, s.size(), stdout);
  std::fflush(stdout);
}

#ifdef OCC_TUI_POSIX
bool ready(double timeout) {
  fd_set set;
  FD_ZERO(&set);
  FD_SET(STDIN_FILENO, &set);
  timeval tv;
  timeval *ptv = nullptr;
  if (timeout >= 0) {
    tv.tv_sec = static_cast<long>(timeout);
    tv.tv_usec = static_cast<long>((timeout - tv.tv_sec) * 1e6);
    ptv = &tv;
  }
  return select(STDIN_FILENO + 1, &set, nullptr, nullptr, ptv) > 0;
}

int read_byte() {
  unsigned char c;
  return ::read(STDIN_FILENO, &c, 1) == 1 ? c : -1;
}

void cbreak(termios &saved) {
  tcgetattr(STDIN_FILENO, &saved);
  termios raw = saved;
  raw.c_lflag &= ~(ICANON | ECHO);
  raw.c_cc[VMIN] = 1;
  raw.c_cc[VTIME] = 0;
  tcsetattr(STDIN_FILENO, TCSADRAIN, &raw);
}
#endif

const std::map<std::string, std::string> &keys() {
  static const std::map<std::string, std::string> k{
      {"\x1b[A", "up"},      {"\x1b[B", "down"},  {"\x1b[C", "right"},
      {"\x1b[D", "left"},    {"\x1bOA", "up"},    {"\x1bOB", "down"},
      {"\x1bOC", "right"},   {"\x1bOD", "left"},  {"\x1b[Z", "shift-tab"},
      {"\x1b[5~", "pgup"},   {"\x1b[6~", "pgdn"}, {"\r", "enter"},
      {"\n", "enter"},       {"\t", "tab"},       {"\x7f", "backspace"},
      {"\x08", "backspace"}, {"\x1b", "escape"},  {"\x03", "ctrl-c"}};
  return k;
}

} // namespace

#ifdef OCC_TUI_POSIX
struct Fullscreen::Saved {
  termios attributes;
};
#else
struct Fullscreen::Saved {};
#endif

bool interactive() {
#ifdef OCC_TUI_POSIX
  return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
#else
  return false;
#endif
}

Fullscreen::Fullscreen() {
#ifdef OCC_TUI_POSIX
  m_saved = new Saved;
  cbreak(m_saved->attributes);
  // alternate screen, hidden cursor, cleared
  // alternate screen, hidden cursor, cleared; mouse buttons and drags
  // reported as SGR sequences
  write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[?1002h\x1b[?1006h");
#else
  throw std::runtime_error("the interactive viewer needs a POSIX terminal");
#endif
}

Fullscreen::~Fullscreen() {
#ifdef OCC_TUI_POSIX
  tcsetattr(STDIN_FILENO, TCSADRAIN, &m_saved->attributes);
  write(std::string(delete_images) +
        "\x1b[?1006l\x1b[?1002l\x1b[?25h\x1b[?1049l");
  delete m_saved;
#endif
}

namespace {

std::optional<std::string> read_raw_key(double timeout) {
#ifdef OCC_TUI_POSIX
  if (!ready(timeout))
    return std::nullopt;
  const int c = read_byte();
  if (c < 0)
    return std::nullopt;
  std::string buf(1, static_cast<char>(c));
  if (c == 0x1b) {
    // an escape may start a sequence: take what arrived with it
    while (buf.size() < 8 && ready(0.02)) {
      const int next = read_byte();
      if (next < 0)
        break;
      buf += static_cast<char>(next);
      if (keys().count(buf))
        break;
      if (buf == "\x1b[<") {
        // SGR mouse: ESC [ < button ; column ; row (M press/drag, m release)
        while (buf.size() < 32 && ready(0.02)) {
          const int m = read_byte();
          if (m < 0)
            break;
          buf += static_cast<char>(m);
          if (m == 'M' || m == 'm') {
            int b = 0, x = 0, y = 0;
            if (std::sscanf(buf.c_str() + 3, "%d;%d;%d", &b, &x, &y) == 3)
              return fmt::format("mouse:{}:{}:{}:{}", b, x, y,
                                 static_cast<char>(m));
            break;
          }
        }
        return std::string("escape");
      }
    }
  } else if (c >= 0xC0) {
    // the rest of a UTF-8 character
    const int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
    for (int i = 0; i < more && ready(0.02); i++)
      buf += static_cast<char>(read_byte());
  }
  if (auto it = keys().find(buf); it != keys().end())
    return it->second;
  return buf.size() > 1 && buf[0] == 0x1b ? std::string("escape") : buf;
#else
  (void)timeout;
  return std::nullopt;
#endif
}

} // namespace

std::optional<std::string> read_key(double timeout) {
  if (!queued.empty()) {
    auto key = queued.front();
    queued.pop_front();
    return key;
  }
  return read_raw_key(timeout);
}

namespace {

// A mouse report that moves with a button held: only the latest matters.
bool is_drag(const std::string &key) {
  int b = 0;
  return key.rfind("mouse:", 0) == 0 &&
         std::sscanf(key.c_str() + 6, "%d", &b) == 1 && (b & 32) &&
         (b & 3) != 3;
}

} // namespace

int drain(const std::string &key) {
  int dropped = 0;
#ifdef OCC_TUI_POSIX
  // drop the repeats of `key` a held key queued, and all but the latest of a
  // run of drags; keep everything from the first other key on
  bool repeating = true;
  std::optional<std::string> latest_drag;
  while (ready(0)) {
    const auto next = read_raw_key(0);
    if (!next)
      break;
    if (repeating && is_drag(*next)) {
      latest_drag = *next;
      continue;
    }
    if (repeating && *next == key) {
      dropped++;
      continue;
    }
    if (repeating && latest_drag) {
      queued.push_back(*latest_drag);
      latest_drag.reset();
    }
    repeating = false;
    queued.push_back(*next);
  }
  if (latest_drag)
    queued.push_back(*latest_drag);
#else
  (void)key;
#endif
  return dropped;
}

std::pair<int, int> size(int default_cols, int default_rows) {
#ifdef OCC_TUI_POSIX
  winsize ws{};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
    return {ws.ws_col, ws.ws_row};
#endif
  return {default_cols, default_rows};
}

std::string go_to(int row, int col) {
  return fmt::format("\x1b[{};{}H", row, col);
}

std::optional<Color> query_background(double timeout) {
#ifdef OCC_TUI_POSIX
  if (!interactive())
    return std::nullopt;
  termios saved;
  cbreak(saved);
  write("\x1b]11;?\x1b\\");
  std::string buf;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout);
  while (true) {
    const double left = std::chrono::duration<double>(
                            deadline - std::chrono::steady_clock::now())
                            .count();
    if (left <= 0 || !ready(left))
      break;
    const int c = read_byte();
    if (c < 0)
      break;
    buf += static_cast<char>(c);
    if (buf.back() == '\x07' ||
        (buf.size() >= 2 && buf.compare(buf.size() - 2, 2, "\x1b\\") == 0))
      break;
  }
  tcsetattr(STDIN_FILENO, TCSADRAIN, &saved);
  // keys typed while we waited are not part of the answer: keep them
  {
    const size_t reply = buf.find("\x1b]");
    std::string typed = buf.substr(0, reply);
    if (reply != std::string::npos) {
      size_t end = buf.find('\x07', reply);
      if (end == std::string::npos) {
        end = buf.find("\x1b\\", reply);
        end = end == std::string::npos ? buf.size() : end + 1;
      }
      typed += buf.substr(std::min(end + 1, buf.size()));
    }
    for (char c : typed) {
      const std::string one(1, c);
      auto it = keys().find(one);
      queued.push_back(it != keys().end() ? it->second : one);
    }
  }
  static const std::regex rgb(
      "rgb:([0-9a-fA-F]+)/([0-9a-fA-F]+)/([0-9a-fA-F]+)");
  std::smatch m;
  if (!std::regex_search(buf, m, rgb))
    return std::nullopt;
  Color out;
  for (int i = 0; i < 3; i++) {
    // 1-4 hex digits, scaled to their width
    const std::string text = m[i + 1];
    const double value = std::stoul(text, nullptr, 16);
    out(i) = std::round(value * 255 / ((1u << (4 * text.size())) - 1));
  }
  return out;
#else
  (void)timeout;
  return std::nullopt;
#endif
}

} // namespace occ::tui::terminal
