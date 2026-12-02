#include <occ/core/progress.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fmt/core.h>
#include <occ/core/log.h>
#include <spdlog/sinks/base_sink.h>

#if defined(_WIN32) || defined(_WIN64)
#include <io.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace occ::core {

namespace {

using Clock = std::chrono::steady_clock;
constexpr auto redraw_interval = std::chrono::milliseconds(100);

bool stderr_is_terminal() {
#if defined(__EMSCRIPTEN__)
  return false;
#elif defined(_WIN32) || defined(_WIN64)
  return _isatty(_fileno(stderr));
#else
  return isatty(fileno(stderr));
#endif
}

// Whether the terminal understands ANSI escapes; on Windows, after asking
// the console to.
bool ansi_escapes() {
#if defined(_WIN32) || defined(_WIN64)
  HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
  DWORD mode = 0;
  if (!GetConsoleMode(h, &mode))
    return false;
  return SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
  return true;
#endif
}

bool utf8_terminal() {
#if defined(_WIN32) || defined(_WIN64)
  return GetConsoleOutputCP() == CP_UTF8;
#else
  // the first of these that is set decides the character set
  for (const char *name : {"LC_ALL", "LC_CTYPE", "LANG"}) {
    const char *value = std::getenv(name);
    if (!value || !*value)
      continue;
    std::string v(value);
    std::transform(v.begin(), v.end(), v.begin(), ::tolower);
    return v.find("utf-8") != std::string::npos ||
           v.find("utf8") != std::string::npos;
  }
  return false;
#endif
}

// m:ss, or h:mm:ss
std::string clock_time(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0)
    return "?";
  const long s = std::lround(seconds);
  if (s >= 3600)
    return fmt::format("{}:{:02d}:{:02d}", s / 3600, (s / 60) % 60, s % 60);
  return fmt::format("{}:{:02d}", s / 60, s % 60);
}

std::string rate_string(double per_second) {
  if (!(per_second > 0) || !std::isfinite(per_second))
    return "";
  if (per_second < 1.0)
    return fmt::format("{:.1f}s/it", 1.0 / per_second);
  if (per_second >= 1e6)
    return fmt::format("{:.1f}M/s", per_second / 1e6);
  if (per_second >= 1e3)
    return fmt::format("{:.1f}k/s", per_second / 1e3);
  return fmt::format("{:.0f}/s", per_second);
}

// Display width of UTF-8 text: one cell per code point (the bar's block
// characters are single width).
size_t cells(const std::string &s) {
  size_t n = 0;
  for (unsigned char c : s)
    n += (c & 0xC0) != 0x80;
  return n;
}

// Clears the bar before every log message and redraws it after, so a
// message never lands in the middle of the line.
template <bool Before>
class ProgressSink : public spdlog::sinks::base_sink<std::mutex> {
public:
  explicit ProgressSink(ProgressTracker *t) : m_tracker(t) {}

protected:
  void sink_it_(const spdlog::details::log_msg &) override {
    if constexpr (Before) {
      std::fputs("\r\033[2K", stderr);
      std::fflush(stderr);
    } else {
      m_tracker->redraw();
    }
  }
  void flush_() override {}

private:
  ProgressTracker *m_tracker;
};

std::shared_ptr<void> install_log_hook(ProgressTracker *tracker) {
  auto logger = spdlog::default_logger();
  auto before = std::make_shared<ProgressSink<true>>(tracker);
  auto after = std::make_shared<ProgressSink<false>>(tracker);
  auto &sinks = logger->sinks();
  sinks.insert(sinks.begin(), before);
  sinks.push_back(after);
  // removed again when the tracker goes
  return std::shared_ptr<void>(nullptr, [logger, before, after](void *) {
    auto &s = logger->sinks();
    s.erase(std::remove_if(s.begin(), s.end(),
                           [&](const spdlog::sink_ptr &p) {
                             return p == before || p == after;
                           }),
            s.end());
  });
}

} // namespace

TerminalSize TerminalSize::get_current_size() {
  TerminalSize size{24, 80};
#if defined(_WIN32) || defined(_WIN64)
  CONSOLE_SCREEN_BUFFER_INFO info;
  if (GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &info)) {
    size.cols = info.srWindow.Right - info.srWindow.Left + 1;
    size.rows = info.srWindow.Bottom - info.srWindow.Top + 1;
    return size;
  }
#elif !defined(__EMSCRIPTEN__)
  struct winsize ws{};
  if (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
    size.cols = ws.ws_col;
    size.rows = ws.ws_row;
    return size;
  }
#endif
  if (const char *c = std::getenv("COLUMNS"))
    size.cols = std::max(std::atoi(c), 20);
  if (const char *r = std::getenv("LINES"))
    size.rows = std::max(std::atoi(r), 1);
  return size;
}

ProgressStyle default_progress_style() {
  if (const char *env = std::getenv("OCC_PROGRESS")) {
    const std::string v(env);
    if (v == "off")
      return ProgressStyle::Off;
    if (v == "log")
      return ProgressStyle::Log;
    if (v == "ascii")
      return ProgressStyle::Ascii;
    if (v == "unicode")
      return ProgressStyle::Unicode;
  }
  const char *term = std::getenv("TERM");
  if (!stderr_is_terminal() || (term && std::string(term) == "dumb") ||
      !ansi_escapes())
    return ProgressStyle::Log;
  return utf8_terminal() ? ProgressStyle::Unicode : ProgressStyle::Ascii;
}

ProgressTracker::ProgressTracker(size_t total, std::string description)
    : m_total(total), m_description(std::move(description)),
      m_start(Clock::now()) {
  set_style(default_progress_style());
}

ProgressTracker::~ProgressTracker() {
  clear();
  m_log_hook.reset();
}

void ProgressTracker::set_style(ProgressStyle style) {
  std::lock_guard lock(m_mutex);
  m_style = style;
  const bool bar =
      style == ProgressStyle::Ascii || style == ProgressStyle::Unicode;
  if (bar && !m_log_hook)
    m_log_hook = install_log_hook(this);
  else if (!bar)
    m_log_hook.reset();
}

void ProgressTracker::set_tty(bool tty) {
  if (!tty)
    set_style(ProgressStyle::Log);
  else {
    const auto style = default_progress_style();
    set_style(style == ProgressStyle::Unicode ? style : ProgressStyle::Ascii);
  }
}

void ProgressTracker::update(size_t progress, size_t total,
                             const std::string &description) {
  {
    std::lock_guard lock(m_mutex);
    m_total = total;
    m_description = description;
  }
  m_progress.store(progress);
  record(progress, false);
}

void ProgressTracker::update(size_t progress, size_t total) {
  {
    std::lock_guard lock(m_mutex);
    m_total = total;
  }
  m_progress.store(progress);
  record(progress, false);
}

void ProgressTracker::increment(size_t n) {
  record(m_progress.fetch_add(n) + n, false);
}

void ProgressTracker::record(size_t progress, bool force) {
  const auto now = Clock::now();
  // workers should not queue up behind a redraw: skip it when busy, unless
  // this is the last one
  std::unique_lock lock(m_mutex, std::defer_lock);
  const bool done = progress >= m_total;
  if (done || force)
    lock.lock();
  else if (!lock.try_lock())
    return;
  if (m_style == ProgressStyle::Off)
    return;
  if (m_style == ProgressStyle::Log) {
    log_line(now);
    return;
  }
  if (!done && !force && m_shown && now - m_last_draw < redraw_interval)
    return;
  draw(now);
}

double ProgressTracker::rate(Clock::time_point now) const {
  const size_t p = m_progress.load();
  const double elapsed = std::chrono::duration<double>(now - m_start).count();
  // over the recent window, when it is long enough to say anything
  if (m_samples.size() >= 2) {
    const auto &[t0, p0] = m_samples.front();
    const double dt = std::chrono::duration<double>(now - t0).count();
    if (dt >= 0.5 && p > p0)
      return (p - p0) / dt;
  }
  return elapsed > 0 ? p / elapsed : 0.0;
}

std::string ProgressTracker::line(Clock::time_point now, int width) const {
  const size_t p = std::min(m_progress.load(), m_total);
  const double fraction = m_total > 0 ? double(p) / m_total : 1.0;
  const double elapsed = std::chrono::duration<double>(now - m_start).count();
  const double r = rate(now);
  const double remaining =
      p >= m_total ? 0.0 : (r > 0 && elapsed > 0.5 ? (m_total - p) / r : NAN);

  // fixed widths, so the bar does not jitter as the numbers grow
  const int digits = static_cast<int>(fmt::format("{}", m_total).size());
  const std::string right = fmt::format(
      " {:3d}%  {:>{}}/{}  {:>5}<{:<5}  {:>8}",
      static_cast<int>(std::floor(100 * fraction)), p, digits, m_total,
      clock_time(elapsed), clock_time(remaining), rate_string(r));
  // the description takes what the bar can spare, down to 20 cells
  const int min_bar = 10;
  int room = width - static_cast<int>(right.size()) - min_bar - 3;
  std::string left = m_description;
  if (room < 4)
    left.clear();
  else if (static_cast<int>(cells(left)) > std::max(room, 20))
    left = left.substr(0, std::max(room, 20) - 1) + "~";
  const int bar_width = std::max(
      min_bar, width - static_cast<int>(cells(left) + right.size()) - 3);

  std::string bar;
  if (m_style == ProgressStyle::Unicode) {
    static const char *eighths[] = {"", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
    const double filled = fraction * bar_width;
    const int full = static_cast<int>(filled);
    const int part = static_cast<int>((filled - full) * 8);
    for (int i = 0; i < full; i++)
      bar += "█";
    int used = full;
    if (full < bar_width && part > 0) {
      bar += eighths[part];
      used++;
    }
    bar += std::string(bar_width - used, ' ');
    bar = "▕" + bar + "▏";
  } else {
    const int full = static_cast<int>(fraction * bar_width);
    bar =
        "[" + std::string(full, '#') + std::string(bar_width - full, '-') + "]";
  }
  return left.empty() ? bar + right : left + " " + bar + right;
}

void ProgressTracker::draw(Clock::time_point now) {
  // keep the samples of the recent window: a fifth of the run so far,
  // between 2 s and a minute
  const double elapsed = std::chrono::duration<double>(now - m_start).count();
  const auto window =
      std::chrono::duration<double>(std::clamp(0.2 * elapsed, 2.0, 60.0));
  m_samples.emplace_back(now, m_progress.load());
  while (m_samples.size() > 2 && now - m_samples.front().first > window)
    m_samples.pop_front();

  const int width = TerminalSize::get_current_size().cols - 1;
  std::fputs(("\r\033[2K" + line(now, width)).c_str(), stderr);
  std::fflush(stderr);
  m_shown = true;
  m_last_draw = now;
}

void ProgressTracker::log_line(Clock::time_point now) {
  const size_t p = std::min(m_progress.load(), m_total);
  const int tenth = m_total > 0 ? static_cast<int>(10 * p / m_total) : 10;
  if (tenth == m_last_logged_tenth)
    return;
  m_last_logged_tenth = tenth;
  if (m_samples.empty() ||
      now - m_samples.back().first > std::chrono::seconds(1))
    m_samples.emplace_back(now, p);
  while (m_samples.size() > 8)
    m_samples.pop_front();
  const double elapsed = std::chrono::duration<double>(now - m_start).count();
  const double r = rate(now);
  const double remaining =
      p >= m_total ? 0.0 : (r > 0 ? (m_total - p) / r : NAN);
  occ::log::info("{}{}/{} ({}%), {} elapsed, {} left",
                 m_description.empty() ? "" : m_description + ": ", p, m_total,
                 10 * tenth, clock_time(elapsed), clock_time(remaining));
}

void ProgressTracker::redraw() {
  std::unique_lock lock(m_mutex, std::try_to_lock);
  if (!lock.owns_lock() || !m_shown)
    return;
  draw(Clock::now());
}

void ProgressTracker::clear() {
  std::lock_guard lock(m_mutex);
  if (!m_shown)
    return;
  std::fputs("\r\033[2K", stderr);
  std::fflush(stderr);
  m_shown = false;
}

void ProgressTracker::reset() {
  std::lock_guard lock(m_mutex);
  m_progress.store(0);
  m_start = Clock::now();
  m_samples.clear();
  m_last_logged_tenth = -1;
}

std::chrono::duration<double> ProgressTracker::time_taken() const {
  return Clock::now() - m_start;
}

} // namespace occ::core
