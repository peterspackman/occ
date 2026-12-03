#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <string>

namespace occ::core {

struct TerminalSize {
  int rows{0};
  int cols{0};
  /// The size of the terminal on standard error, else of the COLUMNS and
  /// LINES environment variables, else 24 x 80.
  static TerminalSize get_current_size();
};

/// How a progress bar draws.
enum class ProgressStyle {
  Off,     ///< nothing
  Log,     ///< a log line every tenth of the way (not a terminal)
  Ascii,   ///< an in-place bar of # and -
  Unicode, ///< an in-place bar of eighth blocks
};

/// The style for this process: OCC_PROGRESS (off, log, ascii, unicode) if
/// set; otherwise Log unless standard error is a terminal, Unicode when the
/// terminal takes UTF-8 (by the locale, or the console code page on Windows)
/// and Ascii when it does not.
ProgressStyle default_progress_style();

/// A progress bar on standard error, redrawn in place:
///
///     E[0|1]: ...  ████████████▌        42%  1260/3000  0:12<0:16  105/s
///
/// update() and increment() may be called from any thread; the bar redraws
/// at most every 100 ms. While it is shown, log messages clear it, print,
/// and redraw it below them. The remaining time comes from the rate over a
/// window of recent progress, so it follows a run that speeds up or slows
/// down.
class ProgressTracker {
public:
  explicit ProgressTracker(size_t total, std::string description = "");
  ~ProgressTracker();
  ProgressTracker(const ProgressTracker &) = delete;
  ProgressTracker &operator=(const ProgressTracker &) = delete;

  /// Progress is `progress` of `total`, optionally with a new description.
  void update(size_t progress, size_t total, const std::string &description);
  void update(size_t progress, size_t total);
  /// `n` more done.
  void increment(size_t n = 1);

  /// Clear the bar from the terminal (it is redrawn on the next update).
  void clear();
  /// Start over at zero.
  void reset();
  /// Force a style: e.g. Log in place of a bar.
  void set_style(ProgressStyle style);
  /// Kept for existing callers: false is Log, true the default bar style.
  void set_tty(bool tty);

  std::chrono::duration<double> time_taken() const;

  /// Draw the bar again if it is showing (the log hook calls this).
  void redraw();

private:
  using Clock = std::chrono::steady_clock;

  void record(size_t progress, bool force);
  void draw(Clock::time_point now);
  void log_line(Clock::time_point now);
  std::string line(Clock::time_point now, int width) const;
  double rate(Clock::time_point now) const;

  mutable std::mutex m_mutex;
  std::atomic<size_t> m_progress{0};
  size_t m_total{0};
  std::string m_description;
  ProgressStyle m_style{ProgressStyle::Log};
  Clock::time_point m_start, m_last_draw;
  int m_last_logged_tenth{-1};
  bool m_shown{false};
  // (time, progress) samples over the recent past, for the rate
  std::deque<std::pair<Clock::time_point, size_t>> m_samples;
  std::shared_ptr<void> m_log_hook;
};

} // namespace occ::core
