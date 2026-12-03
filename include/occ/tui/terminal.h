#pragma once
#include <occ/tui/canvas.h>
#include <optional>
#include <string>
#include <utility>

/// A minimal raw-mode terminal driver: not curses, which owns colour through
/// a small pair table and would fight 24-bit colour and inline images.
namespace occ::tui::terminal {

inline constexpr const char *clear_line = "\x1b[K";
/// Remove every Kitty image placement, so frames do not stack up.
inline constexpr const char *delete_images = "\x1b_Ga=d,d=A\x1b\\";

/// Whether stdin and stdout are a terminal an interactive view can use.
bool interactive();

/// Raw (cbreak) mode on the alternate screen with the cursor hidden, all
/// restored when this goes, however the view ends.
class Fullscreen {
public:
  Fullscreen();
  ~Fullscreen();
  Fullscreen(const Fullscreen &) = delete;
  Fullscreen &operator=(const Fullscreen &) = delete;

private:
  struct Saved;
  Saved *m_saved{nullptr};
};

/// One keypress, named for the special keys ("up", "enter", "tab",
/// "shift-tab", "backspace", "escape", "ctrl-c", "pgup", "pgdn"), a mouse
/// report as "mouse:button:column:row:M" (press or drag; "m" for release),
/// or none if `timeout` seconds pass with no input.
std::optional<std::string> read_key(double timeout);

/// Discard the repeats of `key` waiting to be read, so a held key does not
/// queue up frames, and all but the latest of a run of mouse drags; any
/// other key typed after them is kept. Returns how many repeats were
/// dropped.
int drain(const std::string &key);

/// (columns, rows), or the defaults when unknown.
std::pair<int, int> size(int default_cols = 96, int default_rows = 30);

std::string go_to(int row, int col = 1);

/// The terminal's background colour, asked with OSC 11, or none if it does
/// not answer. Call before entering Fullscreen.
std::optional<Color> query_background(double timeout = 0.15);

} // namespace occ::tui::terminal
