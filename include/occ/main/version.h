#pragma once

namespace occ::main {

/// The banner, library versions and thread counts, unless disabled.
void print_header();
/// Turn print_header() off (occ --no-banner).
void set_header_enabled(bool enabled);

}
