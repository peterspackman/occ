#pragma once
#include <cstdint>
#include <fmt/core.h>
#include <occ/crystal/crystal.h>
#include <string>
#include <vector>

namespace occ::driver {

/// A short fingerprint of a crystal and the settings its energies depend on,
/// for naming cached wavefunctions and pair energies: change the structure
/// (an edited CIF, normalised hydrogens) or a setting and the old cache no
/// longer matches, so it is recomputed rather than silently reused.
inline std::string cache_key(const crystal::Crystal &crystal,
                             const std::vector<std::string> &settings) {
  std::string text;
  const auto &cell = crystal.unit_cell();
  text += fmt::format("{:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f}|", cell.a(),
                      cell.b(), cell.c(), cell.alpha(), cell.beta(),
                      cell.gamma());
  text += crystal.space_group().symbol() + "|";
  const auto &asym = crystal.asymmetric_unit();
  for (int i = 0; i < asym.size(); i++)
    text += fmt::format("{} {:.6f} {:.6f} {:.6f};", asym.atomic_numbers(i),
                        asym.positions(0, i), asym.positions(1, i),
                        asym.positions(2, i));
  for (const auto &s : settings)
    text += "|" + s;
  // FNV-1a, 64 bit
  std::uint64_t h = 14695981039346656037ull;
  for (unsigned char c : text) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return fmt::format("{:08x}", static_cast<std::uint32_t>(h ^ (h >> 32)));
}

} // namespace occ::driver
