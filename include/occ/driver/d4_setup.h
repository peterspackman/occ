#pragma once
#include <fmt/core.h>
#include <occ/dft/dft_method.h>
#include <occ/disp/d4.h>
#include <stdexcept>
#include <string>

namespace occ::driver {

/// Give `d4` the published damping parameters for `functional` (the method
/// without its -d4 suffix). There is no fallback: another functional's
/// parameters would give a number that looks right and is not.
/// \throws std::runtime_error when the functional has its own dispersion
/// (VV10) or no published D4 parameters.
inline void set_d4_functional(occ::disp::D4Dispersion &d4,
                              const std::string &functional) {
  const auto own = occ::dft::builtin_dispersion(functional);
  if (!own.empty())
    throw std::runtime_error(fmt::format(
        "{} already includes {} dispersion: adding D4 would count it twice",
        functional, own));
  try {
    d4.set_functional(functional);
  } catch (const std::exception &) {
    throw std::runtime_error(fmt::format(
        "No published D4 parameters for '{}' (share/dftd4/functionals.json); "
        "use another functional or dispersion correction",
        functional));
  }
}

} // namespace occ::driver
