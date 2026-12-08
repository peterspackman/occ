#pragma once
#include <fmt/core.h>
#include <occ/dft/dft_method.h>
#include <occ/disp/d3.h>
#include <occ/disp/d4.h>
#include <stdexcept>
#include <string>
#include <vector>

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

/// Check a method's -d4 suffix can be honoured before any SCF is run.
inline void check_d4_parameters(const std::vector<core::Atom> &atoms,
                                const std::string &functional) {
  occ::disp::D4Dispersion d4(atoms, occ::disp::RefqMode::DFT);
  set_d4_functional(d4, functional);
}

/// As set_d4_functional, for D3(BJ) (s-dftd3's parameters, three-body term
/// included).
inline void set_d3_functional(occ::disp::D3Dispersion &d3,
                              const std::string &functional) {
  const auto own = occ::dft::builtin_dispersion(functional);
  if (!own.empty())
    throw std::runtime_error(fmt::format(
        "{} already includes {} dispersion: adding D3 would count it twice",
        functional, own));
  try {
    d3.set_functional(functional);
  } catch (const std::exception &) {
    throw std::runtime_error(fmt::format(
        "No published D3(BJ) parameters for '{}' "
        "(share/dftd3/functionals.json); use another functional or "
        "dispersion correction",
        functional));
  }
}

/// D3(BJ) energy (Hartree) and gradient (Hartree/Bohr) for `functional`.
inline std::pair<double, Mat3N>
d3_energy_and_gradient(const std::vector<core::Atom> &atoms,
                       const std::string &functional) {
  occ::disp::D3Dispersion d3(atoms);
  set_d3_functional(d3, functional);
  return d3.energy_and_gradient();
}

/// Check a method's dispersion suffix can be honoured before any SCF is run.
inline void check_dispersion_parameters(const std::vector<core::Atom> &atoms,
                                        const std::string &dispersion,
                                        const std::string &functional) {
  if (dispersion == "d4") {
    check_d4_parameters(atoms, functional);
  } else if (dispersion == "d3") {
    occ::disp::D3Dispersion d3(atoms);
    set_d3_functional(d3, functional);
  }
}

} // namespace occ::driver
