#include <occ/disp/d4.h>
#include <occ/qm/gradients.h>

namespace occ::qm {

namespace impl {

std::pair<double, Mat3N> compute_d4_dispersion(
    const std::vector<core::Atom> &atoms,
    int charge,
    const std::string &functional) {

  disp::D4Dispersion d4(atoms, disp::RefqMode::DFT);
  // no fallback: another functional's parameters would look right and not be
  try {
    d4.set_functional(functional);
  } catch (const std::exception &) {
    throw std::runtime_error(fmt::format(
        "No published D4 parameters for '{}' (share/dftd4/functionals.json); "
        "use another functional or dispersion correction",
        functional));
  }
  d4.set_charges_eeq(static_cast<double>(charge));
  return d4.energy_and_gradient();
}

} // namespace impl

} // namespace occ::qm
