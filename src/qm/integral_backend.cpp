#include <atomic>
#include <cstdlib>
#include <occ/qm/integral_backend.h>
#include <occ/qm/opmatrix.h>
#include <stdexcept>
#ifdef OCC_HAVE_EMINT
#include "emint_backend.h"
#endif

namespace occ::qm {

std::optional<SpinDensities>
SpinDensities::from(const MolecularOrbitals &mo) {
  SpinDensities result;
  switch (mo.kind) {
  case SpinorbitalKind::Restricted:
    result.m_spin = {mo.D};
    break;
  case SpinorbitalKind::Unrestricted:
    // the blocks of D are half the spin densities
    result.m_spin = {2.0 * block::a(mo.D), 2.0 * block::b(mo.D)};
    break;
  default:
    return std::nullopt;
  }
  result.m_total = mo.total_density_matrix();
  return result;
}

Mat SpinDensities::total_coulomb(const MatList &J) const {
  return restricted() ? Mat(2.0 * J[0]) : Mat(J[0] + J[1]);
}

Mat SpinDensities::both(const Mat &J) const {
  return restricted() ? J : Mat(J.replicate(2, 1));
}

Mat SpinDensities::stacked(const MatList &K) const {
  if (restricted())
    return K[0];
  Mat result(2 * K[0].rows(), K[0].cols());
  result << K[0], K[1];
  return result;
}

MatList SpinDensities::occupied(const MolecularOrbitals &mo) {
  // Unrestricted orbitals are padded to the same number for both spins.
  auto trimmed = [](const Mat &C) {
    Eigen::Index n = C.cols();
    while (n > 0 && C.col(n - 1).isZero(0.0))
      n--;
    return Mat(C.leftCols(n));
  };
  if (mo.kind == SpinorbitalKind::Restricted)
    return {trimmed(mo.Cocc)};
  return {trimmed(block::a(mo.Cocc)), trimmed(block::b(mo.Cocc))};
}

IntegralLibrary integral_library_from_name(const std::string &name) {
  if (name == "libcint")
    return IntegralLibrary::Libcint;
  if (name == "emint")
    return IntegralLibrary::Emint;
  if (name == "emint-gpu")
    return IntegralLibrary::EmintGPU;
  throw std::invalid_argument("unknown integral library '" + name +
                              "': expected libcint, emint or emint-gpu");
}

std::string integral_library_name(IntegralLibrary library) {
  switch (library) {
  case IntegralLibrary::Emint:
    return "emint";
  case IntegralLibrary::EmintGPU:
    return "emint-gpu";
  default:
    return "libcint";
  }
}

namespace {

void require_available(IntegralLibrary library) {
  if (library == IntegralLibrary::Libcint)
    return;
#ifdef OCC_HAVE_EMINT
  if (library == IntegralLibrary::EmintGPU)
    emint::require_gpu();
#else
  throw std::runtime_error("this build of occ does not include emint "
                           "(configure with -DOCC_USE_EMINT=ON)");
#endif
}

/// What goes with a library besides its integrals.
void install(IntegralLibrary library) {
  require_available(library);
#ifdef OCC_HAVE_EMINT
  if (library == IntegralLibrary::EmintGPU)
    core::set_eigensolver(emint::gpu_eigh, emint::gpu_eigh_min_size);
  else
    core::set_eigensolver({});
#endif
}

std::atomic<IntegralLibrary> &current_library() {
  static std::atomic<IntegralLibrary> library = [] {
    const char *name = std::getenv("OCC_INTEGRALS");
    const auto initial = name && *name ? integral_library_from_name(name)
                                       : IntegralLibrary::Libcint;
    install(initial);
    return initial;
  }();
  return library;
}

} // namespace

IntegralLibrary integral_library() { return current_library(); }

void set_integral_library(IntegralLibrary library) {
  auto &current = current_library();
  install(library);
  current = library;
}

std::unique_ptr<IntegralBackend>
make_integral_backend(const gto::AOBasis &basis) {
  const IntegralLibrary library = integral_library();
  if (library == IntegralLibrary::Libcint || basis.nbf() == 0)
    return nullptr;
#ifdef OCC_HAVE_EMINT
  return emint::make_backend(basis, library == IntegralLibrary::EmintGPU);
#else
  return nullptr;
#endif
}

} // namespace occ::qm
