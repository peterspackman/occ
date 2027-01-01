#pragma once
#include <occ/qm/integral_backend.h>

namespace occ::qm::emint {

/// Throws if there is no GPU that emint can use.
void require_gpu();

std::unique_ptr<IntegralBackend> make_backend(const gto::AOBasis &basis,
                                              bool gpu);

} // namespace occ::qm::emint
