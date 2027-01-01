#pragma once
#include <occ/core/eigh.h>
#include <occ/qm/integral_backend.h>

namespace occ::qm::emint {

/// Throws if there is no GPU that emint can use.
void require_gpu();

/// Eigenvalues and eigenvectors from the GPU, or nothing if it fails.
std::optional<core::SymmetricEigenResult> gpu_eigh(const Mat &A);
/// Rows from which that is faster than one CPU thread.
inline constexpr Eigen::Index gpu_eigh_min_size = 300;

std::unique_ptr<IntegralBackend> make_backend(const gto::AOBasis &basis,
                                              bool gpu);

} // namespace occ::qm::emint
