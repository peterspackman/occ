#pragma once
#include <occ/core/linear_algebra.h>
#include <occ/dft/functional.h>
#include <occ/gto/gto.h>
#include <occ/qm/spinorbital.h>

namespace occ::dft {

/// Columns of potential_factors for a density derivative order.
constexpr int num_potential_factors(int derivative_order) {
  return derivative_order == 0 ? 1 : derivative_order == 1 ? 4 : 5;
}

/// The factors c of the points in the potential matrix of each spin,
///
///   V_xc = H + H^T,
///   H = phi^T (c_0 phi + c_1 phi_x + c_2 phi_y + c_3 phi_z)
///       + phi_x^T c_4 phi_x + phi_y^T c_4 phi_y + phi_z^T c_4 phi_z,
///
/// with the terms from c_1 for GGAs and c_4 for meta-GGAs, one block of rows
/// per spin. They are linear in `res`, which has the quadrature weights. Adds
/// the energy.
template <occ::qm::SpinorbitalKind spinorbital_kind, int derivative_order>
Mat potential_factors(const DensityFunctional::Result &res, MatConstRef rho,
                      double &energy);

/// H for one spin's rows of the factors.
template <int derivative_order>
void potential_half(const occ::gto::GTOValues &gto_vals, MatConstRef factors,
                    MatRef H);

} // namespace occ::dft
