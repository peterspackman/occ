#pragma once
#include <occ/core/linear_algebra.h>
#include <occ/gto/gto.h>
#include <occ/qm/spinorbital.h>
#include <occ/qm/wavefunction.h>

namespace occ::density {
using occ::qm::SpinorbitalKind;

constexpr int num_components(int deriv_order) {
  switch (deriv_order) {
  case 0:
    return 1;
  case 1:
    return 4;
  case 2:
    return 6;
  default:
    return 1;
  }
}

template <size_t max_derivative,
          SpinorbitalKind spinorbital_kind = SpinorbitalKind::Restricted>
void evaluate_density(MatConstRef D, const occ::gto::GTOValues &gto_values,
                      MatRef rho);

template <>
void evaluate_density<0, SpinorbitalKind::Restricted>(
    MatConstRef D, const occ::gto::GTOValues &gto_values, MatRef rho);

template <>
void evaluate_density<1, SpinorbitalKind::Restricted>(
    MatConstRef D, const occ::gto::GTOValues &gto_values, MatRef rho);

template <>
void evaluate_density<2, SpinorbitalKind::Restricted>(
    MatConstRef D, const occ::gto::GTOValues &gto_values, MatRef rho);

template <>
void evaluate_density<0, SpinorbitalKind::Unrestricted>(
    MatConstRef D, const occ::gto::GTOValues &gto_values, MatRef rho);

template <>
void evaluate_density<1, SpinorbitalKind::Unrestricted>(
    MatConstRef D, const occ::gto::GTOValues &gto_values, MatRef rho);

template <>
void evaluate_density<2, SpinorbitalKind::Unrestricted>(
    MatConstRef D, const occ::gto::GTOValues &gto_values, MatRef rho);

/**
 * Signed orbital amplitudes psi_i(r) = sum_mu C(mu, i) phi_mu(r) for each
 * column of C, returned as an (npoints x ncols) matrix.
 *
 * Uses the same AO values as the density evaluation, so the occupation
 * weighted sum of psi_i^2 reproduces evaluate_density. Points are processed
 * in parallel blocks, so memory stays bounded for large grids.
 */
Mat evaluate_orbitals_on_grid(const occ::gto::AOBasis &basis, MatConstRef C,
                              const occ::Mat3N &points);

template <size_t max_derivative,
          SpinorbitalKind spinorbital_kind = SpinorbitalKind::Restricted>
Mat evaluate_density(const Mat &D, const occ::gto::GTOValues &gto_values) {
  const auto npt = gto_values.phi.rows();
  if constexpr (spinorbital_kind == SpinorbitalKind::Restricted) {
    occ::Mat rho(npt, num_components(max_derivative));
    evaluate_density<max_derivative, spinorbital_kind>(D, gto_values, rho);
    return rho;
  } else {
    occ::Mat rho(2 * npt, num_components(max_derivative));
    evaluate_density<max_derivative, spinorbital_kind>(D, gto_values, rho);
    return rho;
  }
}

template <size_t max_derivative,
          SpinorbitalKind spinorbital_kind = SpinorbitalKind::Restricted>
Mat evaluate_density_on_grid(const qm::AOBasis &basis, const Mat &D,
                             const occ::Mat &grid_pts) {
  auto gto_values = occ::gto::evaluate_basis(basis, grid_pts, max_derivative);
  return evaluate_density<max_derivative, spinorbital_kind>(D, gto_values);
}

/// rho = 2 sum_i |psi_i|^2 from the OCCUPIED orbitals, rather than
/// diag(phi D phi^T) from the density matrix.
///
/// Mathematically identical for a restricted determinant (D = Cocc Cocc^T) but
/// O(npts * nbf * nocc) instead of O(npts * nbf^2). That ratio is the point:
/// nocc is set by the molecule and nbf by the basis, so the saving grows with
/// basis quality -- 34 against 180 for naphthalene/def2-svp, 34 against 358 at
/// def2-tzvp.
///
/// Worth having because the gemm, not the basis evaluation, dominates here:
/// doubling nbf (def2-svp -> def2-tzvp, same molecule) costs 3.18x, against
/// 1.99x if it were linear in nbf and 3.96x if purely quadratic.
inline Mat density_from_occupied(const qm::MolecularOrbitals &mo,
                                 const occ::gto::GTOValues &gto_values) {
  const Mat psi = gto_values.phi * mo.Cocc;
  Mat rho(gto_values.phi.rows(), 1);
  rho.col(0) = 2.0 * psi.array().square().rowwise().sum();
  return rho;
}

template <size_t max_derivative>
Mat evaluate_density_on_grid(const qm::Wavefunction &wfn,
                             const occ::Mat &grid_pts) {
  constexpr auto R = SpinorbitalKind::Restricted;
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;

  auto gto_values =
      occ::gto::evaluate_basis(wfn.basis, grid_pts, max_derivative);
  switch (wfn.mo.kind) {
  case R:
    // Only for the value itself: the derivative forms reuse Dphi across all
    // four components, so the density-matrix route is the right one there.
    if constexpr (max_derivative == 0) {
      if (wfn.mo.Cocc.rows() == gto_values.phi.cols() &&
          wfn.mo.Cocc.cols() > 0 &&
          static_cast<size_t>(wfn.mo.Cocc.cols()) == wfn.mo.n_alpha)
        return density_from_occupied(wfn.mo, gto_values);
    }
    return evaluate_density<max_derivative, R>(wfn.mo.D * 2, gto_values);
  case U:
    return evaluate_density<max_derivative, U>(wfn.mo.D * 2, gto_values);
  case G:
    break;
  }
  throw std::runtime_error("Invalid spinorbital kind (general)");
}

inline Mat evaluate_density_on_grid(const qm::Wavefunction &wfn,
                                    const occ::Mat &grid_points,
                                    int derivatives = 0) {
  switch (derivatives) {
  case 0:
    return evaluate_density_on_grid<0>(wfn, grid_points);
  case 1:
    return evaluate_density_on_grid<1>(wfn, grid_points);
  case 2:
    return evaluate_density_on_grid<2>(wfn, grid_points);
  default:
    throw std::runtime_error("Can only evaluate density up to 2nd derivatives");
  }
}

/**
 * @brief Density on a point block with per-block shell screening.
 *
 * The unscreened path evaluates every basis function at every point, including
 * points where the Gaussian is ~1e-40. That is wasted memory traffic, which is
 * the binding constraint here -- collocation on a grid is bandwidth-bound, so
 * skipping shells helps where dropping flops does not.
 *
 * Same idea the DFT XC build already uses (occ::dft, `xc_screening_threshold`):
 * keep only shells whose decay radius reaches the block's bounding sphere, run
 * on the packed (npts x nbf_local) matrices, and let nbf_local approach a
 * constant as the molecule grows while nbf does not. This exposes it for
 * anything evaluating a density on a grid rather than only the XC path.
 *
 * Combined with the occupied-MO form, so the inner product is
 * nbf_local x nocc rather than nbf x nbf.
 *
 * `shell_extents` comes from occ::gto::evaluate_decay_cutoff and is a property
 * of the basis, not the block -- hoist it out of any loop over blocks. The
 * threshold is a tolerance on |phi|, so it trades accuracy for speed: 1e-12 is
 * conservative enough to be numerically invisible.
 *
 * Restricted only, value only. Anything else falls back to the dense path,
 * because the derivative forms share Dphi across components and unrestricted
 * needs both spin blocks.
 */
inline Mat evaluate_density_on_grid_screened(const qm::Wavefunction &wfn,
                                             Mat3NConstRef grid_pts,
                                             const Vec &shell_extents) {
  const auto &basis = wfn.basis;
  const auto &shells = basis.shells();
  const auto &first_bf = basis.first_bf();
  const size_t nsh = basis.nsh();

  const bool can_screen =
      wfn.mo.kind == SpinorbitalKind::Restricted &&
      wfn.mo.Cocc.rows() == static_cast<Eigen::Index>(basis.nbf()) &&
      wfn.mo.Cocc.cols() > 0 &&
      shell_extents.size() == static_cast<Eigen::Index>(nsh);
  if (!can_screen)
    return evaluate_density_on_grid<0>(wfn, Mat(grid_pts));

  // Bounding sphere of the block. Cheap, and the looser it is the more shells
  // survive -- correctness never depends on it being tight.
  const Vec3 centre = grid_pts.rowwise().mean();
  double radius = 0.0;
  for (Eigen::Index p = 0; p < grid_pts.cols(); p++)
    radius = std::max(radius, (grid_pts.col(p) - centre).norm());

  std::vector<int> keep;
  keep.reserve(nsh);
  Eigen::Index nbf_local = 0;
  for (size_t sh = 0; sh < nsh; sh++) {
    const double d = (shells[sh].origin - centre).norm() - radius;
    if (d < shell_extents(sh)) {
      keep.push_back(static_cast<int>(sh));
      nbf_local += static_cast<Eigen::Index>(shells[sh].size());
    }
  }
  if (keep.empty()) {
    // Every shell is negligible over this block: the density is zero there, and
    // saying so costs nothing rather than evaluating a basis to prove it.
    return Mat::Zero(grid_pts.cols(), 1);
  }
  if (keep.size() == nsh)
    return evaluate_density_on_grid<0>(wfn, Mat(grid_pts));

  const auto gto_local =
      occ::gto::evaluate_basis_subset(basis, grid_pts, 0, keep);

  // Gather the occupied coefficients for the surviving basis functions. `keep`
  // is ascending, so this matches evaluate_basis_subset's packed layout.
  Mat cocc_local(nbf_local, wfn.mo.Cocc.cols());
  Eigen::Index row = 0;
  for (int sh : keep) {
    const Eigen::Index n = static_cast<Eigen::Index>(shells[sh].size());
    cocc_local.middleRows(row, n) = wfn.mo.Cocc.middleRows(first_bf[sh], n);
    row += n;
  }

  const Mat psi = gto_local.phi * cocc_local;
  Mat rho(grid_pts.cols(), 1);
  rho.col(0) = 2.0 * psi.array().square().rowwise().sum();
  return rho;
}


} // namespace occ::density
