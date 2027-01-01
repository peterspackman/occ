#include <algorithm>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <unistd.h>
#endif
#include <Eigen/Cholesky>
#include "detail/df_kernels.h"

namespace occ::qm {

using ShellPairList = std::vector<std::vector<size_t>>;
using ShellList = std::vector<gto::Shell>;
using AtomList = std::vector<occ::core::Atom>;
using ShellKind = gto::Shell::Kind;
using Op = cint::Operator;
using IntegralResult = IntegralEngine::IntegralResult<3>;

IntegralEngineDF::IntegralEngineDF(const AtomList &atoms, const ShellList &ao,
                                   const ShellList &df)
    : m_ao_engine(atoms, ao), m_aux_engine(atoms, df) {
  m_ao_engine.set_auxiliary_basis(df, false);
  occ::timing::start(occ::timing::category::df);
  // don't use the shellpair list for this, results in
  // issues with positive-definiteness
  occ::log::debug("Computing V = (P|Q) in df basis");
  Mat V = m_aux_engine.one_electron_operator(Op::coulomb,
                                             false); // V = (P|Q) in df basis
  occ::timing::stop(occ::timing::category::df);

  m_V_diag_sqrt = V.diagonal().array().sqrt();
  occ::timing::start(occ::timing::category::la);
  occ::log::debug("Factorizing the Coulomb metric V");
  V_LLt.compute(V);
  if (!V_LLt.uses_cholesky()) {
    // Reached the eigendecomposition fallback: the results are still correct,
    // but the auxiliary basis is a poor fit for this geometry and says so.
    const double min_diag = V.diagonal().minCoeff();
    const double max_diag = V.diagonal().maxCoeff();
    occ::log::warn(
        "Coulomb metric is not positive definite for this auxiliary basis; "
        "using an eigendecomposition\n"
        "  Auxiliary basis size: {} functions ({} vectors discarded)\n"
        "  Diagonal range: [{:.2e}, {:.2e}]\n"
        "Suggestions:\n"
        "  - Try a different auxiliary basis (e.g., def2-universal-jkfit)\n"
        "  - If using --df-basis=auto, try a looser threshold "
        "(--df-auto-threshold=1e-3)\n"
        "  - Check for near-linear dependencies in the molecular geometry",
        V.rows(), V_LLt.num_discarded(), min_diag, max_diag);
  }
  m_V_LLt_full = V_LLt;
  occ::timing::stop(occ::timing::category::la);
  if (const auto *backend = m_ao_engine.backend())
    m_fitted = backend->fitted(m_aux_engine.aobasis());
}

// Added to the diagonal of the attenuated metric, relative to its largest
// element (see set_range_separated_omega).
constexpr double long_range_metric_ridge = 1e-7;

FittedBackend::Options
IntegralEngineDF::fitted_options(double response_tolerance) const {
  using Store = FittedBackend::Options::Store;
  return {{m_omega, m_precision},
          m_omega == 0.0 ? 0.0 : long_range_metric_ridge,
          m_policy == Policy::Direct   ? Store::Direct
          : m_policy == Policy::Stored ? Store::Stored
                                       : Store::Choose,
          m_integral_store_memory_limit,
          response_tolerance};
}

void IntegralEngineDF::set_coulomb_method(CoulombMethod method) {
  if (method == CoulombMethod::SplitRIJ &&
      !SplitRIJ::supports(m_ao_engine.aobasis(), m_ao_engine.auxbasis())) {
    occ::log::warn("Split-RI-J does not support these basis sets (AO l <= 4, "
                   "auxiliary l <= 6); using the 3-centre RI-J build");
    method = CoulombMethod::Traditional;
  }
  m_coulomb_method = method;
  // Reset SplitRIJ if switching away from it
  if (method != CoulombMethod::SplitRIJ) {
    m_split_rij.reset();
  }
}

Mat IntegralEngineDF::build_b_direct(Eigen::Ref<const Mat> C_left,
                                     Eigen::Ref<const Mat> C_right) const {
  // Integral-direct density-fitting B tensor:
  //   B(i*nR + a, P) = Σ_μν C_left(μ,i) C_right(ν,a) (μν|P)
  // computed by streaming the 3-center integrals (no dense (μν|P) store). The
  // kernel parallelizes over auxiliary shells, so each thread writes a disjoint
  // set of B columns — no thread-local accumulation needed.
  const Eigen::Index nL = C_left.cols();
  const Eigen::Index nR = C_right.cols();
  const Eigen::Index naux = static_cast<Eigen::Index>(m_aux_engine.nbf());

  Mat B = Mat::Zero(nL * nR, naux);

  auto lambda = [&](const IntegralResult &args) {
    const Eigen::Index nmu = args.dims[0];
    const Eigen::Index nnu = args.dims[1];
    const Eigen::Index nP = args.dims[2];
    const auto Cl_mu = C_left.middleRows(args.bf[0], nmu);  // nmu x nL
    const auto Cr_nu = C_right.middleRows(args.bf[1], nnu); // nnu x nR
    const bool offdiag = (args.bf[0] != args.bf[1]);
    const auto Cl_nu = C_left.middleRows(args.bf[1], nnu);
    const auto Cr_mu = C_right.middleRows(args.bf[0], nmu);

    for (Eigen::Index pp = 0; pp < nP; ++pp) {
      Eigen::Map<const Mat> M(args.buffer + pp * nmu * nnu, nmu, nnu); // μ x ν
      Eigen::Map<Mat> Bview(B.col(args.bf[2] + pp).data(), nR, nL);    // a x i
      // (μν|P) contribution
      Bview.noalias() += Cr_nu.transpose() * (M.transpose() * Cl_mu);
      // (νμ|P) contribution (canonical shellpairs only store μ≥ν)
      if (offdiag)
        Bview.noalias() += Cr_mu.transpose() * (M * Cl_nu);
    }
  };

  occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
  if (m_ao_engine.is_spherical()) {
    detail::compute_three_center_integrals_tbb<ShellKind::Spherical>(
        lambda, m_ao_engine.env(), m_ao_engine.aobasis(),
        m_ao_engine.auxbasis(), m_ao_engine.shellpairs(), opt);
  } else {
    detail::compute_three_center_integrals_tbb<ShellKind::Cartesian>(
        lambda, m_ao_engine.env(), m_ao_engine.aobasis(),
        m_ao_engine.auxbasis(), m_ao_engine.shellpairs(), opt);
  }
  return B;
}

Mat IntegralEngineDF::exchange(const MolecularOrbitals &mo) {
  const auto densities = fitted() ? SpinDensities::from(mo) : std::nullopt;
  if (densities) {
    occ::timing::start(occ::timing::category::df);
    const auto K =
        fitted()->exchange(SpinDensities::occupied(mo), fitted_options());
    occ::timing::stop(occ::timing::category::df);
    if (K)
      return densities->stacked(*K);
  }
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;
  // Exchange contracts every pair with every occupied orbital, so a partial
  // store would need the remainder's integrals for all of them: it stays
  // direct then, and only J uses what is stored.
  if (ensure_complete_store_for_exchange())
    return packed_exchange(mo);
  if (m_ao_engine.is_spherical()) {
    occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
    switch (mo.kind) {
    default: // Restricted
      return detail::direct_exchange_operator_kernel_r<ShellKind::Spherical>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case U:
      return detail::direct_exchange_operator_kernel_u<ShellKind::Spherical>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case G:
      return detail::direct_exchange_operator_kernel_g<ShellKind::Spherical>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    }
  } else {
    occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
    switch (mo.kind) {
    default: // Restricted
      return detail::direct_exchange_operator_kernel_r<ShellKind::Cartesian>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case U:
      return detail::direct_exchange_operator_kernel_u<ShellKind::Cartesian>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case G:
      return detail::direct_exchange_operator_kernel_g<ShellKind::Cartesian>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    }
  }
}

Mat IntegralEngineDF::coulomb(const MolecularOrbitals &mo) {
  const auto densities = fitted() ? SpinDensities::from(mo) : std::nullopt;
  if (densities) {
    occ::timing::start(occ::timing::category::df);
    const auto J = fitted()->coulomb({densities->total()}, fitted_options());
    occ::timing::stop(occ::timing::category::df);
    if (J)
      return densities->both((*J)[0]);
  }
  // Split-RI-J when asked for, and under `Choose` whenever the complete
  // 3-centre store would not fit: its Hermite-space contraction is about
  // twice as fast as the direct 3-centre build, and a partial store leaves
  // most pairs on the direct path anyway.
  const bool split =
      m_coulomb_method == CoulombMethod::SplitRIJ ||
      (m_policy == Policy::Choose && m_omega == 0.0 &&
       SplitRIJ::supports(m_ao_engine.aobasis(), m_ao_engine.auxbasis()) &&
       (m_packed.built() ? !m_packed.complete()
                         : packed_storage_bytes() >
                               m_integral_store_memory_limit));
  if (split) {
    // Lazy-initialize SplitRIJ engine
    if (!m_split_rij) {
      if (m_coulomb_method != CoulombMethod::SplitRIJ)
        occ::log::info("Coulomb  (J): Split-RI-J, as the 3-centre integrals "
                       "do not fit the {:.0f} MiB store",
                       m_integral_store_memory_limit / 1048576.0);
      m_split_rij = std::make_unique<SplitRIJ>(
          m_ao_engine.aobasis(), m_ao_engine.auxbasis(),
          m_ao_engine.shellpairs(), m_ao_engine.schwarz(), m_V_LLt_full,
          m_V_diag_sqrt);
    }
    // Split-RI-J doesn't compute (μν|P) integrals - no stored/direct mode
    return m_split_rij->coulomb(mo);
  }

  // Traditional RI-J path
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;
  if (use_stored_integrals() && ensure_packed_store())
    return packed_coulomb(mo);
  if (m_ao_engine.is_spherical()) {
    occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
    switch (mo.kind) {
    default: // Restricted
      return detail::direct_coulomb_operator_kernel_r<ShellKind::Spherical>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case U:
      return detail::direct_coulomb_operator_kernel_u<ShellKind::Spherical>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case G:
      return detail::direct_coulomb_operator_kernel_g<ShellKind::Spherical>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    }
  } else {
    occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
    switch (mo.kind) {
    default: // Restricted
      return detail::direct_coulomb_operator_kernel_r<ShellKind::Cartesian>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case U:
      return detail::direct_coulomb_operator_kernel_u<ShellKind::Cartesian>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case G:
      return detail::direct_coulomb_operator_kernel_g<ShellKind::Cartesian>(
          m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    }
  }
}

JKPair IntegralEngineDF::coulomb_and_exchange(const MolecularOrbitals &mo) {
  if (fitted() && mo.kind != SpinorbitalKind::General)
    return {coulomb(mo), exchange(mo)};
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;
  // A partial store only helps J; K would then recompute every integral
  // anyway, so the fused direct kernel, which computes each once for both, is
  // cheaper than semi-direct J plus direct K.
  if (ensure_complete_store_for_exchange())
    return {coulomb(mo), exchange(mo)};
  if (m_ao_engine.is_spherical()) {
    occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
    switch (mo.kind) {
    default: // Restricted
      return detail::direct_coulomb_and_exchange_operator_kernel_r<
          ShellKind::Spherical>(m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case U:
      return detail::direct_coulomb_and_exchange_operator_kernel_u<
          ShellKind::Spherical>(m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case G:
      return detail::direct_coulomb_and_exchange_operator_kernel_g<
          ShellKind::Spherical>(m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    }
  } else {
    occ::qm::cint::Optimizer opt(m_ao_engine.env(), Op::coulomb, 3);
    switch (mo.kind) {
    default:
      return detail::direct_coulomb_and_exchange_operator_kernel_r<
          ShellKind::Cartesian>(m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case U:
      return detail::direct_coulomb_and_exchange_operator_kernel_u<
          ShellKind::Cartesian>(m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    case G:
      return detail::direct_coulomb_and_exchange_operator_kernel_g<
          ShellKind::Cartesian>(m_ao_engine, m_aux_engine, mo, V_LLt, opt);
    }
  }
}

Mat IntegralEngineDF::fock_operator(const MolecularOrbitals &mo) {
  auto [J, K] = coulomb_and_exchange(mo);
  J.noalias() -= K;
  return J;
}

namespace {

// The Coulomb contribution of the shell pairs the packed store left out:
// with x null it adds g(P,c) = sum D_c(μ,ν) (μν|P) over them, else it adds
// J_c(μ,ν) = sum_P (μν|P) x(P,c) into J.
template <ShellKind kind>
void unstored_coulomb(IntegralEngine &engine, const ShellPairList &pairs,
                      const std::vector<Mat> &D, Mat &g, const Mat *x,
                      std::vector<Mat> &J) {
  const size_t nc = D.size(), nbf = engine.nbf(),
               naux = engine.auxbasis().nbf();
  occ::parallel::thread_local_storage<Mat> g_local(
      [&]() { return Mat::Zero(naux, nc); });
  occ::parallel::thread_local_storage<std::vector<Mat>> J_local(
      [&]() { return std::vector<Mat>(x ? nc : 0, Mat::Zero(nbf, nbf)); });
  auto f = [&](const IntegralResult &args) {
    const bool offdiag = args.bf[0] != args.bf[1];
    const size_t n = size_t(args.dims[0]) * args.dims[1];
    for (int P = 0; P < args.dims[2]; P++) {
      Eigen::Map<const Mat> M(args.buffer + P * n, args.dims[0], args.dims[1]);
      const size_t r = args.bf[2] + P;
      for (size_t c = 0; c < nc; c++) {
        if (x) {
          auto &Jc = J_local.local()[c];
          Jc.block(args.bf[0], args.bf[1], args.dims[0], args.dims[1]) +=
              (*x)(r, c) * M;
          if (offdiag)
            Jc.block(args.bf[1], args.bf[0], args.dims[1], args.dims[0]) +=
                (*x)(r, c) * M.transpose();
          continue;
        }
        double v =
            (D[c].block(args.bf[0], args.bf[1], args.dims[0], args.dims[1])
                 .array() *
             M.array())
                .sum();
        if (offdiag)
          v += (D[c].block(args.bf[1], args.bf[0], args.dims[1], args.dims[0])
                    .array() *
                M.transpose().array())
                   .sum();
        g_local.local()(r, c) += v;
      }
    }
  };
  cint::Optimizer opt(engine.env(), Op::coulomb, 3);
  detail::compute_three_center_integrals_tbb<kind>(
      f, engine.env(), engine.aobasis(), engine.auxbasis(), pairs, opt);
  if (x) {
    for (const auto &local : J_local)
      for (size_t c = 0; c < nc; c++)
        J[c] += local[c];
  } else {
    for (const auto &local : g_local)
      g += local;
  }
}

} // namespace

void IntegralEngineDF::build_packed_store(size_t max_bytes) {
  // Only ever the full Coulomb operator (see `use_stored_integrals`), so the
  // metric folded in is the omega = 0 one whatever is active
  occ::timing::start(occ::timing::category::df);
  m_packed.build(m_ao_engine, m_V_LLt_full, max_bytes);
  occ::timing::stop(occ::timing::category::df);
}

bool IntegralEngineDF::ensure_packed_store() {
  if (!m_packed.built())
    build_packed_store(m_policy == Policy::Stored
                           ? PackedDFStore::unlimited
                           : m_integral_store_memory_limit);
  return !m_packed.empty();
}

size_t IntegralEngineDF::default_integral_store_memory_limit() {
  constexpr size_t MiB = 1024 * 1024;
#ifdef __EMSCRIPTEN__
  return 128 * MiB;
#else
  size_t physical = 0;
#if defined(_WIN32)
  MEMORYSTATUSEX status;
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status))
    physical = static_cast<size_t>(status.ullTotalPhys);
#else
  const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page > 0)
    physical = static_cast<size_t>(pages) * static_cast<size_t>(page);
#endif
  return std::clamp(physical / 8, 512 * MiB, 8192 * MiB);
#endif
}

bool IntegralEngineDF::ensure_complete_store_for_exchange() {
  if (!use_stored_integrals())
    return false;
  if (!m_packed.built() && m_policy == Policy::Choose &&
      packed_storage_bytes() > m_integral_store_memory_limit) {
    if (!m_reported_direct_exchange) {
      occ::log::warn("Exchange (K): the 3-centre integrals ({:.0f} MiB) do "
                     "not fit the {:.0f} MiB store, so they are recomputed "
                     "every iteration; raise --df-max-memory to store them",
                     packed_storage_bytes() / 1048576.0,
                     m_integral_store_memory_limit / 1048576.0);
      m_reported_direct_exchange = true;
    }
    return false;
  }
  return ensure_packed_store() && m_packed.complete();
}

bool IntegralEngineDF::ensure_complete_packed_store(size_t max_bytes) {
  if (m_packed.complete())
    return true;
  if (m_omega != 0.0 || packed_storage_bytes() > max_bytes)
    return false;
  build_packed_store(PackedDFStore::unlimited);
  return true;
}

Mat IntegralEngineDF::packed_coulomb(const MolecularOrbitals &mo) {
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;
  occ::timing::start(occ::timing::category::df);
  std::vector<Mat> D;
  switch (mo.kind) {
  default:
    D = {mo.D};
    break;
  case U:
    D = {block::a(mo.D) + block::b(mo.D)};
    break;
  case G:
    // both diagonal blocks see the field of the whole density
    D = {block::aa(mo.D) + block::bb(mo.D)};
    break;
  }
  Mat g = m_packed.contract(D);
  const bool partial = !m_packed.complete();
  std::vector<Mat> unused;
  const bool spherical = m_ao_engine.is_spherical();
  if (partial) {
    if (spherical)
      unstored_coulomb<ShellKind::Spherical>(m_ao_engine, m_packed.unstored(),
                                             D, g, nullptr, unused);
    else
      unstored_coulomb<ShellKind::Cartesian>(m_ao_engine, m_packed.unstored(),
                                             D, g, nullptr, unused);
  }
  // A complete store is folded and already carries L^-1: its g is
  // L^-1 (μν|P) D, and expanding with it again applies L^-T, so V^-1 is
  // complete
  const Mat x = partial ? Mat(V_LLt.solve(g)) : g;
  std::vector<Mat> J = m_packed.expand(x);
  if (partial) {
    if (spherical)
      unstored_coulomb<ShellKind::Spherical>(m_ao_engine, m_packed.unstored(),
                                             D, g, &x, J);
    else
      unstored_coulomb<ShellKind::Cartesian>(m_ao_engine, m_packed.unstored(),
                                             D, g, &x, J);
  }
  occ::timing::stop(occ::timing::category::df);
  const size_t nbf = m_ao_engine.nbf();
  switch (mo.kind) {
  default:
    return 2 * J[0];
  case U: {
    Mat result(2 * nbf, nbf);
    block::a(result) = 2 * J[0];
    block::b(result) = 2 * J[0];
    return result;
  }
  case G: {
    Mat result = Mat::Zero(2 * nbf, 2 * nbf);
    block::aa(result) = 2 * J[0];
    block::bb(result) = 2 * J[0];
    return result;
  }
  }
}

Mat IntegralEngineDF::packed_exchange(const MolecularOrbitals &mo) {
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;
  occ::timing::start(occ::timing::category::df);
  const size_t nbf = m_ao_engine.nbf();
  Mat result;
  switch (mo.kind) {
  default:
    result = m_packed.exchange({mo.Cocc}, {{0, 0}})[0];
    break;
  case U: {
    const auto K = m_packed.exchange(
        {Mat(block::a(mo.Cocc)), Mat(block::b(mo.Cocc))}, {{0, 0}, {1, 1}});
    result = Mat(2 * nbf, nbf);
    block::a(result) = K[0];
    block::b(result) = K[1];
    break;
  }
  case G: {
    const auto K =
        m_packed.exchange({Mat(block::a(mo.Cocc)), Mat(block::b(mo.Cocc))},
                          {{0, 0}, {1, 1}, {0, 1}});
    // K[2] = sum_P (B_P C_a)(B_P C_b)^T is the alpha-row, beta-column block,
    // which is block::ba; K_ab is its transpose
    result = Mat(2 * nbf, 2 * nbf);
    block::aa(result) = K[0];
    block::bb(result) = K[1];
    block::ba(result) = K[2];
    block::ab(result) = K[2].transpose();
    break;
  }
  }
  occ::timing::stop(occ::timing::category::df);
  return result;
}

void IntegralEngineDF::set_range_separated_omega(double omega) {
  if (omega == m_omega)
    return;
  m_ao_engine.set_range_separated_omega(omega);
  m_aux_engine.set_range_separated_omega(omega);
  // The fitting metric must use the same operator as the 3-centre integrals:
  // for the long-range exchange that is (P|erf(omega r)/r|Q), not (P|1/r|Q).
  // Keep the full-Coulomb factorization so switching omega back is free.
  if (omega == 0.0) {
    V_LLt = m_V_LLt_full;
  } else if (omega == m_lr_omega) {
    V_LLt = m_V_LLt_lr; // cached: the SCF toggles omega on every Fock build
  } else {
    occ::timing::start(occ::timing::category::df);
    Mat V = m_aux_engine.one_electron_operator(Op::coulomb, false);
    occ::timing::stop(occ::timing::category::df);
    occ::timing::start(occ::timing::category::la);
    // (P|erf(omega r)/r|Q) is far more ill-conditioned than (P|1/r|Q): the
    // attenuated kernel damps the high-exponent auxiliary functions, so a
    // JK-fitting basis is close to linearly dependent under it. CoulombMetric
    // drops the resulting near-null space.
    // Regularised rather than truncated: (V + lambda I)^-1 is smooth in the
    // geometry, so dW = -W dV W holds exactly and the RI-K derivatives
    // differentiate the energy actually computed, whereas a pseudo-inverse
    // over a truncated eigenspace rotates with the geometry. lambda = 1e-7 of
    // the largest diagonal moves the wB97X/def2-SVP water energy by
    // 8e-7 Eh, well inside the fitting error.
    V.diagonal().array() += long_range_metric_ridge * V.diagonal().maxCoeff();
    V_LLt.compute(V);
    occ::timing::stop(occ::timing::category::la);
    if (!V_LLt.uses_cholesky())
      occ::log::debug("Long-range Coulomb metric (omega = {}) is near-singular, "
                      "as expected: discarded {} of {} auxiliary vectors",
                      omega, V_LLt.num_discarded(), V.rows());
    m_V_LLt_lr = V_LLt;
    m_lr_omega = omega;
  }
  m_omega = omega;
}

void IntegralEngineDF::set_precision(double precision) {
  // the shell-pair screen, and with it the stored pairs, depend on it
  if (precision != m_precision)
    m_packed.clear();
  m_precision = precision;
  m_ao_engine.set_precision(precision);
  m_aux_engine.set_precision(precision);
}

} // namespace occ::qm
