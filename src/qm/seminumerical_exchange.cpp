#include <Eigen/Cholesky>
#include <fmt/core.h>
#include <occ/core/log.h>
#include <occ/core/parallel.h>
#include <occ/core/timings.h>
#include <occ/qm/seminumerical_exchange.h>
#include <occ/numint/spatial_grid_hierarchy.h>
#include <occ/gto/gto.h>
#include <occ/ints/boys.h>
#include "detail/cosx_contract.h"
#include "detail/cosx_grid.h"

namespace occ::qm::cosx {

using ShellPairList = std::vector<std::vector<size_t>>;
using ShellList = std::vector<gto::Shell>;
using AtomList = std::vector<occ::core::Atom>;
using ShellKind = gto::Shell::Kind;
using Op = qm::cint::Operator;
using Buffer = std::vector<double>;
using IntegralResult = qm::IntegralEngine::IntegralResult<3>;

// Compute bounding sphere for a batch of grid points
// pts_block is a 3 x N matrix where each column is a grid point
GridBatchInfo compute_batch_info(Eigen::Ref<const occ::Mat3N> pts_block) {
    GridBatchInfo info;
    info.center = pts_block.rowwise().mean();
    info.radius =
        (pts_block.colwise() - info.center).colwise().norm().maxCoeff();
    return info;
}

// Screen shell pairs based on distance from grid batch
// Returns indices of shell pairs that should be evaluated
// screening_extents: shell extents calculated with looser threshold for screening
ScreenedShellPairs screen_shell_pairs(
    const GridBatchInfo &batch,
    const std::vector<occ::gto::Shell> &shells,
    const Vec &screening_extents,
    double margin
) {
    ScreenedShellPairs result;
    const size_t nshells = shells.size();

    // Precompute which shells are "near" the batch
    std::vector<bool> shell_is_near(nshells);
    for (size_t s = 0; s < nshells; ++s) {
        const auto &shell = shells[s];
        double dist = (shell.origin - batch.center).norm();
        // Use screening extents (calculated with 1e-6 threshold) not shell.extent (1e-12)
        double effective_dist = dist - screening_extents(s);
        shell_is_near[s] = (effective_dist < batch.radius + margin);
    }

    // Classify shell pairs
    size_t pair_idx = 0;
    for (size_t p = 0; p < nshells; ++p) {
        for (size_t q = 0; q <= p; ++q, ++pair_idx) {
            bool p_near = shell_is_near[p];
            bool q_near = shell_is_near[q];

            if (p_near && q_near) {
                result.list1.push_back(pair_idx);
            } else if (p_near || q_near) {
                result.list2.push_back(pair_idx);
            }
            // else: list3 - skip entirely
        }
    }

    return result;
}

// Helper function to convert pair_idx to shell indices (p, q)
// Inverse of: pair_idx = p*(p+1)/2 + q where p >= q
inline std::pair<size_t, size_t> pair_index_to_shells(size_t pair_idx) {
    // Solve for p: p = floor((sqrt(8*pair_idx + 1) - 1) / 2)
    size_t p = static_cast<size_t>((std::sqrt(8.0 * pair_idx + 1.0) - 1.0) / 2.0);
    size_t q = pair_idx - p * (p + 1) / 2;
    return {p, q};
}

// =============================================================================
// ESP shell PAIR screening (for seminumerical exchange)
// Screen based on shell pair overlap region, not individual shell extents
// =============================================================================

std::vector<size_t> screen_shell_pairs_esp(
    const GridBatchInfo &batch,
    const occ::ints::ESPEvaluator<double> &esp,
    const ankerl::unordered_dense::map<size_t, size_t> &shell_pair_map,
    double margin  // additional margin in Bohr
) {
    std::vector<size_t> result;
    result.reserve(shell_pair_map.size());

    for (const auto& [flat_idx, esp_idx] : shell_pair_map) {
        auto center = esp.pair_center(esp_idx);
        double extent = esp.pair_extent(esp_idx);

        // Distance from pair center to batch center
        occ::Vec3 P(center[0], center[1], center[2]);
        double dist = (P - batch.center).norm();

        // Include if pair overlaps batch (considering extents and margin)
        // Condition: dist - extent - batch_radius < margin
        if (dist - extent < batch.radius + margin) {
            result.push_back(flat_idx);
        }
    }
    return result;
}

// =============================================================================
// ORCA-style SHARK shell list screening (shell-based, not pair-based)
// See: Helmich-Paris et al. J. Chem. Phys. 155, 104109 (2021), Section II.C
// =============================================================================

std::vector<size_t> screen_shells_geometric(
    const GridBatchInfo &batch,
    const std::vector<occ::gto::Shell> &shells,
    const Vec &screening_extents,
    double margin
) {
    std::vector<size_t> list1;
    const size_t nshells = shells.size();
    list1.reserve(nshells);  // Upper bound

    for (size_t s = 0; s < nshells; ++s) {
        const auto &shell = shells[s];
        double dist = (shell.origin - batch.center).norm();
        // Shell is "near" if its sphere (origin + extent) overlaps with batch sphere
        double effective_dist = dist - screening_extents(s);
        if (effective_dist < batch.radius + margin) {
            list1.push_back(s);
        }
    }
    return list1;
}

std::vector<size_t> screen_shells_density(
    const std::vector<size_t> &list1,
    const Mat &Fg,
    const std::vector<occ::gto::Shell> &shells,
    const std::vector<int> &first_bf,
    double threshold
) {
    std::vector<size_t> list2;
    list2.reserve(list1.size());

    // For each shell in list1, check if any basis function has significant F value
    for (size_t s : list1) {
        int bf_start = first_bf[s];
        int bf_end = bf_start + shells[s].size();

        // Find max |F| across all grid points for this shell's basis functions
        double max_F = 0.0;
        for (int bf = bf_start; bf < bf_end; ++bf) {
            double shell_max = Fg.col(bf).cwiseAbs().maxCoeff();
            max_F = std::max(max_F, shell_max);
        }

        if (max_F > threshold) {
            list2.push_back(s);
        }
    }
    return list2;
}

std::vector<size_t> screen_shells_overlap(
    const std::vector<size_t> &list2,
    const GridBatchInfo &batch,
    const std::vector<occ::gto::Shell> &shells,
    const Vec &screening_extents,
    double threshold
) {
    // For list-3, use the screening_extents (computed with looser threshold)
    // Using shell.extent (tighter threshold, smaller extent) was too aggressive
    // and incorrectly excluded compact shells that still contribute via ESP integrals
    std::vector<size_t> list3;
    list3.reserve(list2.size());

    for (size_t s : list2) {
        const auto &shell = shells[s];
        double dist = (shell.origin - batch.center).norm();
        // Use screening_extents (looser, 1e-6 threshold) not shell.extent (1e-12)
        double effective_dist = dist - screening_extents(s);
        if (effective_dist < batch.radius) {
            list3.push_back(s);
        }
    }
    return list3;
}

ShellLists build_shell_lists(
    const GridBatchInfo &batch,
    const Mat &Fg,
    const std::vector<occ::gto::Shell> &shells,
    const std::vector<int> &first_bf,
    const Vec &screening_extents,
    double f_threshold,
    double overlap_threshold,
    double margin
) {
    ShellLists result;

    // Step 1: Geometric screening (list-1)
    result.list1 = screen_shells_geometric(batch, shells, screening_extents, margin);

    // Step 2: Density-based screening (list-2) - subset of list-1
    result.list2 = screen_shells_density(result.list1, Fg, shells, first_bf, f_threshold);

    // Step 3: Overlap screening (list-3) - subset of list-2
    result.list3 = screen_shells_overlap(result.list2, batch, shells, screening_extents, overlap_threshold);

    return result;
}

// Helper function to create a basis with shell cutoffs calculated
static gto::AOBasis prepare_basis_with_cutoffs(const gto::AOBasis &basis) {
  gto::AOBasis result = basis;
  result.calculate_shell_cutoffs();
  return result;
}

SemiNumericalExchange::SemiNumericalExchange(const gto::AOBasis &basis,
                                             const occ::numint::GridSettings &settings)
    : m_atoms(basis.atoms()),
      m_basis(prepare_basis_with_cutoffs(basis)),
      m_grid(m_basis, settings),
      m_engine(m_basis.atoms(), m_basis.shells()) {
  for (size_t i = 0; i < m_atoms.size(); i++) {
    m_atom_grids.push_back(m_grid.get_partitioned_atom_grid(i));
  }
  // Initialize ESP evaluator (will be populated with shell pairs when used)
  m_esp_evaluator = std::make_unique<occ::ints::ESPEvaluator<double>>(
      occ::ints::boys().table());

  // Calculate screening extents with threshold (default 1e-4)
  // Looser threshold = smaller extents = more aggressive screening
  m_screening_extents = occ::gto::evaluate_decay_cutoff(m_basis, m_settings.screen_threshold);

  // Log screening extent statistics
  occ::log::info("COSX shell screening extents (threshold={:.0e}): min={:.2f}, max={:.2f}, mean={:.2f} Bohr",
                 m_settings.screen_threshold,
                 m_screening_extents.minCoeff(),
                 m_screening_extents.maxCoeff(),
                 m_screening_extents.mean());
}

void SemiNumericalExchange::ensure_overlap_fit() const {
  std::call_once(m_overlap_fit_once, [this] {
    const Mat S =
        m_engine.one_electron_operator(qm::IntegralEngine::Op::overlap);
    m_numerical_overlap = compute_overlap_matrix();
    fmt::print("Max error |Sn - S|: {:12.8f}\n",
               (m_numerical_overlap - S).array().cwiseAbs().maxCoeff());
    m_overlap_projector = m_numerical_overlap.ldlt().solve(S);
  });
}

std::optional<MatList>
SemiNumericalExchange::backend_exchange(const MatList &P, double omega,
                                        bool change,
                                        double response_tolerance) const {
  const auto *backend = m_engine.backend();
  if (!backend || !m_use_esp)
    return std::nullopt;
  occ::timing::start(occ::timing::category::cosx);
  const auto &grid = grid_batches();
  auto K = backend->seminumerical_exchange(grid.points, grid.weights, P,
                                           {omega, m_settings.f_threshold},
                                           change, response_tolerance);
  occ::timing::stop(occ::timing::category::cosx);
  return K;
}

std::optional<Mat>
SemiNumericalExchange::backend_exchange(const qm::MolecularOrbitals &mo,
                                        double omega) const {
  if (!m_engine.backend())
    return std::nullopt;
  const auto densities = SpinDensities::from(mo);
  if (!densities)
    return std::nullopt;
  // K is linear: add that of the change since the last full build, if small
  const MatList &P = densities->spin();
  auto largest_change = [&P](const MatList &from) {
    double largest = 0.0;
    for (size_t s = 0; s < P.size(); s++)
      largest = std::max(largest, (P[s] - from[s]).cwiseAbs().maxCoeff());
    return largest;
  };
  std::lock_guard<std::mutex> lock(m_reference_mutex);
  auto &reference = m_references[{omega, m_settings.f_threshold}];
  const bool change = reference.P.size() == P.size() &&
                      is_small_change(largest_change(reference.P),
                                      largest_change(reference.last_P));
  MatList from = P;
  for (size_t s = 0; change && s < P.size(); s++)
    from[s] -= reference.P[s];
  auto K = backend_exchange(from, omega, change);
  if (!K)
    return std::nullopt;
  for (size_t s = 0; change && s < P.size(); s++)
    (*K)[s] += reference.K[s];
  if (!change) {
    reference.P = P;
    reference.K = *K;
  }
  reference.last_P = P;
  return densities->stacked(*K);
}

void SemiNumericalExchange::set_settings(const Settings &settings) {
  // If threshold changed, recompute screening extents
  if (settings.screen_threshold != m_settings.screen_threshold) {
    m_screening_extents = occ::gto::evaluate_decay_cutoff(m_basis, settings.screen_threshold);
    occ::log::info("COSX updated extents (threshold={:.0e}): min={:.2f}, max={:.2f}, mean={:.2f} Bohr",
                   settings.screen_threshold,
                   m_screening_extents.minCoeff(),
                   m_screening_extents.maxCoeff(),
                   m_screening_extents.mean());
  }
  m_settings = settings;
}

// Precompute ESP shell pairs for significant pairs only
// Returns: shell_pair_map mapping (p, q) flat index to ESP evaluator index
//          significant_pairs list of (p, q) pairs
void precompute_significant_shell_pairs(
    const gto::AOBasis &basis,
    const ShellPairList &shellpairs,
    occ::ints::ESPEvaluator<double> &esp,
    ankerl::unordered_dense::map<size_t, size_t> &shell_pair_map,
    std::vector<std::pair<size_t, size_t>> &significant_pairs) {

  shell_pair_map.clear();
  significant_pairs.clear();
  const auto &shells = basis.shells();
  bool spherical = basis.is_pure();

  // Only precompute significant shell pairs
  for (size_t p = 0; p < shellpairs.size(); p++) {
    for (size_t q : shellpairs[p]) {
      // Ensure p >= q for canonical ordering
      size_t pp = std::max(p, q);
      size_t qq = std::min(p, q);
      size_t flat_idx = pp * (pp + 1) / 2 + qq;

      // Skip if already added
      if (shell_pair_map.count(flat_idx) > 0) continue;

      const auto &sh_p = shells[pp];
      const auto &sh_q = shells[qq];

      size_t esp_idx = esp.add_shell_pair(
          sh_p.l, sh_q.l,
          sh_p.num_primitives(), sh_q.num_primitives(),
          sh_p.exponents.data(), sh_q.exponents.data(),
          sh_p.contraction_coefficients.col(0).data(),
          sh_q.contraction_coefficients.col(0).data(),
          sh_p.origin.data(), sh_q.origin.data(),
          spherical);

      shell_pair_map[flat_idx] = esp_idx;
      significant_pairs.push_back({pp, qq});
    }
  }
}

Mat SemiNumericalExchange::compute_overlap_matrix() const {
  const auto &basis = m_engine.aobasis();
  size_t nbf = basis.nbf();
  constexpr size_t BLOCKSIZE = 64;

  occ::parallel::thread_local_storage<Mat> S_local(Mat::Zero(nbf, nbf));

  for (const auto &atom_grid : m_atom_grids) {
    const auto &atom_pts = atom_grid.points;
    const auto &atom_weights = atom_grid.weights;
    const size_t npt_total = atom_pts.cols();
    const size_t num_blocks = npt_total / BLOCKSIZE + 1;

    occ::parallel::parallel_for(size_t(0), num_blocks, [&](size_t block) {
      auto &S = S_local.local();
      Mat rho(BLOCKSIZE, 1);

      Eigen::Index l = block * BLOCKSIZE;
      Eigen::Index u = std::min(npt_total, (block + 1) * BLOCKSIZE);
      Eigen::Index npt = u - l;
      if (npt <= 0)
        return;

      const auto &pts_block = atom_pts.middleCols(l, npt);
      const auto &weights_block = atom_weights.segment(l, npt);
      occ::gto::GTOValues ao;
      occ::gto::evaluate_basis(basis, pts_block, ao, 0);
      S.noalias() +=
          ao.phi.transpose() *
          (ao.phi.array().colwise() * weights_block.array()).matrix();
    });
  }

  // Reduce results from all threads
  Mat S_result = Mat::Zero(nbf, nbf);
  for (const auto &S_thread : S_local) {
    S_result.noalias() += S_thread;
  }
  return S_result;
}

template <ShellKind kind, typename Lambda>
void three_center_screened_aux_kernel_tbb(
    Lambda &f, qm::cint::IntegralEnvironment &env, const gto::AOBasis &aobasis,
    const gto::AOBasis &auxbasis, const ShellPairList &shellpairs) noexcept {
  
  // Build a list of auxiliary shells to process in parallel
  std::vector<int> aux_shells_to_process;
  for (int auxP = 0; auxP < auxbasis.size(); auxP++) {
    aux_shells_to_process.push_back(auxP);
  }
  
  // Thread-local storage for optimizer and buffer
  occ::parallel::thread_local_storage<occ::qm::cint::Optimizer> opt_local(
    [&env]() { return occ::qm::cint::Optimizer(env, Op::coulomb, 3); }
  );
  
  occ::parallel::thread_local_storage<std::unique_ptr<double[]>> buffer_local(
    [&aobasis, &auxbasis]() {
      size_t bufsize = aobasis.max_shell_size() * aobasis.max_shell_size() *
                       auxbasis.max_shell_size();
      return std::make_unique<double[]>(bufsize);
    }
  );
  
  occ::parallel::parallel_for(size_t(0), aux_shells_to_process.size(), [&](size_t idx) {
    auto &opt = opt_local.local();
    auto &buffer = buffer_local.local();
    
    int auxP = aux_shells_to_process[idx];
    const auto &shauxP = auxbasis[auxP];
    const auto &first_bf_ao = aobasis.first_bf();
    const auto &first_bf_aux = auxbasis.first_bf();
    
    IntegralResult args;
    args.thread = 0; // Not used in TBB version
    args.buffer = buffer.get();
    args.bf[2] = first_bf_aux[auxP];
    args.shell[2] = auxP;
    
    for (int p = 0; p < aobasis.size(); p++) {
      args.bf[0] = first_bf_ao[p];
      args.shell[0] = p;
      const auto &shp = aobasis[p];
      const auto &plist = shellpairs[p];
      if ((shp.extent > 0.0) &&
          (shp.origin - shauxP.origin).norm() > shp.extent) {
        continue;
      }
      for (const int q : plist) {
        args.bf[1] = first_bf_ao[q];
        args.shell[1] = q;
        const auto &shq = aobasis[q];
        std::array<int, 3> shell_idx = {p, q, auxP + static_cast<int>(aobasis.size())};
        if ((shq.extent > 0.0) &&
            (shq.origin - shauxP.origin).norm() > shq.extent) {
          continue;
        }
        args.dims = env.three_center_helper<Op::coulomb, kind>(
            shell_idx, opt.optimizer_ptr(), buffer.get(), nullptr);
        if (args.dims[0] > -1) {
          f(args);
        }
      }
    }
  });
}

// Legacy function kept for compatibility
template <ShellKind kind, typename Lambda>
void three_center_screened_aux_kernel(
    Lambda &f, qm::cint::IntegralEnvironment &env, const gto::AOBasis &aobasis,
    const gto::AOBasis &auxbasis, const ShellPairList &shellpairs,
    occ::qm::cint::Optimizer &opt, int thread_id = 0) noexcept {
  // This function is deprecated - use three_center_screened_aux_kernel_tbb instead
}

size_t SemiNumericalExchange::num_grid_points() const {
  return m_grid.get_molecular_grid_points().num_points();
}

size_t SemiNumericalExchange::num_batches() const {
  const auto& gp = m_grid.get_molecular_grid_points();
  if (gp.has_hierarchy()) {
    return gp.get_hierarchy().num_leaves();
  }
  // Fallback: estimate based on default batch size
  constexpr size_t default_batch_size = 128;
  return (gp.num_points() + default_batch_size - 1) / default_batch_size;
}

size_t SemiNumericalExchange::num_atoms() const {
  return m_grid.get_molecular_grid_points().num_atoms();
}

void SemiNumericalExchange::prepare_screening() const {
  if (!m_shell_pair_map.empty())
    return;

  precompute_significant_shell_pairs(m_basis, m_engine.shellpairs(),
                                     *m_esp_evaluator, m_shell_pair_map,
                                     m_significant_pairs);

  // Cache per-pair screening data. ESP shell-pair indices are assigned
  // sequentially in [0, num_shell_pairs).
  const size_t np = m_esp_evaluator->num_shell_pairs();
  m_pair_centers.resize(3, np);
  m_pair_extents.resize(np);
  m_pair_charge.resize(np);
  m_pair_far.resize(2, np);
  for (const auto &[flat_idx, esp_idx] : m_shell_pair_map) {
    auto c = m_esp_evaluator->pair_center(esp_idx);
    m_pair_centers(0, esp_idx) = c[0];
    m_pair_centers(1, esp_idx) = c[1];
    m_pair_centers(2, esp_idx) = c[2];
    m_pair_extents(esp_idx) = m_esp_evaluator->pair_extent(esp_idx);

    m_pair_charge(esp_idx) = m_esp_evaluator->pair_estimate(esp_idx);
    const auto far_bound = m_esp_evaluator->pair_far_estimate(esp_idx);
    m_pair_far(0, esp_idx) = far_bound[0];
    m_pair_far(1, esp_idx) = far_bound[1];
  }
}

// =============================================================================
// Spinorbital dispatch for compute_K
// =============================================================================

Mat SemiNumericalExchange::compute_K(const qm::MolecularOrbitals &mo,
                                     double precision, const Mat &Schwarz,
                                     double omega) const {
  if (auto K = backend_exchange(mo, omega))
    return *std::move(K);
  // Range separation is only wired through the ESP integral path. The legacy
  // (non-ESP) path computes full-Coulomb integrals only, so honour the request
  // by failing fast rather than silently returning the wrong operator.
  if (omega != 0.0 && !m_use_esp) {
    throw std::runtime_error(
        "COSX range-separated exchange (omega != 0) requires ESP mode; call "
        "set_use_esp(true)");
  }

  ensure_overlap_fit();
  occ::timing::start(occ::timing::category::cosx);

  Mat K;
  switch (mo.kind) {
  case SpinorbitalKind::Restricted:
    K = compute_K_restricted(mo, precision, omega);
    break;
  case SpinorbitalKind::Unrestricted:
    K = compute_K_unrestricted(mo, precision, omega);
    break;
  case SpinorbitalKind::General:
    K = compute_K_general(mo, precision, omega);
    break;
  }

  occ::timing::stop(occ::timing::category::cosx);
  return K;
}

// =============================================================================
// Restricted spinorbital implementation
// =============================================================================

Mat SemiNumericalExchange::compute_K_restricted(const qm::MolecularOrbitals &mo,
                                                 double precision,
                                                 double omega) const {
  // Use ESP-based approach if enabled
  if (m_use_esp) {
    prepare_screening();

    // Overlap fitting (Izsak & Neese 2011). The paper replaces X on the bra
    // index, K = S S_N^-1 X G^T; folding S_N^-1 S into the density instead
    // applies the same Q to the contracted index. Measured equivalent: the
    // orientations differ by up to 3x in max|dK| on a coarse grid but agree
    // to 1e-8 Ha in the SCF energy, and this side yields a symmetric K
    // without an extra transform of the assembled matrix.
    Mat D2 = 2.0 * mo.D;
    Mat D2q = m_overlap_projector * D2;
    Mat K = compute_K_for_density(D2q, precision, omega);
    return 0.25 * (K + K.transpose());
  }

  // Original implementation (backward compatible)
  size_t nbf = m_basis.nbf();
  const auto &D = mo.D;
  Mat D2 = 2 * D;
  constexpr size_t BLOCKSIZE = 128;

  Mat D2q = m_overlap_projector * D2;
  Mat K = Mat::Zero(nbf, nbf);
  const auto &basis = m_engine.aobasis();
  const auto shell2bf = basis.first_bf();
  occ::qm::cint::Optimizer opt(m_engine.env(), Op::coulomb, 3);

  Mat Fg(BLOCKSIZE, nbf);
  Mat Gg(BLOCKSIZE, nbf);
  Mat rho(BLOCKSIZE, 1);

  auto f = [&Gg, &Fg](const qm::IntegralEngine::IntegralResult<3> &args) {
    int n = args.shell[2];
    Eigen::Map<const Mat> tmp(args.buffer, args.dims[0], args.dims[1]);
    Gg.block(n, args.bf[1], 1, args.dims[1]) +=
        Fg.block(n, args.bf[0], 1, args.dims[0]) * tmp;
    if (args.shell[0] != args.shell[1]) {
      Gg.block(n, args.bf[0], 1, args.dims[0]) +=
          Fg.block(n, args.bf[1], 1, args.dims[1]) * tmp.transpose();
    }
  };
  // Lambda function removed - now using TBB directly in the loop below

  std::vector<occ::core::Atom> dummy_atoms;
  std::vector<gto::Shell> aux_shells;

  // compute J, K
  for (const auto &atom_grid : m_atom_grids) {
    const auto &atom_pts = atom_grid.points;
    const auto &atom_weights = atom_grid.weights;
    const size_t npt_total = atom_pts.cols();
    const size_t num_blocks = npt_total / BLOCKSIZE + 1;
    occ::gto::GTOValues ao;
    for (size_t block = 0; block < num_blocks; block++) {
      Eigen::Index l = block * BLOCKSIZE;
      Eigen::Index u = std::min(npt_total, (block + 1) * BLOCKSIZE);
      Eigen::Index npt = u - l;
      if (npt <= 0)
        continue;

      const auto &pts_block = atom_pts.middleCols(l, npt);
      const auto &weights_block = atom_weights.segment(l, npt);
      occ::gto::evaluate_basis(basis, pts_block, ao, 0);
      if (ao.phi.cwiseAbs().maxCoeff() < precision)
        continue;

      dummy_atoms.resize(npt);
      aux_shells.resize(npt);
      for (size_t pt = 0; pt < npt; pt++) {
        dummy_atoms[pt] = {0, pts_block(0, pt), pts_block(1, pt),
                           pts_block(2, pt)};
        aux_shells[pt].origin = pts_block.col(pt);
      }

      m_engine.set_dummy_basis(dummy_atoms, aux_shells);

      Mat wao = ao.phi.array().colwise() * weights_block.array();
      Fg = wao * D2q;
      Gg.setZero();

      if (m_engine.is_spherical()) {
        three_center_screened_aux_kernel_tbb<gto::Shell::Kind::Spherical>(
            f, m_engine.env(), m_engine.aobasis(), m_engine.auxbasis(),
            m_engine.shellpairs());
      } else {
        three_center_screened_aux_kernel_tbb<gto::Shell::Kind::Cartesian>(
            f, m_engine.env(), m_engine.aobasis(), m_engine.auxbasis(),
            m_engine.shellpairs());
      }
      K.noalias() -= ao.phi.transpose() * Gg.block(0, 0, npt, nbf);
    }
  }

  return 0.25 * (K + K.transpose());
}

// =============================================================================
// Unrestricted spinorbital implementation
// =============================================================================

Mat SemiNumericalExchange::compute_K_unrestricted(const qm::MolecularOrbitals &mo,
                                                   double precision,
                                                   double omega) const {
  const size_t nbf = m_basis.nbf();

  // Use ESP-based approach if enabled
  if (m_use_esp) {
    prepare_screening();

    // Extract alpha and beta density blocks: D is (2*nbf, nbf)
    // UHF stores Da = 0.5 * Ca*Ca^T. Multiply by 2 to get true density Ca*Ca^T.
    // Unlike RHF which uses D2 = 2*D (for double occupation), UHF orbitals
    // are singly occupied so we don't need that extra factor.
    Mat Da = 2.0 * qm::block::a(mo.D);  // (nbf, nbf)
    Mat Db = 2.0 * qm::block::b(mo.D);  // (nbf, nbf)

    // Apply overlap projector to each block
    Mat Daq = m_overlap_projector * Da;
    Mat Dbq = m_overlap_projector * Db;

    // Compute K for each spin block
    Mat Ka = compute_K_for_density(Daq, precision, omega);
    Mat Kb = compute_K_for_density(Dbq, precision, omega);

    // Symmetrize with factor 0.5 (vs 0.25 for RHF which has 2x density)
    Ka = 0.5 * (Ka + Ka.transpose()).eval();
    Kb = 0.5 * (Kb + Kb.transpose()).eval();

    // Combine into (2*nbf, nbf) result
    Mat K(2 * nbf, nbf);
    qm::block::a(K) = Ka;
    qm::block::b(K) = Kb;
    return K;
  }

  // Fallback: non-ESP mode not implemented for unrestricted
  throw std::runtime_error("COSX unrestricted path requires ESP mode (set_use_esp(true))");
}

// =============================================================================
// General spinorbital implementation
// =============================================================================

Mat SemiNumericalExchange::compute_K_general(const qm::MolecularOrbitals &mo,
                                              double precision,
                                              double omega) const {
  const size_t nbf = m_basis.nbf();

  // Use ESP-based approach if enabled
  if (m_use_esp) {
    prepare_screening();

    // Extract 4 density blocks: D is (2*nbf, 2*nbf)
    // General D is stored with factor 0.5, so multiply by 2 to get true density
    Mat Daa = 2.0 * qm::block::aa(mo.D);  // (nbf, nbf)
    Mat Dab = 2.0 * qm::block::ab(mo.D);  // (nbf, nbf)
    Mat Dba = 2.0 * qm::block::ba(mo.D);  // (nbf, nbf)
    Mat Dbb = 2.0 * qm::block::bb(mo.D);  // (nbf, nbf)

    // Apply overlap projector to each block
    Mat Daaq = m_overlap_projector * Daa;
    Mat Dabq = m_overlap_projector * Dab;
    Mat Dbaq = m_overlap_projector * Dba;
    Mat Dbbq = m_overlap_projector * Dbb;

    // Compute K for each block
    Mat Kaa = compute_K_for_density(Daaq, precision, omega);
    Mat Kab = compute_K_for_density(Dabq, precision, omega);
    Mat Kba = compute_K_for_density(Dbaq, precision, omega);
    Mat Kbb = compute_K_for_density(Dbbq, precision, omega);

    // Symmetrize diagonal blocks - use 0.5 factor (same as unrestricted)
    Kaa = 0.5 * (Kaa + Kaa.transpose()).eval();
    Kbb = 0.5 * (Kbb + Kbb.transpose()).eval();
    // Off-diagonal blocks: Kab and Kba are transposes of each other
    Mat Kab_sym = 0.5 * (Kab + Kba.transpose());
    Mat Kba_sym = 0.5 * (Kba + Kab.transpose());

    // Combine into (2*nbf, 2*nbf) result
    Mat K(2 * nbf, 2 * nbf);
    qm::block::aa(K) = Kaa;
    qm::block::ab(K) = Kab_sym;
    qm::block::ba(K) = Kba_sym;
    qm::block::bb(K) = Kbb;
    return K;
  }

  // Fallback: non-ESP mode not implemented for general
  throw std::runtime_error("COSX general spinorbital path requires ESP mode (set_use_esp(true))");
}

// =============================================================================
// Core K computation for a projected density matrix
// =============================================================================

namespace {

// The exchange grid in batches of at most max_batch consecutive points of
// one atomic grid, concatenated into a single point/weight array. (Spatially
// compact batches gain nothing: the max|F| screen below drops the same
// fraction of shell pairs whatever the batch shape.)
GridBatches build_grid_batches(const std::vector<occ::numint::AtomGrid> &atom_grids,
                               Eigen::Index max_batch) {
  Eigen::Index n = 0;
  for (const auto &g : atom_grids)
    n += g.points.cols();
  GridBatches result;
  result.points.resize(3, n);
  result.weights.resize(n);
  Eigen::Index off = 0;
  for (const auto &g : atom_grids) {
    const Eigen::Index m = g.points.cols();
    result.points.middleCols(off, m) = g.points;
    result.weights.segment(off, m) = g.weights;
    for (Eigen::Index s = 0; s < m; s += max_batch)
      result.ranges.push_back({off + s, std::min(max_batch, m - s)});
    off += m;
  }
  return result;
}

// Shared seminumerical-exchange grid sweep. `fill_v` populates the per
// shell-pair operator integrals (the V buffer); the grid batching, basis-value
// evaluation, density contraction, screening and back-contraction are shared
// between the single- and dual-operator (range-separated) exchange builds.
//
// The quantity built here is the ESP integral of a shell pair at a grid point,
// A_pq(g) = \int rho_pq(r) / |r - g| dr, which decays as 1/|g - P|. It must NOT
// be screened on distance: a fixed cutoff (however generous) discards the whole
// Coulomb tail and the SCF collapses variationally. Screen instead on the
// product of the pair's charge magnitude and the F intermediate it contracts
// with, both of which really do vanish.
//
// Several densities share one sweep: each pair's integrals are evaluated once
// per batch and contracted with every density (the CPHF response builds K for
// all perturbations at once), and the screen takes the largest F over them.
template <typename FillV>
std::vector<Mat> seminumerical_exchange_sweep(
    const gto::AOBasis &basis, const GridBatches &grid,
    const ankerl::unordered_dense::map<size_t, size_t> &shell_pair_map,
    const occ::ints::ESPEvaluator<double> &esp, const Vec &pair_charge,
    const Mat3N &pair_centers, const Mat &pair_far, bool far_field,
    double threshold, const std::vector<Mat> &D2qs, double precision,
    FillV &&fill_v, const double *fused_omega = nullptr) {
  const size_t nd = D2qs.size();
  const size_t nbf = basis.nbf();
  const auto &shells = basis.shells();
  const auto &first_bf = basis.first_bf();
  constexpr int PAD = occ::ints::ESPEvaluator<double>::soa_padding;
  const size_t max_nab = basis.max_shell_size() * basis.max_shell_size();

  // Thread-local storage for K matrices
  occ::parallel::thread_local_storage<std::vector<Mat>> K_local(
      [nbf, nd]() { return std::vector<Mat>(nd, Mat::Zero(nbf, nbf)); });

  // Per-thread scratch: point coordinates in structure-of-arrays form padded
  // to the ESP kernel's chunk size, and the pair's integrals laid out
  // point-fastest, V[ab * ldv + pt].
  struct Scratch {
    std::vector<double> x, y, z, V;
  };
  occ::parallel::thread_local_storage<Scratch> scratch_local;

  occ::parallel::parallel_for(size_t(0), grid.ranges.size(), [&](size_t batch_idx) {
    const auto [start, npt] = grid.ranges[batch_idx];
    auto pts_block = grid.points.middleCols(start, npt);
    auto weights_block = grid.weights.segment(start, npt);

    occ::gto::GTOValues ao;
    occ::gto::evaluate_basis(basis, pts_block, ao, 0);

    // Absolute value: a batch whose basis-function values are all negative
    // has a negative maxCoeff and would otherwise be skipped outright.
    if (ao.phi.cwiseAbs().maxCoeff() < precision)
      return;

    // Split the quadrature weight symmetrically over the two contractions,
    // X = sqrt(w) * phi, so that the screening intermediate F carries sqrt(w)
    // rather than the whole weight. The assembled K is unchanged; only the
    // scale of the screened quantity is, and this scale tracks grid density
    // far better. Weights are non-negative for Becke partitioned grids, but
    // carry any sign on one factor so the product stays exact regardless.
    Vec sqrt_w = weights_block.array().abs().sqrt();
    Vec signed_sqrt_w =
        sqrt_w.array() * weights_block.array().sign();

    // Basis functions negligible over the whole batch drop out of both dense
    // products, F = X D and K -= X^T G: only their rows of D and of K are
    // touched, so the products shrink to the batch's significant functions.
    constexpr double basis_cutoff = 1e-12;
    std::vector<int> sig;
    sig.reserve(nbf);
    for (size_t s = 0; s < shells.size(); ++s) {
      const int b0 = first_bf[s], nb = shells[s].size();
      if (ao.phi.middleCols(b0, nb).cwiseAbs().maxCoeff() >= basis_cutoff)
        for (int b = b0; b < b0 + nb; ++b)
          sig.push_back(b);
    }
    const Eigen::Index nsig = sig.size();
    // F and G are padded to the ESP kernel's block size (zero rows of X, so
    // zero rows of F and G) so the contraction runs on whole blocks.
    const int npad = static_cast<int>((npt + PAD - 1) / PAD * PAD);
    Mat xao = Mat::Zero(npad, nsig);
    Mat xao_bra(npt, nsig), Dsig(nsig, nbf);
    for (Eigen::Index k = 0; k < nsig; ++k) {
      xao.col(k).head(npt) = ao.phi.col(sig[k]).cwiseProduct(signed_sqrt_w);
      xao_bra.col(k) = ao.phi.col(sig[k]).cwiseProduct(sqrt_w);
    }
    std::vector<Mat> Fgs(nd), Ggs(nd, Mat::Zero(npad, nbf));
    for (size_t d = 0; d < nd; ++d) {
      for (Eigen::Index k = 0; k < nsig; ++k)
        Dsig.row(k) = D2qs[d].row(sig[k]);
      Fgs[d].noalias() = xao * Dsig;
    }

    // Largest |F| over this batch for each shell and density: the
    // density-side factor of the screening bound, maximised over the batch.
    // A pair is evaluated if any density needs it, and contracted with each
    // density that does (CPHF densities of nuclear displacements are local).
    Mat max_Fd(shells.size(), nd);
    for (size_t d = 0; d < nd; ++d)
      for (size_t s = 0; s < shells.size(); ++s)
        max_Fd(s, d) = Fgs[d]
                           .middleCols(first_bf[s], shells[s].size())
                           .cwiseAbs()
                           .maxCoeff();
    const Vec max_F = max_Fd.rowwise().maxCoeff();

    // F now carries sqrt(w), so its scale still tracks grid density: a fixed
    // absolute cutoff screens harder as the grid is refined, and the screening
    // error grows exactly where a finer grid was asked for. Scaling the cutoff
    // by the same sqrt(w) removes that drift, so the threshold means the same
    // thing at every grid level.
    const double cutoff = threshold * std::sqrt(weights_block.cwiseAbs().maxCoeff());
    const GridBatchInfo sphere = compute_batch_info(pts_block);

    auto &ws = scratch_local.local();
    detail::soa_coordinates(pts_block, npad, ws.x, ws.y, ws.z);
    if (ws.V.size() < max_nab * npad)
      ws.V.resize(max_nab * npad);
    double *V = ws.V.data();

    for (const auto& [pair_idx, esp_idx] : shell_pair_map) {
      auto [p, q] = pair_index_to_shells(pair_idx);

      // Charge x density screen. Both factors decay; the 1/R falloff of the
      // integral enters only through the far-field form of the charge bound,
      // which tightens it and never cuts the tail off (see the note above).
      const double fmax = std::max(max_F(p), max_F(q));
      const double charge =
          far_field ? detail::pair_charge_bound(pair_charge(esp_idx),
                                                pair_centers.col(esp_idx),
                                                pair_far.col(esp_idx).data(),
                                                sphere)
                    : pair_charge(esp_idx);
      if (charge * fmax < cutoff)
        continue;

      const int bf_p = first_bf[p];
      const int bf_q = first_bf[q];
      const int size_p = shells[p].size();
      const int size_q = shells[q].size();

      // One density and a plain ESP operator: the integrals go straight into
      // G as they are formed, chunk by chunk, without the nab x npad V.
      if (fused_omega && nd == 1) {
        esp.evaluate_soa_contract(esp_idx, ws.x.data(), ws.y.data(),
                                  ws.z.data(), npad, Fgs[0].data(),
                                  Ggs[0].data(), npad, bf_p, bf_q, p != q,
                                  *fused_omega);
        continue;
      }
      fill_v(esp_idx, ws.x.data(), ws.y.data(), ws.z.data(), npad, V);

      for (size_t d = 0; d < nd; ++d)
        if (charge * std::max(max_Fd(p, d), max_Fd(q, d)) >= cutoff)
          detail::contract_pair(Fgs[d].data(), Ggs[d].data(), npad, V, bf_p,
                                size_p, bf_q, size_q, p != q);
    }

    auto &Kl = K_local.local();
    for (size_t d = 0; d < nd; ++d) {
      Mat Ksig = xao_bra.transpose() * Ggs[d].topRows(npt);
      for (Eigen::Index k = 0; k < nsig; ++k)
        Kl[d].row(sig[k]) -= Ksig.row(k);
    }
  });

  // Combine results from all threads
  std::vector<Mat> K(nd, Mat::Zero(nbf, nbf));
  for (const auto &K_thread : K_local)
    for (size_t d = 0; d < nd; ++d)
      K[d].noalias() += K_thread[d];
  return K;
}

} // namespace

const GridBatches &SemiNumericalExchange::grid_batches() const {
  constexpr Eigen::Index max_batch = 128;
  std::call_once(m_batches_once, [&] {
    m_batches = build_grid_batches(m_atom_grids, max_batch);
  });
  return m_batches;
}

Mat SemiNumericalExchange::compute_K_for_density(const Mat &D2q,
                                                 double precision,
                                                 double omega) const {
  const auto &esp = *m_esp_evaluator;
  return seminumerical_exchange_sweep(
      m_basis, grid_batches(), m_shell_pair_map, esp, m_pair_charge,
      m_pair_centers, m_pair_far, m_far_field_screening,
      m_settings.f_threshold, std::vector<Mat>{D2q}, precision,
      [&esp, omega](std::size_t esp_idx, const double *x, const double *y,
                    const double *z, int npad, double *V) {
        esp.evaluate_soa(esp_idx, x, y, z, npad, V, npad, omega);
      },
      &omega)[0];
}

std::vector<Mat>
SemiNumericalExchange::exchange_sweep(const std::vector<Mat> &D2q,
                                      double omega) const {
  prepare_screening();
  const auto &esp = *m_esp_evaluator;
  const size_t nbf = m_basis.nbf();
  // Each thread holds one K per density in the sweep, so densities go in
  // chunks that keep that under ~1 GB in total.
  const size_t per_density =
      nbf * nbf * sizeof(double) * occ::parallel::get_num_threads();
  const size_t chunk =
      std::max<size_t>(1, std::min<size_t>(D2q.size(), (size_t(1) << 30) /
                                                           std::max<size_t>(
                                                               per_density, 1)));
  std::vector<Mat> result;
  result.reserve(D2q.size());
  for (size_t c0 = 0; c0 < D2q.size(); c0 += chunk) {
    // The screen is absolute, so each density is scaled to unit size before
    // the sweep and K scaled back (K is linear): otherwise small densities,
    // such as late CPHF search directions, lose pairs a larger one keeps and
    // the operator stops being linear.
    std::vector<Mat> scaled;
    std::vector<double> scale;
    for (size_t k = c0; k < std::min(D2q.size(), c0 + chunk); k++) {
      const double m = D2q[k].cwiseAbs().maxCoeff();
      scale.push_back(m > 0.0 ? m : 1.0);
      scaled.push_back(D2q[k] / scale.back());
    }
    auto K = seminumerical_exchange_sweep(
        m_basis, grid_batches(), m_shell_pair_map, esp, m_pair_charge,
        m_pair_centers, m_pair_far, m_far_field_screening,
        m_settings.f_threshold, scaled, std::numeric_limits<double>::epsilon(),
        [&esp, omega](std::size_t esp_idx, const double *x, const double *y,
                      const double *z, int npad, double *V) {
          esp.evaluate_soa(esp_idx, x, y, z, npad, V, npad, omega);
        });
    for (size_t k = 0; k < K.size(); k++)
      result.push_back(scale[k] * K[k]);
  }
  return result;
}

std::vector<Mat>
SemiNumericalExchange::compute_K_response(const std::vector<Mat> &D,
                                          double omega,
                                          double response_tolerance) const {
  if (!m_use_esp)
    throw std::runtime_error("COSX response exchange requires ESP mode");
  if (!D.empty()) {
    if (auto K = backend_exchange(D, omega, false, response_tolerance))
      return *std::move(K);
  }
  ensure_overlap_fit();
  occ::timing::start(occ::timing::category::cosx);
  std::vector<Mat> D2q;
  D2q.reserve(D.size());
  for (const auto &d : D)
    D2q.push_back(m_overlap_projector * (2.0 * d));
  auto K = exchange_sweep(D2q, omega);
  // Same convention as compute_K for a restricted density D.
  for (auto &k : K)
    k = 0.25 * (k + k.transpose()).eval();
  occ::timing::stop(occ::timing::category::cosx);
  return K;
}

Mat SemiNumericalExchange::compute_K_range_separated(
    const qm::MolecularOrbitals &mo, double alpha, double beta, double omega,
    double precision) const {
  if (!m_use_esp) {
    throw std::runtime_error(
        "COSX fused range-separated exchange requires ESP mode");
  }

  if (auto K = backend_exchange(mo, 0.0)) {
    if (const auto K_lr = backend_exchange(mo, omega))
      return (alpha + beta) * *K - beta * *K_lr;
  }

  ensure_overlap_fit();
  occ::timing::start(occ::timing::category::cosx);

  prepare_screening();

  // K_HF = (alpha + beta) * K[1/r] - beta * K[erf(omega*r)/r], evaluated in a
  // single grid sweep per (spin) density block.
  const double w_full = alpha + beta;
  const double w_lr = -beta;
  Mat result;

  switch (mo.kind) {
  case SpinorbitalKind::Restricted: {
    Mat D2q = m_overlap_projector * (2.0 * mo.D);
    Mat K = compute_K_fused_rs_for_density(D2q, precision, w_full, w_lr, omega);
    result = 0.25 * (K + K.transpose());
    break;
  }
  case SpinorbitalKind::Unrestricted: {
    const size_t nbf = m_basis.nbf();
    Mat Daq = m_overlap_projector * (2.0 * qm::block::a(mo.D));
    Mat Dbq = m_overlap_projector * (2.0 * qm::block::b(mo.D));
    Mat Ka = compute_K_fused_rs_for_density(Daq, precision, w_full, w_lr, omega);
    Mat Kb = compute_K_fused_rs_for_density(Dbq, precision, w_full, w_lr, omega);
    Ka = 0.5 * (Ka + Ka.transpose()).eval();
    Kb = 0.5 * (Kb + Kb.transpose()).eval();
    result = Mat(2 * nbf, nbf);
    qm::block::a(result) = Ka;
    qm::block::b(result) = Kb;
    break;
  }
  default:
    occ::timing::stop(occ::timing::category::cosx);
    throw std::runtime_error("COSX fused range-separated exchange supports "
                             "restricted and unrestricted spinorbitals only");
  }

  occ::timing::stop(occ::timing::category::cosx);
  return result;
}

// Fused full + long-range exchange: one shared grid sweep, two analytic
// operators. Evaluates the ESP integral for both the full Coulomb (omega = 0)
// and long-range (erf) operators per shell pair and contracts their weighted
// combination V = w_full*V[1/r] + w_lr*V[erf].
Mat SemiNumericalExchange::compute_K_fused_rs_for_density(
    const Mat &D2q, double precision, double w_full, double w_lr,
    double omega) const {
  const auto &esp = *m_esp_evaluator;
  occ::parallel::thread_local_storage<std::vector<double>> lr_local;
  return seminumerical_exchange_sweep(
      m_basis, grid_batches(), m_shell_pair_map, esp, m_pair_charge,
      m_pair_centers, m_pair_far, m_far_field_screening,
      m_settings.f_threshold, std::vector<Mat>{D2q}, precision,
      [&, w_full, w_lr, omega](std::size_t esp_idx, const double *x,
                               const double *y, const double *z, int npad,
                               double *V) {
        const size_t n = static_cast<size_t>(esp.nab(esp_idx)) * npad;
        auto &V_lr = lr_local.local();
        if (V_lr.size() < n)
          V_lr.resize(n);
        esp.evaluate_soa(esp_idx, x, y, z, npad, V, npad, 0.0);
        esp.evaluate_soa(esp_idx, x, y, z, npad, V_lr.data(), npad, omega);
        for (size_t k = 0; k < n; ++k)
          V[k] = w_full * V[k] + w_lr * V_lr[k];
      })[0];
}

} // namespace occ::qm::cosx
