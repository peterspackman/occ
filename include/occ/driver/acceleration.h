#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <occ/core/log.h>
#include <occ/gto/shell.h>
#include <occ/io/occ_input.h>
#include <occ/qm/fitting_basis.h>
#include <occ/qm/integral_backend.h>
#include <occ/qm/hf.h>
#include <occ/qm/integral_engine_df.h>
#include <occ/qm/seminumerical_exchange.h>
#include <string>
#include <type_traits>

// Forward declaration: only used in a discarded `if constexpr` branch unless the
// including translation unit instantiates apply_acceleration<DFT> (in which case
// it includes the full <occ/dft/dft.h>).
namespace occ::dft {
class DFT;
}

namespace occ::driver {

// Resolved SCF acceleration choices for a single calculation.
struct AccelerationPlan {
  std::string df_basis; ///< auxiliary basis for density fitting ("" => none)
  bool use_cosx{false}; ///< seminumerical (COSX) exchange for the K term
};

/**
 * @brief Decide SCF acceleration (density fitting / COSX) for a calculation.
 *
 * @param policy             requested RIPolicy (Auto by default)
 * @param orbital_basis_name primary orbital basis name (for aux-basis lookup)
 * @param nbf                number of basis functions (for the COSX crossover)
 * @param exact_exchange     fraction of exact (HF) exchange: 1.0 for HF, the
 *                           hybrid mixing fraction for DFT, 0.0 for a pure GGA
 * @param user_df_basis      explicit --df-basis/--aux value ("" if unset)
 * @param user_cosx          explicit --cosx flag
 * @param df_exchange_bytes  size of the DF-K intermediate, 0 if unknown
 * @param df_store_bytes  size of the stored DF-K 3-centre integrals, 0 if
 *        unknown, and df_store_limit their memory cap (0: no check)
 * @param nocc  occupied orbitals, 0 if unknown: the crossover with emint's
 *        integrals
 *
 * Explicit user settings always win; Auto only fills in choices left unset.
 * The Auto rule (ORCA-style): density-fit the Coulomb term for every SCF
 * method, and for exact exchange use DF-K below the basis-function crossover,
 * seminumerical COSX above it.
 */
/**
 * @brief Memory budget for the DF exchange intermediate, in bytes.
 *
 * DF-K half-transforms the three-centre integrals into B[i][mu][P], which is
 * nocc x nbf x ndf doubles. That intermediate cannot be blocked over the
 * auxiliary index -- K = sum_i B_i V^-1 B_i^T, and V^-1 couples every
 * auxiliary function to every other -- so its size is a hard requirement of
 * the method rather than something an implementation can trade away.
 *
 * COSX needs no such intermediate, which makes it the right choice once the
 * DF-K workspace stops fitting, independent of how many basis functions
 * there are.
 */
inline std::size_t df_exchange_memory_budget() {
#ifdef __EMSCRIPTEN__
  // The whole wasm heap is capped at 4 GB and the wavefunction, grids and
  // Fock matrices share it.
  constexpr std::size_t default_mib = 192;
#else
  constexpr std::size_t default_mib = 2048;
#endif
  // The budget is a property of the machine rather than of the calculation,
  // so it is set by the environment rather than the input file.
  if (const char *env = std::getenv("OCC_DF_EXCHANGE_BUDGET_MB")) {
    char *end = nullptr;
    const unsigned long long mib = std::strtoull(env, &end, 10);
    if (end != env && mib > 0)
      return static_cast<std::size_t>(mib) * 1024 * 1024;
    occ::log::warn("ignoring OCC_DF_EXCHANGE_BUDGET_MB='{}': expected a "
                   "positive number of MiB",
                   env);
  }
  return default_mib * 1024 * 1024;
}

/// Bytes DF-K would need for its half-transformed intermediate.
/// The cap on the stored 3-centre integrals: --df-max-memory, else the
/// engine's default.
inline std::size_t df_store_memory_limit(const io::OccInput &config) {
  if (config.method.df_max_memory_gb > 0.0)
    return static_cast<std::size_t>(config.method.df_max_memory_gb * 1024.0 *
                                    1024.0 * 1024.0);
  return occ::qm::IntegralEngineDF::default_integral_store_memory_limit();
}

inline std::size_t df_exchange_intermediate_bytes(std::size_t nocc,
                                                  std::size_t nbf,
                                                  std::size_t ndf) {
  return nocc * nbf * ndf * sizeof(double);
}

inline AccelerationPlan
plan_acceleration(io::RIPolicy policy, const std::string &orbital_basis_name,
                  std::size_t nbf, double exact_exchange,
                  const std::string &user_df_basis, bool user_cosx,
                  std::size_t df_exchange_bytes = 0,
                  std::size_t df_store_bytes = 0,
                  std::size_t df_store_limit = 0, std::size_t nocc = 0) {
  using occ::qm::FittingKind;
  using occ::qm::resolve_fitting_basis;

  AccelerationPlan plan;
  plan.df_basis = user_df_basis;
  plan.use_cosx = user_cosx;

  const bool has_exact_exchange = exact_exchange != 0.0;
  // Only the Coulomb is fitted when exchange is COSX or absent: then the
  // Coulomb-only fitting basis (def2/J for def2), as RIJCOSX does.
  auto fitting_kind = [&]() {
    return plan.use_cosx || !has_exact_exchange ? FittingKind::J
                                                : FittingKind::JK;
  };

  switch (policy) {
  case io::RIPolicy::None:
    // Conventional integrals unless the user explicitly asked for DF/COSX.
    break;
  case io::RIPolicy::JK:
    if (plan.df_basis.empty())
      plan.df_basis =
          resolve_fitting_basis(orbital_basis_name, FittingKind::JK);
    plan.use_cosx = false;
    break;
  case io::RIPolicy::COSX:
    plan.use_cosx = has_exact_exchange;
    if (plan.df_basis.empty())
      plan.df_basis = resolve_fitting_basis(orbital_basis_name, fitting_kind());
    break;
  case io::RIPolicy::Auto:
    // Only act if the user hasn't already chosen DF or COSX explicitly.
    if (plan.df_basis.empty() && !plan.use_cosx) {
      const bool by_orbitals =
          nocc > 0 &&
          occ::qm::integral_library() != occ::qm::IntegralLibrary::Libcint;
      const int crossover = by_orbitals ? occ::qm::cosx_nocc_crossover_emint()
                                        : occ::qm::cosx_nbf_crossover();
      if (has_exact_exchange &&
          (by_orbitals ? nocc : nbf) > static_cast<std::size_t>(crossover))
        plan.use_cosx = true;
      // A basis-size threshold alone misses the case that actually fails: the
      // DF-K intermediate scales as nocc x nbf x ndf, so a modest orbital
      // basis with a large fitting basis can exceed the budget well below the
      // crossover. `df_exchange_bytes` is zero when the caller cannot size it.
      if (has_exact_exchange && !plan.use_cosx && df_exchange_bytes > 0 &&
          df_exchange_bytes > df_exchange_memory_budget()) {
        occ::log::info(
            "DF exchange would need {} MiB for its half-transformed "
            "integrals, over the {} MiB budget; using COSX instead",
            df_exchange_bytes / (1024 * 1024),
            df_exchange_memory_budget() / (1024 * 1024));
        plan.use_cosx = true;
      }
      // DF-K is only fast with its 3-centre integrals stored: recomputed every
      // iteration it is several times slower than COSX, so the store's memory
      // limit is a crossover too.
      if (has_exact_exchange && !plan.use_cosx && df_store_limit > 0 &&
          df_store_bytes > df_store_limit) {
        occ::log::info(
            "DF exchange would need {} MiB of stored 3-centre integrals, over "
            "the {} MiB limit (--df-max-memory); using COSX instead",
            df_store_bytes / (1024 * 1024), df_store_limit / (1024 * 1024));
        plan.use_cosx = true;
      }
      plan.df_basis = resolve_fitting_basis(orbital_basis_name, fitting_kind());
    }
    break;
  }
  return plan;
}

/// What an SCF set up by apply_acceleration is for.
/// CoarseGradient keeps COSX on GRIDX1 for the whole SCF, for optimisation
/// steps far from convergence.
enum class AccelerationUse { Energy, Gradient, CoarseGradient, NoCOSX };

/// The COSX grid apply_acceleration sets up, for the log.
inline std::string cosx_grid_description(const io::OccInput &config,
                                         AccelerationUse use) {
  if (config.method.cosx_fixed_grid)
    return occ::numint::cosx_grid_level_to_string(
        config.method.cosx_grid_level);
  if (use == AccelerationUse::CoarseGradient)
    return occ::numint::cosx_grid_level_to_string(
        occ::numint::COSXGridLevel::Grid1);
  return "GRIDX schedule";
}

/**
 * @brief Apply the active acceleration policy (DF / COSX) to an SCF procedure.
 *
 * Works for both HartreeFock and DFT (both expose the DF and COSX setters).
 * COSX is only enabled when there is exact exchange to replace, full-range
 * or long-range (range-separated hybrids).
 *
 * @param use what the SCF is for. Energy runs COSX on ORCA's energy schedule
 *        (GRIDX1 -> GRIDX2, final energy on GRIDX3). Gradient refines on
 *        GRIDX3 so the COSX gradient matches the reported energy. NoCOSX
 *        downgrades COSX to DF exchange (finite-difference Hessians, whose
 *        displaced SCFs do not carry COSX).
 */
template <typename Proc>
void apply_acceleration(Proc &proc, std::size_t nbf, const io::OccInput &config,
                        AccelerationUse use = AccelerationUse::Energy) {
  const bool allow_cosx = use != AccelerationUse::NoCOSX;
  double exchange_factor = 1.0; // HF: full exact exchange
  bool range_separated = false;
  if constexpr (std::is_same<Proc, occ::dft::DFT>::value) {
    exchange_factor = proc.exact_exchange_factor();
    range_separated = proc.range_separated_parameters().omega != 0.0;
  }
  const bool has_exact_exchange = exchange_factor != 0.0 || range_separated;
  // A range-separated hybrid has exact exchange even when its short-range
  // fraction is zero (e.g. LC-omegaPBE): the long-range part still needs a K
  // build, which COSX handles.
  const double cosx_exchange = range_separated ? 1.0 : exchange_factor;

  // Size the DF-K intermediate so the policy can weigh memory as well as
  // basis size. The fitting basis has to be resolved and loaded to count its
  // functions; that happens again in set_density_fitting_basis, but only once
  // per SCF setup rather than per iteration.
  std::size_t df_exchange_bytes = 0, df_store_bytes = 0;
  const int electrons = proc.aobasis().effective_nuclear_charge() -
                        static_cast<int>(config.electronic.charge);
  const std::size_t nocc =
      static_cast<std::size_t>(std::max(electrons, 0) + 1) / 2;
  const std::size_t df_store_limit = df_store_memory_limit(config);
  if (has_exact_exchange && config.method.ri_policy == io::RIPolicy::Auto &&
      config.basis.df_name.empty() && !config.method.use_cosx) {
    const auto aux_name = occ::qm::resolve_fitting_basis(
        config.basis.name, occ::qm::FittingKind::JK);
    if (!aux_name.empty()) {
      try {
        const auto &ao = proc.aobasis();
        auto aux = occ::gto::AOBasis::load(ao.atoms(), aux_name);
        df_exchange_bytes =
            df_exchange_intermediate_bytes(nocc, nbf, aux.nbf());
        if (!config.method.use_direct_df_kernels)
          df_store_bytes = occ::qm::PackedDFStore::bytes_for(
              ao, proc.integral_engine().shellpairs(), aux.nbf());
      } catch (const std::exception &e) {
        occ::log::debug("could not size the DF exchange intermediate: {}",
                        e.what());
      }
    }
  }

  AccelerationPlan accel = plan_acceleration(
      config.method.ri_policy, config.basis.name, nbf, cosx_exchange,
      config.basis.df_name, config.method.use_cosx, df_exchange_bytes,
      df_store_bytes, df_store_limit, nocc);

  if (!allow_cosx && accel.use_cosx) {
    occ::log::warn("COSX not supported here; using DF exchange");
    accel.use_cosx = false;
    // the plan picked a Coulomb-only fit to go with COSX; exchange needs the
    // JK fit unless the user named one
    if (config.basis.df_name.empty())
      accel.df_basis = occ::qm::resolve_fitting_basis(
          config.basis.name, occ::qm::FittingKind::JK);
  }

  // Direct density fitting stores nothing, and Split-RI-J (also storage
  // free) is the faster way to build J without a store. Under the default
  // policy the engine switches to it by itself once the store would not fit.
  // DF exchange instead computes J alongside K in one direct pass.
  const bool split_ri_j =
      config.method.use_split_ri_j ||
      (config.method.use_direct_df_kernels &&
       (accel.use_cosx || !has_exact_exchange));

  // Describe the resolved two-electron treatment in plain terms: how the
  // Coulomb (J) and exact-exchange (K) parts are evaluated. (Aligned labels:
  // "Coulomb  (J):" and "Exchange (K):" are both 13 characters.)
  if (accel.df_basis.empty() && !accel.use_cosx) {
    occ::log::info("Two-electron integrals: exact (4-center)");
  } else {
    if (split_ri_j)
      occ::log::info("Coulomb  (J): Split-RI-J density fitting [{}]",
                     accel.df_basis);
    else if (!accel.df_basis.empty())
      occ::log::info("Coulomb  (J): density fitting [{}]", accel.df_basis);
    else
      occ::log::info("Coulomb  (J): exact (4-center)");

    if (has_exact_exchange) {
      if (accel.use_cosx)
        occ::log::info("Exchange (K): seminumerical exchange (COSX, {})",
                       cosx_grid_description(config, use));
      else if (!accel.df_basis.empty())
        occ::log::info("Exchange (K): density fitting [{}]", accel.df_basis);
      else
        occ::log::info("Exchange (K): exact (4-center)");
    }
  }

  if (!accel.df_basis.empty()) {
    proc.set_density_fitting_basis(accel.df_basis,
                                   config.basis.df_auto_threshold);
    if (config.method.df_max_memory_gb > 0.0)
      proc.set_density_fitting_memory_limit(df_store_limit);
    // Natively the default stores the three-centre integrals when they fit
    // the engine's memory limit; in the browser it is direct, since the
    // nbf^2 x ndf store is what exhausted its heap. The flag forces direct.
    if (config.method.use_direct_df_kernels)
      proc.set_density_fitting_policy(occ::qm::IntegralEngineDF::Policy::Direct);
    if (split_ri_j)
      proc.set_coulomb_method(occ::qm::CoulombMethod::SplitRIJ);
  }

  if (accel.use_cosx) {
    if (config.method.cosx_fixed_grid)
      proc.set_cosx_exchange(config.method.cosx_grid_level);
    else if (use == AccelerationUse::CoarseGradient)
      proc.set_cosx_exchange(occ::numint::COSXGridLevel::Grid1);
    else if (use == AccelerationUse::Gradient)
      proc.set_cosx_grid_schedule(occ::qm::COSXGridSchedule::for_gradients());
    else
      proc.set_cosx_grid_schedule();
    occ::qm::cosx::Settings cosx_settings;
    cosx_settings.screen_threshold = config.method.cosx.screen_threshold;
    cosx_settings.margin = config.method.cosx.margin;
    cosx_settings.f_threshold = config.method.cosx.f_threshold;
    proc.set_cosx_settings(cosx_settings);
  }
}

} // namespace occ::driver
