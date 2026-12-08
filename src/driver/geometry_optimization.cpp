#include <fmt/os.h>
#include <filesystem>
#include <occ/core/data_directory.h>
#include <occ/core/units.h>
#include <occ/dft/dft.h>
#include <occ/disp/d4.h>
#include <occ/driver/dispersion_setup.h>
#include <occ/driver/acceleration.h>
#include <occ/driver/geometry_optimization.h>
#include <occ/driver/vibrational_analysis.h>
#include <occ/driver/method_parser.h>
#include <occ/opt/geometry_optimizer.h>
#include <occ/opt/lbfgs_optimizer.h>
#include <occ/qm/gradients.h>
#include <occ/qm/hf.h>
#include <occ/qm/scf.h>
#include <occ/solvent/solvation_correction.h>
#include <occ/xdm/xdm.h>
#include <memory>
#include <optional>
#include <tuple>
#include <variant>
#include <occ/xtb/smd_xtb.h>
#include <occ/xtb/xtb_calculator.h>

using occ::core::Molecule;
using occ::dft::DFT;
using occ::io::OccInput;
using occ::qm::HartreeFock;
using occ::qm::SCF;
using occ::qm::SpinorbitalKind;
using occ::qm::Wavefunction;

namespace occ::driver {

occ::gto::AOBasis load_basis_set_opt(const Molecule &m, const std::string &name,
                                    bool spherical) {
  auto basis = occ::gto::AOBasis::load(m.atoms(), name);
  basis.set_pure(spherical);
  log::info("Loaded basis set: {}", spherical ? "spherical" : "cartesian");
  log::info("Number of shells:            {}", basis.size());
  log::info("Number of  basis functions:  {}", basis.nbf());
  log::info("Maximum angular momentum:    {}", basis.l_max());
  return basis;
}

// COSX grid control across optimisation steps. Steps far from convergence
// run the whole SCF and gradient on GRIDX1; the rest use the gradient
// schedule, which converges on GRIDX3. GRIDX1's gradient error is large:
// against GRIDX3, aspirin HF/def2-SVP at a near-converged geometry has errors
// up to 5e-3 Eh/bohr (rms 1.4e-3), more than the gradient itself there. So
// GRIDX1 is used only while the gradient is an order of magnitude above that,
// and the geometry at which a step leaves it is re-evaluated on the gradient
// grids before the optimiser sees it: no step is taken on a GRIDX1 gradient
// that is mostly grid error, and the energy difference between the two grids
// at that geometry moves the optimiser's history onto the new surface.
struct OptCOSXStep {
  bool coarse{false};    // in: fixed GRIDX1 for this step
  bool used_cosx{false}; // out: the SCF ran COSX
};

template <SpinorbitalKind SK, typename P, typename T>
std::pair<Wavefunction, Mat3N>
scf_and_gradient(P &scf_proc, T &proc, const Molecule &m,
                 const OccInput &config, const Wavefunction *prev_wfn,
                 OptCOSXStep *cosx_step, double gradient_precision);

template <typename T, SpinorbitalKind SK>
std::pair<Wavefunction, Mat3N>
run_method_for_optimization(const Molecule &m, const occ::gto::AOBasis &basis,
                            const OccInput &config,
                            const Wavefunction *prev_wfn = nullptr,
                            double energy_change = 1.0,
                            OptCOSXStep *cosx_step = nullptr) {

  // Parse method name to extract dispersion correction
  auto method_spec = parse_method_string(config.method.name);

  T proc = [&]() {
    if constexpr (std::is_same<T, DFT>::value)
      return T(method_spec.base_method, basis, config.method.dft_grid);
    else
      return T(basis);
  }();

  // Same policy as the single-point driver, with COSX refining on GRIDX3 so
  // its analytic gradient matches the energy being minimised.
  const bool coarse = cosx_step && cosx_step->coarse;
  // No density-fitted or COSX gradients for general spinorbitals: unless
  // asked for, use exact integrals rather than fail at the first gradient.
  const io::OccInput *accel_config = &config;
  io::OccInput exact_config;
  if constexpr (SK == SpinorbitalKind::General) {
    if (config.method.ri_policy == io::RIPolicy::Auto) {
      exact_config = config;
      exact_config.method.ri_policy = io::RIPolicy::None;
      accel_config = &exact_config;
    }
  }
  apply_acceleration(proc, basis.nbf(), *accel_config,
                     coarse ? AccelerationUse::CoarseGradient
                            : AccelerationUse::Gradient);

  occ::log::info("Spinorbital kind: {}", spinorbital_kind_to_string(SK));

  // Use adaptive integral precision based on energy change
  double integral_precision = config.method.integral_precision;
  double gradient_precision = config.optimization.gradient_integral_precision;
  
  if (std::abs(energy_change) > config.optimization.tight_gradient_threshold) {
    gradient_precision = config.optimization.early_gradient_integral_precision;
    occ::log::debug("Using looser gradient precision ({:.1e}) for early optimization", 
                    gradient_precision);
  } else {
    occ::log::debug("Using tight gradient precision ({:.1e}) near convergence", 
                    gradient_precision);
  }
  
  occ::log::trace("Setting integral precision: {}", integral_precision);
  proc.set_precision(integral_precision);

  if (!config.solvent.solvent_name.empty()) {
    occ::solvent::SolvationCorrectedProcedure<T> solvated(
        proc, config.solvent.solvent_name, config.solvent.radii_scaling);
    return scf_and_gradient<SK>(solvated, proc, m, config, prev_wfn,
                                cosx_step, gradient_precision);
  }
  return scf_and_gradient<SK>(proc, proc, m, config, prev_wfn, cosx_step,
                              gradient_precision);
}

// The SCF and gradient of one optimisation step. `scf_proc` is the procedure
// the SCF runs (the method itself, or the method in solvent); `proc` is the
// method underneath.
template <SpinorbitalKind SK, typename P, typename T>
std::pair<Wavefunction, Mat3N>
scf_and_gradient(P &scf_proc, T &proc, const Molecule &m,
                 const OccInput &config, const Wavefunction *prev_wfn,
                 OptCOSXStep *cosx_step, double gradient_precision) {
  auto method_spec = parse_method_string(config.method.name);
  const double integral_precision = config.method.integral_precision;
  SCF<P> scf(scf_proc, SK);
  occ::log::trace("Setting system charge: {}", config.electronic.charge);
  occ::log::trace("Setting system multiplicity: {}",
                  config.electronic.multiplicity);
  scf.set_charge_multiplicity(config.electronic.charge,
                              config.electronic.multiplicity);
  if (!config.geometry.point_charges.empty()) {
    scf.set_external_potential(
        occ::qm::PointChargePotential{config.geometry.point_charges});
  }

  if (config.method.orbital_smearing_sigma != 0.0) {
    scf.ctx.mo.smearing.kind = occ::qm::OrbitalSmearing::Kind::Fermi;
    scf.ctx.mo.smearing.sigma = config.method.orbital_smearing_sigma;
  }

  // Use previous wavefunction's MO coefficients as initial guess if available
  if (prev_wfn != nullptr) {
    scf.set_initial_guess_from_wfn(*prev_wfn);
  }

  double e = scf.compute_scf_energy();
  if (cosx_step)
    cosx_step->used_cosx = proc.using_cosx();
  if constexpr (std::is_same<T, DFT>::value) {
    double enlc = proc.post_scf_nlc_correction(scf.ctx.mo);
    if (enlc != 0.0) {
      log::info("Post SCF NLC correction:         {: 20.12f}", enlc);
      e += enlc;
      log::info("Corrected total energy:          {: 20.12f}", e);
    }
  }

  if (config.method.orbital_smearing_sigma != 0.0) {
    log::info("Correlation entropy approx.      {: 20.12f}",
              scf.ctx.mo.smearing.ec_entropy());
    log::info("Free energy                      {: 20.12f}",
              e + scf.ctx.mo.smearing.ec_entropy());
    log::info("Energy (zero point)              {: 20.12f}",
              e + 0.5 * scf.ctx.mo.smearing.ec_entropy());
  }

  auto wfn = scf.wavefunction();

  // Add dispersion energy if specified via method string or --xdm flag
  bool use_xdm = (method_spec.dispersion == "xdm") || config.dispersion.evaluate_correction;
  bool use_d4 = (method_spec.dispersion == "d4");
  bool use_d3 = (method_spec.dispersion == "d3");

  if (use_d4 || use_d3 || use_xdm) {
    if (use_d3) {
      const double e_d3 =
          d3_energy_and_gradient(m.atoms(), method_spec.base_method).first;
      log::info("D3(BJ) dispersion correction:    {: 20.12f}", e_d3);
      wfn.energy.total += e_d3;
      log::info("Dispersion-corrected energy:     {: 20.12f}", wfn.energy.total);
    } else if (use_d4) {
      occ::disp::D4Dispersion disp(m.atoms(), occ::disp::RefqMode::DFT);
      set_d4_functional(disp, method_spec.base_method);
      disp.set_charges_eeq(static_cast<double>(config.electronic.charge));

      double e_d4 = disp.energy();
      log::info("D4 dispersion correction:        {: 20.12f}", e_d4);
      wfn.energy.total += e_d4;
      log::info("Dispersion-corrected energy:     {: 20.12f}", wfn.energy.total);
    } else if (use_xdm) {
      // Check if user specified custom XDM parameters via flags
      std::optional<xdm::XDM::Parameters> xdm_params;
      if (config.dispersion.xdm_a1 != 1.0 || config.dispersion.xdm_a2 != 1.0) {
        xdm_params = xdm::XDM::Parameters{config.dispersion.xdm_a1, config.dispersion.xdm_a2};
      }

      auto [e_xdm, grad_xdm] = xdm::xdm_dispersion_gradient(
          wfn.basis, wfn.mo, config.electronic.charge, method_spec.base_method, xdm_params);

      log::info("XDM dispersion correction:       {: 20.12f}", e_xdm);
      wfn.energy.total += e_xdm;
      log::info("Dispersion-corrected energy:     {: 20.12f}", wfn.energy.total);
    }
  }

  // Set gradient-specific precision if different from SCF precision
  if (gradient_precision != integral_precision) {
    proc.set_precision(gradient_precision);
  }

  occ::qm::GradientEvaluator eval(scf.m_procedure);

  // Enable dispersion gradient if specified via method string or --xdm flag
  if (use_d4 || use_d3 || use_xdm) {
    if (use_d3) {
      const std::string d3_functional = method_spec.base_method;
      eval.set_dispersion_callback(
          [d3_functional](const occ::gto::AOBasis &basis,
                          const occ::qm::MolecularOrbitals &, int) {
            return d3_energy_and_gradient(basis.atoms(), d3_functional);
          });
      occ::log::info("D3(BJ) dispersion gradient enabled for functional: {}",
                     d3_functional);
    } else if (use_d4) {
      eval.set_dispersion_d4(method_spec.base_method);
      occ::log::info("D4 dispersion gradient enabled for functional: {}",
                     method_spec.base_method);
    } else if (use_xdm) {
      // Pass custom XDM parameters to gradient evaluator if specified
      std::optional<xdm::XDM::Parameters> xdm_params;
      if (config.dispersion.xdm_a1 != 1.0 || config.dispersion.xdm_a2 != 1.0) {
        xdm_params = xdm::XDM::Parameters{config.dispersion.xdm_a1, config.dispersion.xdm_a2};
      }
      // XDM lives in occ_xdm (above occ_qm), so inject it as a dispersion
      // callback rather than coupling the gradient evaluator to it directly.
      const std::string xdm_functional = method_spec.base_method;
      eval.set_dispersion_callback(
          [xdm_functional, xdm_params](const occ::gto::AOBasis &basis,
                                       const occ::qm::MolecularOrbitals &mo,
                                       int charge) {
            return occ::xdm::xdm_dispersion_gradient(basis, mo, charge,
                                                     xdm_functional, xdm_params);
          });
      occ::log::info("XDM dispersion gradient enabled for functional: {}",
                     method_spec.base_method);
    }
  }

  // Hartree/Bohr, as the optimizers expect
  Mat3N gradient = eval(wfn.mo);
  return {wfn, gradient};
}

void configure_xtb_calculator(occ::xtb::XtbCalculator &calc,
                              const OccInput &config) {
  calc.set_charge(config.electronic.charge);
  calc.set_num_unpaired_electrons(config.electronic.multiplicity - 1);
  calc.set_spin_polarization(config.electronic.spin_polarization);
  calc.set_temperature(config.electronic.electronic_temperature);
  if (!config.solvent.solvent_name.empty()) {
    calc.set_solvation_model(std::make_shared<occ::xtb::SmdSolvationModel>(
        config.solvent.solvent_name));
  }
}

// Single GFN2-xTB optimization step. Mirrors the run_method_for_optimization
// shape: returns (Wavefunction, gradient in Hartree/Bohr). The
// Wavefunction is a thin wrapper built from XtbCalculator's converged
// state — enough to feed back into the optimizer and to produce the same
// post-step printout as the SCF case.
//
// `cached` (when non-null) holds an XtbCalculator that's reused across opt
// steps: the basis / IntegralEngine / shell tables / γ matrix are all
// geometry-derived caches that get rebuilt cheaply by `update_structure`,
// AND the converged shell charges are seeded as the next SCC's
// initial guess (warm-start). Constructing fresh each step would discard
// both, costing 1× full Gfn2Engine construction + ~3 SCC iterations per
// step.
std::pair<Wavefunction, Mat3N>
run_gfn2_for_optimization(const Molecule &m, const OccInput &config,
                          std::optional<occ::xtb::XtbCalculator> *cached =
                              nullptr) {
  occ::xtb::XtbCalculator *calc_ptr = nullptr;
  std::optional<occ::xtb::XtbCalculator> local;
  if (cached) {
    if (!cached->has_value()) {
      cached->emplace(m);
      configure_xtb_calculator(cached->value(), config);
    } else {
      cached->value().update_structure(m.positions() *
                                        occ::units::ANGSTROM_TO_BOHR);
    }
    calc_ptr = &cached->value();
  } else {
    local.emplace(m);
    configure_xtb_calculator(*local, config);
    calc_ptr = &local.value();
  }
  auto &calc = *calc_ptr;

  auto [e, g] = calc.compute_energy_and_gradient(/*numerical=*/false);
  log::info("GFN2-xTB energy:                {: 20.12f} Ha", e);
  log::info("GFN2-xTB gradient norm:         {: 20.12f} Ha/Bohr", g.norm());

  Wavefunction wfn = calc.to_wavefunction();
  return {wfn, g}; // Hartree/Bohr, as the optimizer expects
}

std::pair<Wavefunction, Mat3N>
optimization_step_driver(const OccInput &config, const Molecule &m,
                         const Wavefunction *prev_wfn = nullptr,
                         double energy_change = 1.0,
                         std::optional<occ::xtb::XtbCalculator> *gfn2_cache =
                             nullptr,
                         OptCOSXStep *cosx_step = nullptr) {
  constexpr auto R = SpinorbitalKind::Restricted;
  constexpr auto U = SpinorbitalKind::Unrestricted;
  constexpr auto G = SpinorbitalKind::General;

  if (!config.basis.basis_set_directory.empty()) {
    occ::log::info("Overriding environment basis set directory with: '{}'",
                   config.basis.basis_set_directory);
    occ::set_data_directory(config.basis.basis_set_directory);
  }
  auto basis = load_basis_set_opt(m, config.basis.name, config.basis.spherical);
  auto method_kind = method_kind_from_string(config.method.name);
  auto guess_sk = determine_spinorbital_kind(
      config.method.name, config.electronic.multiplicity, method_kind);
  auto conf_sk = config.electronic.spinorbital_kind;

  switch (method_kind) {
  case MethodKind::HF: {
    if (guess_sk == U || conf_sk == U)
      return run_method_for_optimization<HartreeFock, U>(m, basis, config, prev_wfn, energy_change, cosx_step);
    else if (guess_sk == G || conf_sk == G)
      return run_method_for_optimization<HartreeFock, G>(m, basis, config, prev_wfn, energy_change, cosx_step);
    else
      return run_method_for_optimization<HartreeFock, R>(m, basis, config, prev_wfn, energy_change, cosx_step);
    break;
  }
  case MethodKind::DFT: {
    if (guess_sk == U || conf_sk == U)
      return run_method_for_optimization<DFT, U>(m, basis, config, prev_wfn, energy_change, cosx_step);
    else if (guess_sk == G || conf_sk == G)
      throw std::runtime_error(
          "Not implemented: DFT general spinorbital gradients");
    else
      return run_method_for_optimization<DFT, R>(m, basis, config, prev_wfn, energy_change, cosx_step);

    break;
  }
  case MethodKind::MP2: {
    throw std::runtime_error(
        "Not implemented: MP2 gradients for geometry optimization");
    break;
  }
  case MethodKind::CCSD:
  case MethodKind::CCSD_T: {
    throw std::runtime_error(
        "Not implemented: coupled-cluster gradients for geometry optimization");
    break;
  }
  case MethodKind::GFN2: {
    // The cavity is rebuilt at each geometry inside the SCC, so the cached
    // calculator stays valid in solvent too.
    return run_gfn2_for_optimization(m, config, gfn2_cache);
  }
  }
  throw std::runtime_error("Unknown method kind for geometry optimization");
}

// Per-step detail for the opt-in step log (--opt-step-log).
void log_step_geometry(fmt::ostream &log, int step, const Molecule &m) {
  const auto &el = m.elements();
  const auto &pos = m.positions();
  log.print("STEP {} INPUT:\n", step);
  log.print("Geometry (Angstrom):\n");
  for (int i = 0; i < el.size(); i++) {
    log.print("  {} {:2d}:  {:12.8f}  {:12.8f}  {:12.8f}\n", el[i].symbol(), i,
              pos(0, i), pos(1, i), pos(2, i));
  }
  log.print("\n");
}

void log_step_results(fmt::ostream &log, int step, const Molecule &m,
                      double energy, const Mat3N &gradient) {
  const auto &el = m.elements();
  log.print("STEP {} RESULTS:\n", step);
  log.print("Energy: {:.12f} Ha\n", energy);
  log.print("|gradient|: {:.8f}\n", gradient.norm());
  log.print("RMS gradient: {:.8f}\n",
            gradient.norm() / std::sqrt(gradient.size()));
  log.print("Max gradient: {:.8f}\n", gradient.cwiseAbs().maxCoeff());
  log.print("Gradient (Hartree/Bohr):\n");
  for (int i = 0; i < el.size(); i++) {
    log.print("  {} {:2d}:  {:11.8f}  {:11.8f}  {:11.8f}\n", el[i].symbol(), i,
              gradient(0, i), gradient(1, i), gradient(2, i));
  }
  log.print("\n");
  log.flush();
}

std::pair<Wavefunction, Mat3N>
energy_and_gradient_at(const OccInput &config, const Molecule &m,
                       const Wavefunction *previous,
                       std::optional<occ::xtb::XtbCalculator> *gfn2) {
  return optimization_step_driver(config, m, previous, 0.0, gfn2);
}

std::pair<Wavefunction, Mat3N> energy_and_gradient(const OccInput &config) {
  Molecule m = config.geometry.molecule();
  // COSX on the gradient grids from the start (no GRIDX1 stage) and tight
  // gradient integrals (energy change 0): one evaluation as a converged
  // optimisation step would make it.
  auto [wfn, g] = optimization_step_driver(config, m, nullptr, 0.0);
  const auto &el = m.elements();
  occ::log::info("Total energy: {:20.12f} Ha", wfn.energy.total);
  occ::log::info("Gradient (Hartree/Bohr):");
  for (int i = 0; i < el.size(); i++)
    occ::log::info("  {:>2s} {:3d}  {:16.10f} {:16.10f} {:16.10f}",
                   el[i].symbol(), i, g(0, i), g(1, i), g(2, i));
  occ::log::info("|g| = {:.10f}  max|g_i| = {:.10f} Ha/Bohr", g.norm(),
                 g.cwiseAbs().maxCoeff());
  return {std::move(wfn), std::move(g)};
}

Wavefunction geometry_optimization(const OccInput &config,
                                   const Vec &initial_mode,
                                   bool *converged_out) {

  Wavefunction wfn;
  Mat3N gradient;
  Molecule m = config.geometry.molecule();
  int current_step{0};
  if (const auto spec = parse_method_string(config.method.name);
      spec.kind == MethodKind::DFT || spec.kind == MethodKind::HF)
    check_dispersion_parameters(m.atoms(), spec.dispersion, spec.base_method);
  
  // Create trajectory filename based on input filename
  std::string traj_filename;
  if (!config.filename.empty()) {
    std::filesystem::path input_path(config.filename);
    std::string basename = input_path.stem().string();
    traj_filename = basename + "_trj.xyz";
  } else {
    traj_filename = "opt_traj.xyz"; // Fallback to original name
  }
  auto traj = fmt::output_file(traj_filename);
  occ::log::info("Writing optimization trajectory to: {}", traj_filename);

  // Set up convergence criteria from config
  occ::opt::ConvergenceCriteria criteria;
  criteria.gradient_rms = config.optimization.gradient_rms;
  criteria.gradient_max = config.optimization.gradient_max;
  criteria.step_rms = config.optimization.step_rms;
  criteria.step_max = config.optimization.step_max;
  criteria.energy_change = config.optimization.energy_change;
  criteria.use_energy_criterion = config.optimization.use_energy_criterion;
  criteria.max_iterations = config.optimization.max_iterations;
  
  // The trust-region optimizer (TRIC or Cartesian) or L-BFGS
  using Optimizers =
      std::variant<occ::opt::GeometryOptimizer, occ::opt::LbfgsOptimizer>;
  const auto &which = config.optimization.optimizer;
  const bool use_lbfgs = which == "lbfgs";
  Optimizers optimizer_variant = [&]() -> Optimizers {
    if (which == "tric" || which == "cartesian") {
      auto settings =
          config.optimization.transition_state
              ? occ::opt::OptimizerSettings::saddle_point(
                    config.optimization.ts_mode)
              : occ::opt::OptimizerSettings{};
      if (which == "cartesian")
        settings.coordinates =
            occ::opt::OptimizerSettings::Coordinates::Cartesian;
      // external charges exert a real net force and torque
      settings.project_net_force_torque =
          config.geometry.point_charges.empty();
      return occ::opt::GeometryOptimizer(m, criteria, settings);
    }
    if (use_lbfgs) {
      if (config.optimization.transition_state)
        throw std::runtime_error("L-BFGS cannot search for a saddle point; "
                                 "use --optimizer tric or cartesian");
      occ::opt::LbfgsSettings settings;
      settings.memory = config.optimization.lbfgs_memory;
      settings.max_step = config.optimization.lbfgs_max_step;
      settings.precondition = config.optimization.lbfgs_precondition;
      return occ::opt::LbfgsOptimizer(m, criteria, settings);
    }
    throw std::runtime_error("Unknown optimizer: " + which);
  }();
  struct {
    Optimizers &v;
    void update(double e, const Mat3N &g) {
      std::visit([&](auto &o) { o.update(e, g); }, v);
    }
    bool step() {
      return std::visit([](auto &o) { return o.step(); }, v);
    }
    Molecule get_next_geometry() const {
      return std::visit([](auto &o) { return o.get_next_geometry(); }, v);
    }
    void shift_energy_reference(double shift) {
      std::visit([&](auto &o) { o.shift_energy_reference(shift); }, v);
    }
  } optimizer{optimizer_variant};
  occ::log::info("Geometry optimization convergence criteria:");
  occ::log::info("  Max gradient:    {:.2e}", criteria.gradient_max);
  occ::log::info("  RMS gradient:    {:.2e}", criteria.gradient_rms);
  occ::log::info("  Max step:        {:.2e}", criteria.step_max);
  occ::log::info("  RMS step:        {:.2e}", criteria.step_rms);
  if (criteria.use_energy_criterion) {
    occ::log::info("  Energy change:   {:.2e} Hartree", criteria.energy_change);
  }
  occ::log::info("  Max iterations:  {}", criteria.max_iterations);

  // Detailed step log, only when asked for
  std::optional<fmt::ostream> step_log;
  if (config.optimization.write_step_log) {
    step_log.emplace(fmt::output_file("occ_step_log.txt"));
    step_log->print("OCC Geometry Optimization Step-by-Step Log\n");
    step_log->print("==========================================\n\n");
  }
  
  // GFN2 stateful cache: reused across opt steps so the basis / engine /
  // shell tables / γ matrix don't get rebuilt every iteration AND the
  // converged shell charges seed the next SCC. Constructed lazily on
  // first GFN2 step. For HF/DFT the existing prev_wfn-based warm-start
  // covers the analogous role.
  std::optional<occ::xtb::XtbCalculator> gfn2_cache;

  // Step 0: Compute initial energy and gradient
  occ::log::info("Computing initial wavefunction for optimization");
  // COSX starts coarse unless the user fixed the grid.
  OptCOSXStep cosx_step;
  cosx_step.coarse = !config.method.cosx_fixed_grid;
  // Largest gradient component (Ha/Bohr) below which GRIDX1 is left: about
  // ten times GRIDX1's own gradient error (5e-3 Ha/Bohr on aspirin).
  constexpr double cosx_fine_gradient = 5e-2;
  // Energy and gradient at a geometry. Returns the energy difference between
  // the gradient grids and GRIDX1 there when this evaluation left GRIDX1.
  auto evaluate = [&](const Molecule &mol, const Wavefunction *prev,
                      double energy_change)
      -> std::tuple<Wavefunction, Mat3N, double> {
    auto [w, g] = optimization_step_driver(config, mol, prev, energy_change,
                                           &gfn2_cache, &cosx_step);
    if (!cosx_step.coarse)
      return {std::move(w), std::move(g), 0.0};
    if (!cosx_step.used_cosx) {
      cosx_step.coarse = false;
      return {std::move(w), std::move(g), 0.0};
    }
    const double gmax = g.cwiseAbs().maxCoeff();
    if (gmax >= cosx_fine_gradient)
      return {std::move(w), std::move(g), 0.0};
    cosx_step.coarse = false;
    occ::log::info("COSX: max gradient {:.2e} Ha/Bohr is near GRIDX1's "
                   "error, re-evaluating this geometry on the gradient grids",
                   gmax);
    auto [wf, gf] = optimization_step_driver(config, mol, &w, energy_change,
                                             &gfn2_cache, &cosx_step);
    const double shift = wf.energy.total - w.energy.total;
    occ::log::info("COSX: GRIDX1 -> gradient grid energy shift {:.10f}", shift);
    return {std::move(wf), std::move(gf), shift};
  };
  std::tie(wfn, gradient, std::ignore) = evaluate(m, nullptr, 1.0);

  // Write initial geometry to trajectory
  const auto &el = m.elements();
  const auto &positions = m.positions();
  traj.print("{}\nStep {} Energy={:.9f}\n", el.size(), current_step, wfn.energy.total);
  for (int i = 0; i < el.size(); i++) {
    traj.print("{} {:12.6f} {:12.6f} {:12.6f}\n", el[i].symbol(),
               positions(0, i), positions(1, i), positions(2, i));
  }
  traj.flush();

  if (step_log) {
    log_step_geometry(*step_log, current_step, m);
    log_step_results(*step_log, current_step, m, wfn.energy.total, gradient);
  }

  occ::log::info("Initial energy:          {:.12f} Ha", wfn.energy.total);
  occ::log::info("Initial RMS gradient:    {:.5e} Ha/Bohr", 
                 gradient.norm() / std::sqrt(gradient.size()));
  occ::log::info("Initial max gradient:    {:.5e} Ha/Bohr", 
                 gradient.cwiseAbs().maxCoeff());

  // Write initial wavefunction if requested
  if (config.optimization.write_wavefunction_steps) {
    std::string wfn_filename = "opt_step_000.owf.json";
    wfn.save(wfn_filename);
    occ::log::debug("Wrote initial wavefunction to {}", wfn_filename);
  }

  // A saddle-point search starts from the computed Hessian
  if (config.optimization.transition_state) {
    occ::log::info("Computing the initial Hessian for the saddle-point search");
    auto vib_config = vibrational_config(config);
    vib_config.save_hessian = false;
    auto &opt = std::get<occ::opt::GeometryOptimizer>(optimizer_variant);
    opt.set_initial_hessian(compute_hessian(config, wfn, vib_config));
    if (initial_mode.size() > 0)
      opt.set_followed_mode(initial_mode);
  }

  // Update optimizer with initial data
  optimizer.update(wfn.energy.total, gradient);
  
  // Main optimization loop
  bool converged = false;
  // the last step's energy change sets the next SCF's integral accuracy
  double last_energy_change = 1.0;

  while (!converged && current_step < criteria.max_iterations) {
    current_step++;
    
    // Take optimization step
    converged = optimizer.step();
    if (converged) {
      occ::log::info("Optimization converged in step {}", current_step);
      break;
    }
    
    // Get new geometry from optimizer
    Molecule m_new = optimizer.get_next_geometry();
    const auto &new_positions = m_new.positions();
    
    if (step_log)
      log_step_geometry(*step_log, current_step, m_new);
    
    occ::log::info("Computing wavefunction for optimization step {}", current_step);
    
    // Compute energy and gradient at new geometry, using previous wavefunction as guess
    double prev_energy = wfn.energy.total;
    double cosx_shift = 0.0;
    std::tie(wfn, gradient, cosx_shift) =
        evaluate(m_new, &wfn, last_energy_change);
    if (cosx_shift != 0.0) {
      // Earlier energies were on GRIDX1: move them onto this surface.
      optimizer.shift_energy_reference(cosx_shift);
      prev_energy += cosx_shift;
    }
    
    // Write geometry to trajectory
    traj.print("{}\nStep {} Energy={:.9f}\n", el.size(), current_step, wfn.energy.total);
    for (int i = 0; i < el.size(); i++) {
      traj.print("{} {:12.6f} {:12.6f} {:12.6f}\n", el[i].symbol(),
                 new_positions(0, i), new_positions(1, i), new_positions(2, i));
    }
    traj.flush();
    
    // Log results for this step
    double energy_change = wfn.energy.total - prev_energy;
    last_energy_change = std::abs(energy_change);
    double rms_gradient = gradient.norm() / std::sqrt(gradient.size());
    double max_gradient = gradient.cwiseAbs().maxCoeff();
    
    if (step_log)
      log_step_results(*step_log, current_step, m_new, wfn.energy.total,
                       gradient);
    
    occ::log::info("Step {:2d} (Cartesian coordinates):", current_step);
    occ::log::info("  Energy:           {:.12f} Ha", wfn.energy.total);
    occ::log::info("  Energy change:    {:.5e} Ha", energy_change);
    occ::log::info("  RMS gradient:     {:.5e} Ha/Bohr", rms_gradient);
    occ::log::info("  Max gradient:     {:.5e} Ha/Bohr", max_gradient);
    
    // Write wavefunction if requested
    if (config.optimization.write_wavefunction_steps) {
      std::string wfn_filename = fmt::format("opt_step_{:03d}.owf.json", current_step);
      wfn.save(wfn_filename);
      occ::log::debug("Wrote wavefunction for step {} to {}", current_step, wfn_filename);
    }
    
    // Update optimizer with new energy and gradient
    optimizer.update(wfn.energy.total, gradient);
  }

  if (converged_out)
    *converged_out = converged;
  if (converged) {
    occ::log::info("Optimization converged successfully after {} steps", current_step);
    if (step_log)
      step_log->print("Optimization converged after {} steps!\n", current_step);
  } else {
    occ::log::warn("Optimization did not converge after {} steps", current_step);
    if (step_log)
      step_log->print("Optimization did not converge after {} steps.\n",
                      current_step);
  }
  
  if (step_log)
    step_log->print("Final energy: {:20.12f} Ha\n", wfn.energy.total);
  occ::log::info("Final energy: {:20.12f}", wfn.energy.total);

  // Write final optimized geometry
  std::string opt_filename;
  if (!config.filename.empty()) {
    std::filesystem::path input_path(config.filename);
    std::string basename = input_path.stem().string();
    opt_filename = basename + "_opt.xyz";
  } else {
    opt_filename = "optimized.xyz"; // Fallback name
  }
  
  auto opt_file = fmt::output_file(opt_filename);
  const auto &final_mol = optimizer.get_next_geometry();
  const auto &final_el = final_mol.elements();
  const auto &final_pos = final_mol.positions();
  
  opt_file.print("{}\nOptimized geometry - Final energy: {:.12f} Ha\n", final_el.size(), wfn.energy.total);
  for (int i = 0; i < final_el.size(); i++) {
    opt_file.print("{} {:12.6f} {:12.6f} {:12.6f}\n", final_el[i].symbol(),
                   final_pos(0, i), final_pos(1, i), final_pos(2, i));
  }
  occ::log::info("Final optimized geometry written to: {}", opt_filename);

  return wfn;
}

// A first-order saddle point has exactly one imaginary frequency.
void report_saddle_point(const core::VibrationalModes &modes) {
  const Vec f = modes.get_all_frequencies();
  std::vector<double> imaginary;
  for (int i = 0; i < f.size(); i++)
    if (f(i) < -50.0) // cm-1; smaller ones are rigid motions or noise
      imaginary.push_back(f(i));
  if (imaginary.size() == 1)
    occ::log::info("First-order saddle point: one imaginary mode, {:.1f}i "
                   "cm-1",
                   -imaginary.front());
  else
    occ::log::warn("Not a first-order saddle point: {} imaginary modes",
                   imaginary.size());
}

std::pair<qm::Wavefunction, core::VibrationalModes> 
geometry_optimization_with_frequencies(const io::OccInput &config,
                                       bool run_frequencies,
                                       const Vec &initial_mode,
                                       bool *converged) {
  auto optimized_wfn = geometry_optimization(config, initial_mode, converged);
  
  core::VibrationalModes vib_modes;
  
  if (run_frequencies) {
    occ::log::info("\n{:=^72s}", "  Post-Optimization Frequency Analysis  ");
    occ::log::info("Geometry optimization completed successfully");
    occ::log::info("Computing vibrational frequencies at optimized geometry...");
    
    const VibrationalAnalysisConfig vib_config = vibrational_config(config);
    try {
      vib_modes = vibrational_analysis(config, optimized_wfn, vib_config);
      if (config.optimization.transition_state)
        report_saddle_point(vib_modes);
    } catch (const std::exception &e) {
      occ::log::error("Failed to compute vibrational frequencies: {}", e.what());
      occ::log::warn("Continuing with optimization result only");
    }
  }
  
  return {optimized_wfn, vib_modes};
}

} // namespace occ::driver
