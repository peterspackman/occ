#include <occ/core/log.h>
#include <occ/core/units.h>
#include <occ/mults/crystal_optimizer.h>
#include <occ/mults/lbfgs.h>
#include <occ/mults/mstmin.h>

namespace occ::mults {

namespace {
constexpr double kKjPerMol = occ::units::AU_TO_KJ_PER_MOL;
constexpr double kAngstrom = occ::units::BOHR_TO_ANGSTROM;

double gpa_to_au(double p) {
  return p / (occ::units::AU_TO_JOULE /
              std::pow(occ::units::BOHR_TO_METER, 3) * occ::units::PA_TO_GPA);
}
} // namespace

std::function<std::pair<Vec, bool>(
    const occ::crystal::CrystalRelaxSettings::Objective &, const Vec &, double,
    int)>
line_search_minimizer(OptimizationMethod method) {
  using Objective = occ::crystal::CrystalRelaxSettings::Objective;
  auto small = [](const Vec &g, double tol) {
    return g.size() == 0 || g.cwiseAbs().maxCoeff() <= tol;
  };
  switch (method) {
  case OptimizationMethod::LBFGS:
    return [small](const Objective &f, const Vec &x0, double tol,
                   int max_evaluations) {
      LBFGSSettings ls;
      ls.gradient_tol = 0.0;
      ls.energy_tol = 0.0;
      ls.x_tol = 0.0;
      LBFGS lbfgs(ls);
      const auto r = lbfgs.minimize(
          f, x0,
          [&](int, const Vec &, double, const Vec &g) {
            return !small(g, tol);
          },
          max_evaluations);
      return std::make_pair(r.x, small(r.final_gradient, tol));
    };
  case OptimizationMethod::MSTMIN:
    return [small](const Objective &f, const Vec &x0, double tol,
                   int max_evaluations) {
      MSTMINSettings ms;
      ms.gradient_tol = 0.0;
      ms.step_tol = 0.0;
      ms.energy_tol = 0.0;
      ms.max_function_evaluations = max_evaluations;
      MSTMIN mstmin(ms);
      const auto r = mstmin.minimize(
          f, x0,
          [&](int, const Vec &, double, const Vec &g) {
            return !small(g, tol);
          },
          max_evaluations);
      return std::make_pair(r.x, small(r.final_gradient, tol));
    };
  case OptimizationMethod::TrustRegion:
  case OptimizationMethod::TrustRegionBFGS:
    break;
  }
  return {};
}

CrystalEnergySetup
CrystalOptimizer::apply(CrystalEnergySetup setup,
                        const CrystalOptimizerSettings &settings) {
  setup.cutoff_radius = settings.neighbor_radius;
  setup.use_ewald = settings.use_ewald;
  setup.max_interaction_order = settings.max_interaction_order;
  setup.force_field = settings.force_field;
  setup.pair_switch_width = settings.switch_width;
  setup.neighbor_skin = settings.switch_width > 0.0 ? settings.neighbor_skin
                                                    : 0.0;
  return setup;
}

CrystalOptimizer::CrystalOptimizer(CrystalEnergySetup setup,
                                   const CrystalOptimizerSettings &settings)
    : m_settings(settings), m_calculator(apply(std::move(setup), settings)),
      m_structure(m_calculator.structure()) {
  if (!m_settings.use_symmetry)
    m_structure.symmetry.clear();
  m_initial_states =
      m_calculator.states(m_structure.positions, m_structure.lattice);
  m_states = m_initial_states;
}

int CrystalOptimizer::num_parameters() const {
  return occ::crystal::SymmetricCoordinates(m_structure,
                                            occ::crystal::RelaxMode::Rigid,
                                            m_settings.optimize_cell)
      .size();
}

CrystalOptimizerResult CrystalOptimizer::optimize() {
  occ::crystal::CrystalRelaxSettings s;
  s.relax_cell = m_settings.optimize_cell;
  s.use_symmetry = m_settings.use_symmetry;
  s.pressure = gpa_to_au(m_settings.external_pressure_gpa);
  s.gradient_tolerance = m_settings.gradient_tolerance / kKjPerMol * kAngstrom;
  s.max_iterations = m_settings.max_iterations;
  s.minimizer = line_search_minimizer(m_settings.method);
  const auto r = occ::crystal::relax_crystal(m_calculator, m_structure, s);

  CrystalOptimizerResult out;
  const double z = static_cast<double>(m_initial_states.size());
  out.initial_energy = r.initial.energy * kKjPerMol / z;
  out.final_energy = r.final.energy * kKjPerMol / z;
  out.electrostatic_energy = r.final.components.at(0).second * kKjPerMol / z;
  out.repulsion_dispersion_energy =
      r.final.components.at(1).second * kKjPerMol / z;
  out.pressure_volume_energy = (r.enthalpy - r.final.energy) * kKjPerMol / z;
  out.iterations = r.iterations;
  out.function_evaluations = r.evaluations;
  out.converged = r.converged;
  out.termination_reason = r.termination;
  m_states = m_calculator.states(r.positions, r.lattice);
  out.final_states = m_states;
  out.relaxation = r;
  return out;
}

} // namespace occ::mults
