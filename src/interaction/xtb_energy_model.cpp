#include <stdexcept>
#include <occ/interaction/xtb_energy_model.h>
#include <occ/xtb/xtb_calculator.h>

namespace occ::interaction {

// Uses the in-process XtbCalculator; the external-process wrapper exchanges
// fixed-name files in the cwd, which race under parallel dimer evaluation.
XTBEnergyModel::XTBEnergyModel(const crystal::Crystal &crystal,
                               std::vector<int> charges)
    : m_crystal(crystal), m_charges(std::move(charges)) {
  const auto molecules = crystal.symmetry_unique_molecules();
  if (m_charges.empty())
    m_charges.assign(molecules.size(), 0);
  if (m_charges.size() != molecules.size())
    throw std::invalid_argument(
        "XTBEnergyModel: one charge per symmetry-unique molecule");

  for (size_t i = 0; i < molecules.size(); i++) {
    occ::xtb::XtbCalculator calc(molecules[i]);
    calc.set_charge(m_charges[i]);
    m_monomer_energies.push_back(calc.single_point_energy());
    m_partial_charges.push_back(calc.charges());
  }
}

CEEnergyComponents XTBEnergyModel::compute_energy(const core::Dimer &dimer) {
  core::Molecule mol_A = dimer.a();
  core::Molecule mol_B = dimer.b();

  occ::xtb::XtbCalculator calc_AB(dimer);
  calc_AB.set_charge(m_charges[mol_A.asymmetric_molecule_idx()] +
                     m_charges[mol_B.asymmetric_molecule_idx()]);
  double e_a = m_monomer_energies[mol_A.asymmetric_molecule_idx()];
  double e_b = m_monomer_energies[mol_B.asymmetric_molecule_idx()];
  double e_ab = calc_AB.single_point_energy();

  CEEnergyComponents result;
  result.total = e_ab - e_a - e_b;
  result.is_computed = true;
  return result;
}

Mat3N XTBEnergyModel::compute_electric_field(const core::Dimer &) {
  // XTB doesn't provide electric field calculations
  return Mat3N::Zero(3, 1);
}

const std::vector<Vec> &XTBEnergyModel::partial_charges() const {
  return m_partial_charges;
}

} // namespace occ::interaction
