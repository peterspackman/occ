#include <occ/desxff/calculator.h>

namespace occ::desxff {

CrystalCalculator::CrystalCalculator(const Model &model,
                                     std::vector<PlacedMolecule> molecules,
                                     EvaluatorSettings settings)
    : m_model(model), m_molecules(std::move(molecules)),
      m_settings(settings) {}

occ::crystal::PeriodicStructure CrystalCalculator::structure(
    const Mat3 &lattice,
    std::vector<occ::crystal::SymmetryOperation> symmetry) const {
  occ::crystal::PeriodicStructure s;
  int n = 0;
  for (const auto &m : m_molecules)
    n += m.positions.cols();
  s.atomic_numbers.resize(n);
  s.positions.resize(3, n);
  int i = 0;
  for (const auto &m : m_molecules) {
    const auto &t = m_model.molecules[m.template_index];
    std::vector<int> idx;
    for (int a = 0; a < m.positions.cols(); ++a, ++i) {
      s.atomic_numbers(i) = t.atomic_numbers[a];
      s.positions.col(i) = m.positions.col(a);
      idx.push_back(i);
    }
    s.molecules.push_back(std::move(idx));
  }
  s.lattice = lattice;
  s.symmetry = std::move(symmetry);
  return s;
}

std::vector<PlacedMolecule>
CrystalCalculator::place(const Mat3N &positions) const {
  auto out = m_molecules;
  int i = 0;
  for (auto &m : out) {
    m.positions = positions.middleCols(i, m.positions.cols());
    i += static_cast<int>(m.positions.cols());
  }
  if (i != positions.cols())
    throw std::invalid_argument("DES-XFF: wrong number of atoms");
  return out;
}

occ::crystal::LatticeCalculatorResult
CrystalCalculator::compute(const Mat3N &positions, const Mat3 &lattice) {
  const auto placed = place(positions);
  const auto g = Evaluator(m_model, placed, lattice, m_settings).gradient();
  occ::crystal::LatticeCalculatorResult out;
  m_terms = g.energy;
  out.energy = g.energy.total();
  out.gradient = g.atoms;
  // the evaluator's strain moves each molecule rigidly with its centre (the
  // mean of its atoms); deforming the molecule too adds its atoms' part
  out.strain_derivative = g.strain;
  int i = 0;
  for (const auto &m : placed) {
    const Vec3 c = m.positions.rowwise().mean();
    for (int a = 0; a < m.positions.cols(); ++a, ++i)
      out.strain_derivative +=
          g.atoms.col(i) * (m.positions.col(a) - c).transpose();
  }
  out.components = {{"es", g.energy.es},   {"ex", g.energy.ex},
                    {"ds", g.energy.ds},   {"ind", g.energy.ind},
                    {"datm", g.energy.datm}, {"core", g.energy.core}};
  return out;
}

} // namespace occ::desxff
