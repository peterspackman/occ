#pragma once
/// DES-XFF as a LatticeCalculator: the energy of a periodic cell of its
/// molecules, for occ::crystal::relax_crystal.
#include <occ/crystal/crystal_relax.h>
#include <occ/desxff/evaluator.h>

namespace occ::desxff {

class CrystalCalculator : public occ::crystal::LatticeCalculator {
public:
  /// `molecules` fixes the atom order (each molecule's atoms in turn), the
  /// templates and the mirrored flags; their positions are only the start.
  CrystalCalculator(const Model &model, std::vector<PlacedMolecule> molecules,
                    EvaluatorSettings settings = {});

  /// The molecules' atoms as a structure in `lattice` (Bohr), with the
  /// molecules as rigid groups and the given symmetry.
  occ::crystal::PeriodicStructure
  structure(const Mat3 &lattice,
            std::vector<occ::crystal::SymmetryOperation> symmetry = {}) const;

  /// The energy, every atom's gradient (the local frames' torques folded
  /// into the atoms that define them) and the strain derivative.
  occ::crystal::LatticeCalculatorResult compute(const Mat3N &positions,
                                                const Mat3 &lattice) override;

  /// No: the atom gradient is exact for any move of any atom, but DES-XFF
  /// has no intramolecular terms, so nothing holds a molecule together and
  /// a full-atom relaxation tears the molecules apart (UREAXX: a collapses
  /// from 5.5 to 2.8 A and the "lattice energy" passes -10000 kJ/mol).
  bool supports_atom_relaxation() const override { return false; }

  /// The molecules at `positions` (Bohr, this calculator's order).
  std::vector<PlacedMolecule> place(const Mat3N &positions) const;
  /// The terms of the last compute() (Hartree per cell).
  const Terms &terms() const { return m_terms; }

private:
  Model m_model;
  std::vector<PlacedMolecule> m_molecules;
  EvaluatorSettings m_settings;
  Terms m_terms;
};

} // namespace occ::desxff
