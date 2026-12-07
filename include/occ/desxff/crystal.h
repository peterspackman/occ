#pragma once
/// A crystal's unit cell as DES-XFF placed molecules.
#include <occ/crystal/crystal.h>
#include <occ/desxff/evaluator.h>

namespace occ::desxff {

struct UnitCell {
  std::vector<PlacedMolecule> molecules;
  Mat3 lattice; ///< cell vectors as columns, Bohr
};

/// Every molecule of the crystal's unit cell on its template: template u is
/// symmetry-unique molecule u, atoms in occ's order. Throws if a template's
/// reference geometry is not that molecule's (so a model whose atoms are in
/// another order is refused, not misread).
UnitCell unit_cell(const Model &model, const occ::crystal::Crystal &crystal);

} // namespace occ::desxff
