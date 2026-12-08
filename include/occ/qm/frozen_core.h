#pragma once
#include <algorithm>
#include <occ/gto/shell.h>

namespace occ::qm {

/// Core orbitals to freeze for one atom: the chemical core (PySCF's
/// convention: 1 for Li-Ne, 5 for Na-Ar, 9 for K-Kr, 18 for Rb-Xe, 34 for
/// Cs-Rn, 50 beyond), less the orbitals an ECP already replaces.
inline int frozen_core_orbitals(int atomic_number, int ecp_electrons = 0) {
  int core = 0;
  if (atomic_number > 86)
    core = 50;
  else if (atomic_number > 54)
    core = 34;
  else if (atomic_number > 36)
    core = 18;
  else if (atomic_number > 18)
    core = 9;
  else if (atomic_number > 10)
    core = 5;
  else if (atomic_number > 2)
    core = 1;
  return std::max(0, core - ecp_electrons / 2);
}

/// Core orbitals to freeze for every atom of the basis.
inline int frozen_core_orbitals(const gto::AOBasis &basis) {
  const auto &atoms = basis.atoms();
  const auto &ecp = basis.ecp_electrons();
  int n = 0;
  for (size_t i = 0; i < atoms.size(); i++)
    n += frozen_core_orbitals(atoms[i].atomic_number,
                              i < ecp.size() ? ecp[i] : 0);
  return n;
}

} // namespace occ::qm
