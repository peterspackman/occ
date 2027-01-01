#pragma once
#include <string>

namespace occ::qm {

// Which family of auxiliary (fitting) basis to resolve.
enum class FittingKind {
  JK,          // Coulomb(+exchange) fitting for SCF density fitting
  J,           // Coulomb-only fitting (RI-J with exact, COSX or no exchange)
  Correlation, // RI/C fitting for RI-MP2 / DF-CCSD
};

// Resolve the recommended auxiliary basis name for a given orbital basis.
//
// Consults share/basis/fitting_defaults.json (located via OCC_DATA_PATH /
// set_data_directory): an exact, case-insensitive match on the orbital basis
// name is preferred, otherwise the kind's default is returned. If the data file
// is missing or unreadable, built-in defaults are used. The returned name is a
// basis that can be passed straight to AOBasis::load / load_basis_set.
std::string resolve_fitting_basis(const std::string &orbital_basis_name,
                                  FittingKind kind);

// Number of basis functions above which the automatic acceleration policy
// switches exact exchange from DF-K to seminumerical COSX. Read from
// fitting_defaults.json ("policy.cosx_nbf_crossover"); defaults to 600.
int cosx_nbf_crossover();

// Number of occupied orbitals above which it does so with emint's integrals
// ("policy.cosx_nocc_crossover_emint"; defaults to 75). The cost of stored
// DF-K relative to COSX grows with the occupied orbitals, hardly with the
// basis: 0.5-0.7 for 29 to 47 of them and 1.0-1.2 for 88, in def2-SVP and
// def2-TZVP, on a CPU as well as on a GPU.
int cosx_nocc_crossover_emint();

} // namespace occ::qm
