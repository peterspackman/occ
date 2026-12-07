#pragma once
/// The interface between a periodic energy model and the crystal optimiser
/// (occ/crystal/crystal_relax.h): any source of energies, gradients and
/// stresses for a unit cell of atoms, in the manner of an ASE calculator.
///
/// Units: Bohr, Hartree. Frame: the Cartesian frame of the positions and
/// lattice passed in; the calculator neither rotates nor re-canonicalises the
/// cell. A calculator is built for one structure and keeps its atom order
/// (and anything it derives from that, such as which atoms form a molecule);
/// compute() is then called with that structure's atoms moved and its cell
/// deformed.
///
/// Rigid molecules are the optimiser's business, not the calculator's: the
/// optimiser maps each symmetry-unique molecule's translation and rotation,
/// and the cell strain, to atom positions and a lattice, and takes the atom
/// gradient and strain derivative back through the same map. A model whose
/// energy also depends on orientation-dependent site quantities (local axis
/// frames, rotated multipoles) must therefore fold that torque into its atom
/// gradient; see supports_atom_relaxation().
#include <occ/core/linear_algebra.h>
#include <string>
#include <utility>
#include <vector>

namespace occ::crystal {

struct LatticeCalculatorResult {
  /// Hartree per unit cell
  double energy{0.0};
  /// dE/dr, Hartree/Bohr: one column per atom, in the calculator's order.
  Mat3N gradient;
  /// dE/dF at F = I, Hartree, for the homogeneous deformation that takes
  /// every atom r -> F r and the lattice L -> F L together, i.e. at fixed
  /// fractional coordinates. For an energy invariant under rotation it is
  /// symmetric; it is minus the virial, and the stress is
  /// strain_derivative / V.
  Mat3 strain_derivative{Mat3::Zero()};
  /// Named parts of the energy (Hartree per cell), for reporting only.
  std::vector<std::pair<std::string, double>> components;
};

class LatticeCalculator {
public:
  virtual ~LatticeCalculator() = default;

  /// Energy, gradient and strain derivative with the atoms at `positions`
  /// (Bohr, one column per atom) in the cell `lattice` (Bohr, the cell
  /// vectors as columns).
  virtual LatticeCalculatorResult compute(const Mat3N &positions,
                                          const Mat3 &lattice) = 0;

  /// True if relaxing every atom independently is meaningful: `gradient`
  /// is dE/dr for any displacement of the atoms, and the energy holds each
  /// molecule together (it has intramolecular terms), so there is a
  /// full-atom minimum. False for a rigid-molecule model, whose energy
  /// depends only on each molecule's position and orientation: its atom
  /// gradient (the molecule's force and torque spread over its atoms) and
  /// strain derivative are then exact only for moves that keep each
  /// molecule rigid, which is all a rigid-body relaxation makes. False too
  /// for an intermolecular force field whose gradient is exact for any
  /// move but which has nothing binding a molecule's atoms (DES-XFF): its
  /// molecules would come apart.
  virtual bool supports_atom_relaxation() const = 0;

  /// Called by the optimiser at each structure it accepts (and the start),
  /// and with `force` where it has converged. A calculator whose energy is a
  /// sum over a neighbour list fixed between rebuilds (so that it is smooth
  /// while the list is) rebuilds it here when the structure has moved far
  /// enough, or when forced, and returns true: the energy function has
  /// changed and the optimiser evaluates it again (and, from a converged
  /// point, carries on if it no longer is). The default keeps nothing and
  /// returns false.
  virtual bool update_neighbours(const Mat3N &positions, const Mat3 &lattice,
                                 bool force = false) {
    (void)positions;
    (void)lattice;
    (void)force;
    return false;
  }
};

} // namespace occ::crystal
