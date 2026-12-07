#pragma once
/// The DMA force field (CrystalEnergy: distributed multipoles plus
/// Buckingham repulsion-dispersion) as a LatticeCalculator, for
/// occ::crystal::relax_crystal.
#include <occ/crystal/crystal_relax.h>
#include <occ/mults/crystal_energy.h>
#include <occ/mults/crystal_energy_setup.h>

namespace occ::mults {

class CrystalCalculator : public occ::crystal::LatticeCalculator {
public:
  /// The atom order is setup.molecules' atoms in turn (from_crystal's: the
  /// crystal's unit cell molecules, as occ::crystal::periodic_structure).
  explicit CrystalCalculator(CrystalEnergySetup setup);

  /// The molecules' atoms as a structure (Bohr), molecules as rigid groups,
  /// with the setup's crystal's symmetry if it has one.
  occ::crystal::PeriodicStructure structure() const;

  /// The model is rigid-body: each molecule's position (centre of mass) and
  /// orientation are fitted to its atoms (exact for a rigid move of the
  /// body), the energy evaluated over the current neighbour list, and the
  /// molecule's force and torque spread over its atoms:
  ///   g_a = (m_a / M) dE/dc + lambda x d_a,  I lambda = tau,
  /// with d_a the atom's offset from the centre of mass and I the atoms'
  /// geometric inertia tensor. Any spreading with the right sum and moment
  /// is exact for rigid moves, and this one is the gradient of the energy
  /// at the fitted pose to first order. The strain derivative is
  /// CrystalEnergy's (centres moving with the cell) plus sum_a g_a d_a^T.
  occ::crystal::LatticeCalculatorResult compute(const Mat3N &positions,
                                                const Mat3 &lattice) override;
  bool supports_atom_relaxation() const override { return false; }

  /// The neighbour list is built `neighbor_skin` beyond the cutoff
  /// (CrystalEnergy::set_pair_switch) and rebuilt here only when it may no
  /// longer hold every pair within the cutoff: when 2u + e (r_c + skin) >
  /// skin, with u the largest move of any atom from where the cell's
  /// deformation since the build takes it, and e the deformation's size
  /// (spectral norm of F - I). With the pair switch the energy does not
  /// depend on the list, so a rebuild changes nothing and this returns
  /// false; without it (hard cutoffs, skin 0) the list is rebuilt when
  /// anything has moved, and the energy function changes with it.
  bool update_neighbours(const Mat3N &positions, const Mat3 &lattice,
                         bool force = false) override;

  /// The molecules' states at these atoms (Angstrom, as CrystalEnergy
  /// takes them), with the energy model moved to this cell and, if
  /// `rebuild`, its neighbour list rebuilt.
  std::vector<MoleculeState> states(const Mat3N &positions,
                                    const Mat3 &lattice, bool rebuild = true);
  CrystalEnergy &energy() { return m_energy; }
  const CrystalEnergy &energy() const { return m_energy; }

private:
  struct Body {
    std::vector<int> atoms;
    Mat3N body;  ///< body frame, about the centre of mass, Angstrom
    Vec masses;
    int parity{1};
  };
  CrystalEnergy m_energy;
  std::vector<Body> m_bodies;
  IVec m_numbers;
  Mat3 m_lattice; ///< Bohr, at construction
  std::vector<occ::crystal::SymmetryOperation> m_symmetry;
  Mat3N m_positions; ///< Bohr, at construction
  bool m_have_neighbours{false};
  Mat3N m_built_positions; ///< Bohr, at the last rebuild
  Mat3 m_built_lattice;    ///< Bohr, at the last rebuild
};

} // namespace occ::mults
