#pragma once
#include <occ/interaction/pair_energy.h>

namespace occ::interaction {

class EnergyModelBase {
public:
  virtual ~EnergyModelBase() = default;
  virtual CEEnergyComponents compute_energy(const core::Dimer &dimer) = 0;
  virtual Mat3N compute_electric_field(const core::Dimer &dimer) = 0;
  virtual const std::vector<Vec> &partial_charges() const = 0;
  virtual double coulomb_scale_factor() const = 0;
  virtual void compute_total_energy(CEEnergyComponents &components) const {}

  /// Whether this model can supply the pieces the crystal-field polarization
  /// partitioning needs. A model that says no is left on pairwise
  /// polarization, and the lattice calculator says so instead of silently
  /// producing the pairwise answer under a --crystal-polarization flag.
  virtual bool supports_crystal_field_polarization() const { return false; }

  /// Isotropic atomic polarizabilities for `molecule`, atomic units.
  virtual Vec get_polarizabilities(const core::Molecule &) const {
    return Vec();
  }

  /// Per-atom damping trigger on `dimer`'s A monomer, in whatever units the
  /// model's own polarization damping uses. Accumulated over neighbours the
  /// same way the field is, so a crystal-field polarization is damped by the
  /// total contact overlap rather than by any one pair's. Empty = undamped.
  virtual Vec compute_polarization_damping_trigger(const core::Dimer &) const {
    return Vec();
  }

  /// Polarizabilities scaled by this model's own polarization damping at the
  /// given accumulated trigger. The crystal-field partitioning is linear in
  /// alpha, so scaling here is what keeps the energy it redistributes equal to
  /// the damped total -- pass undamped alpha and it will hand out more
  /// polarization than the model actually has.
  virtual Vec get_damped_polarizabilities(const core::Molecule &molecule,
                                          const Vec &) const {
    return get_polarizabilities(molecule);
  }

  /// Polarization energy of `molecule` in a field it did not itself generate,
  /// in atomic units. `damping_trigger` may be empty.
  virtual double compute_crystal_field_polarization_energy(
      const core::Molecule &, const Mat3N &,
      const Vec & = Vec()) const {
    return 0.0;
  }
};

} // namespace occ::interaction
