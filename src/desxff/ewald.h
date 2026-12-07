#pragma once
/// Ewald summation of point multipoles (to rank 3) in a periodic cell, with
/// the tin-foil boundary, for SI Eq. 5's contraction.
///
/// The point interaction 1/r splits into erfc(kappa r)/r, summed over images
/// in real space, and erf(kappa r)/r, summed over reciprocal vectors through
/// the structure factor of the sets,
///
///   S(k) = sum_a exp(i k.r_a) sum_n q_a,n (i k)^n / n!,
///   E = (2 pi / V) sum_{k != 0} exp(-k^2 / 4 kappa^2) / k^2 |S(k)|^2,
///
/// which is SI Eq. 5 with the long-range kernel, every pair and every image
/// once. What it includes and the energy must not -- an atom with itself and
/// with its own molecule in the same cell -- comes off again through
/// erf(kappa r)/r, which is finite at r = 0.
#include <complex>
#include <occ/core/linear_algebra.h>
#include <occ/desxff/kernels.h>
#include <vector>

namespace occ::desxff {

/// D_m = d^m F / ds^m (s = r^2 / 2), m = 0..kPairOrder, of erfc(kappa r)/r.
std::array<double, kPairOrder + 1> erfc_derivatives(double r, double kappa);
/// The same for erf(kappa r)/r, including r = 0.
std::array<double, kPairOrder + 1> erf_derivatives(double r, double kappa);

/// The translations L n (Bohr) with |L n| < rmax, zero first.
std::vector<Vec3> lattice_translations(const Mat3 &lattice, double rmax);

class Ewald {
public:
  /// `lattice` has the cell vectors as columns (Bohr). kappa balances the two
  /// sums for `num_atoms` (klasp's choice); both are cut where the kernels
  /// have fallen to `precision`.
  Ewald(const Mat3 &lattice, int num_atoms, double precision = 1e-12);
  /// The same sums with this kappa (the result must not depend on it).
  void set_kappa(double kappa);

  inline double kappa() const { return m_kappa; }
  inline double real_cutoff() const { return m_real_cutoff; }
  inline double volume() const { return m_volume; }

  /// The reciprocal-space energy of sets q at positions r.
  double reciprocal_energy(const std::vector<Vec3> &r,
                           const std::vector<Set> &q) const;
  /// The reciprocal-space energy's derivatives, times `scale`, added to g
  /// (dE/dr_a, 3 x n), v (dE/dq_a) and the virial W (dE/dF of the cell and
  /// every position deformed by F, lab-frame sets fixed); returns scale times
  /// the energy.
  double add_reciprocal_derivatives(const std::vector<Vec3> &r,
                                    const std::vector<Set> &q, double scale,
                                    Mat3N &g, std::vector<Set> &v,
                                    Mat3 &W) const;
  /// With dipoles d added to the sets of atoms `sites`, the reciprocal
  /// energy is E(0) + g.d + d^T A d / 2: add g (3 per site) and A.
  void add_reciprocal_induction(const std::vector<Vec3> &r,
                                const std::vector<Set> &q,
                                const std::vector<int> &sites, Vec &g,
                                Mat &A) const;
  /// T of erfc(kappa r)/r at R, and of erf(kappa r)/r (R may be 0).
  PairTensor real_tensor(const Vec3 &R) const;
  PairTensor erf_tensor(const Vec3 &R) const;

private:
  Mat3 m_lattice;
  double m_volume{0}, m_precision{0}, m_kappa{0}, m_real_cutoff{0};
  /// half the reciprocal vectors, with twice their prefactor
  std::vector<Vec3> m_k;
  std::vector<double> m_prefactor;
};

} // namespace occ::desxff
