#pragma once
#include <cmath>
#include <numbers>
#include <occ/core/interpolator.h>
#include <occ/core/linear_algebra.h>
#include <utility>

namespace occ::dma {

/**
 * @brief Electrostatics of a spherical atomic charge distribution.
 *
 * A point nucleus Z at the origin plus a spherically symmetric electron density
 * rho(r). Two flavours are in use:
 *
 *  - free (Thakkar) atoms, which are neutral;
 *  - spherically-averaged stockholder atoms, which are **charged**.
 *
 * The net charge matters for the asymptotics. Outside the tabulated range a
 * neutral atom has V -> 0 and G -> const, but a charged one has V -> q_net/r and
 * G growing *linearly*. Getting that wrong silently destroys the long-range
 * q_a q_b / R limit of the pair energy.
 *
 * All quantities atomic units: r in bohr, rho in e/bohr^3, energies in hartree.
 */
class SphericalAtom {
public:
  SphericalAtom() = default;

  /**
   * @brief Build from a tabulated radial density.
   * @param nuclear_charge  Z, or Z - ECP core electrons for an ECP basis
   * @param radii           strictly increasing radial grid (bohr)
   * @param rho             electron density at each radius (e/bohr^3, >= 0)
   */
  SphericalAtom(double nuclear_charge, const Vec &radii, const Vec &rho);

  /// Free (neutral) Thakkar atom for an element.
  static SphericalAtom thakkar(int atomic_number);

  /// The **screened** nuclear charge this atom was built with: Z for an
  /// all-electron basis, Z - ECP core electrons otherwise. Deliberately not
  /// called atomic_number(): for iodine with def2-ECP it is 25, and anything
  /// treating it as an element identifier would silently get manganese.
  inline double nuclear_charge() const { return m_z; }

  /// Net charge Z_eff - N(inf): ~0 for a free atom, the Hirshfeld charge
  /// otherwise.
  inline double net_charge() const { return m_z - m_n_total; }

  /// Total electrons N(inf).
  inline double num_electrons() const { return m_n_total; }

  /// Electron density rho(r); 0 beyond the tabulated range.
  double rho(double r) const;

  /// Enclosed electron count N(r) = int_0^r 4 pi t^2 rho(t) dt.
  double enclosed_electrons(double r) const;

  /// Effective enclosed charge Q_eff(r) = Z - N(r), i.e. r^2 * E_field(r).
  inline double effective_charge(double r) const {
    return m_z - enclosed_electrons(r);
  }

  /// Total electrostatic potential V(r) (nucleus + electrons).
  double potential(double r) const;

  /// dV/dr = -Q_eff(r)/r^2. The radial electric field is -dV/dr.
  double potential_gradient(double r) const;

  /// d2V/dr2 = 4 pi rho(r) + 2 Q_eff(r)/r^3.
  double potential_hessian(double r) const;

  /// G(r) = int_0^r t V(t) dt, the kernel used by spherical_pair_energy().
  double g_kernel(double r) const;

  /// rho(r), N(r) and V(r) from a **single** grid lookup.
  ///
  /// The electrostatics inner loop needs all three (plus the Hessian, which is
  /// built from them) at the same radius for every atom pair of every geometry.
  /// Calling rho()/enclosed_electrons()/potential()/potential_hessian()
  /// separately repeats the grid search five times; this does it once, and
  /// short-circuits entirely on the analytic asymptotics outside the grid.
  struct RadialSample {
    double rho{0.0};
    double n_enclosed{0.0};
    double v{0.0};
  };
  RadialSample sample(double r) const;

  /// d2V/dr2 from an already-taken sample: 4 pi rho + 2 Q_eff / r^3.
  inline double potential_hessian(const RadialSample &s, double r) const {
    const double t = std::max(r, 1e-30);
    return 4.0 * std::numbers::pi_v<double> * s.rho + 2.0 * (m_z - s.n_enclosed) / (t * t * t);
  }

  const Vec &radii() const { return m_r; }
  const Vec &density() const { return m_rho; }

  /// Rescale the density so N(inf) = n_target, keeping the radial shape but
  /// fixing the electron count (hence net charge). Lets the CSP-critical charge
  /// come from an accurate source (XDM Hirshfeld charges on the SCF grid) while
  /// the shape is built on a coarse, cheap grid. No-op if empty.
  void renormalize_electrons(double n_target);

private:
  void build(const Vec &radii, const Vec &rho);

  /// Index j with m_r(j) <= r <= m_r(j+1), plus the interpolation fraction.
  ///
  /// The grids used here are geometric (occ::dma::geomspace), so the bracket
  /// is a closed form rather than a binary search over 6000 points -- which is
  /// what the electrostatics inner loop was spending most of its time on. The
  /// two correction steps run at most once each and make the result bit-exact
  /// against the search, so this is a pure speedup, not an approximation. Falls
  /// back to the search for a non-geometric grid.
  std::pair<Eigen::Index, double> locate(double r) const;


  double m_z{0.0};
  double m_r_min{0.0}, m_r_max{0.0};
  double m_n_total{0.0}, m_g_max{0.0};
  Vec m_r, m_rho, m_n, m_v, m_g;
  bool m_geometric{false};
  double m_log_r0{0.0}, m_inv_dlog{0.0};
  // Interpolation is done on the tabulated arrays directly (log-spaced grid),
  // so lookups stay exact at the sample points and the asymptotic forms above
  // take over outside the range.
};

/**
 * @brief Exact Coulomb interaction of two spherical atoms at separation R.
 *
 * Both distributions are spherically symmetric, so the 6-D integral collapses to
 * a single 1-D quadrature. Atom a's total charge distribution is
 * Z_a delta(r) - rho_a(r), so against atom b's *total* potential V_b:
 *
 *   E_ab(R) = Z_a V_b(R) - int rho_a(r) V_b(|r - R|) d^3r
 *
 * and the angular part has a closed form, leaving
 *
 *   E_ab(R) = Z_a V_b(R) - (2 pi / R) int r rho_a(r) [G_b(r+R) - G_b(|r-R|)] dr
 *
 * The integrand is finite everywhere (s V(s) -> Z as s -> 0). Penetration is
 * exact; at long range this tends to q_a q_b / R. No two-electron integrals.
 *
 * @param R separation in bohr (> 0)
 */
double spherical_pair_energy(const SphericalAtom &a, const SphericalAtom &b,
                             double R);

/**
 * @brief The density overlap int rho_a(r) rho_b(r - R) dr of two spherical
 * atoms a distance R apart (bohr), by a cylindrical quadrature about their
 * axis (step 0.1 bohr; densities sampled every 0.04 bohr to 14 bohr). First-
 * order exchange repulsion is proportional to it (Wheatley and Price).
 */
double density_overlap(const SphericalAtom &a, const SphericalAtom &b,
                       double R);


} // namespace occ::dma
