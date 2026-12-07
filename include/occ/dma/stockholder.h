#pragma once
#include <memory>
#include <occ/dma/spherical_atom.h>
#include <occ/core/linear_algebra.h>
#include <occ/dma/mult.h>
#include <occ/qm/wavefunction.h>
#include <vector>

namespace occ::dma {

/// Number of real spherical harmonics through l = 4.
inline constexpr int kNumShapeChannels = 25;

/**
 * @brief Real spherical harmonics through l = 4 for a unit vector.
 *
 * Order: (0,0) (1,-1) (1,0) (1,1) (2,-2)...(2,2) (3,-3)...(3,3) (4,-4)...(4,4),
 * i.e. each l block is a contiguous extension of the previous one, so asking for
 * the first 9 gives exactly the l <= 2 set. Writes `n` values (n <= 25).
 *
 * l = 3 and 4 are here because a sigma-hole is a narrow axial depletion that
 * l <= 2 cannot represent: reconstructing a chlorine's on-axis density ratio at
 * l <= 2 gives 0.805 against a measured 0.75, smearing the hole into the belt.
 * The Lebedev grid the monomer build already runs (74 points, order 13) is exact
 * through l = 13, so the extra ranks cost nothing in accuracy.
 */
inline void real_spherical_harmonics(const Vec3 &u, double *y,
                                     int n = kNumShapeChannels) {
  constexpr double pi = std::numbers::pi_v<double>;
  const double x = u.x(), w = u.y(), z = u.z();
  const double x2 = x * x, w2 = w * w, z2 = z * z;

  y[0] = 0.5 * std::sqrt(1.0 / pi);
  if (n <= 1)
    return;
  const double c1 = std::sqrt(3.0 / (4.0 * pi));
  y[1] = c1 * w;
  y[2] = c1 * z;
  y[3] = c1 * x;
  if (n <= 4)
    return;
  const double c2 = 0.5 * std::sqrt(15.0 / pi);
  y[4] = c2 * x * w;
  y[5] = c2 * w * z;
  y[6] = 0.25 * std::sqrt(5.0 / pi) * (3.0 * z2 - 1.0);
  y[7] = c2 * x * z;
  y[8] = 0.25 * std::sqrt(15.0 / pi) * (x2 - w2);
  if (n <= 9)
    return;
  const double c3a = 0.25 * std::sqrt(35.0 / (2.0 * pi));
  const double c3b = 0.25 * std::sqrt(21.0 / (2.0 * pi));
  y[9] = c3a * w * (3.0 * x2 - w2);
  y[10] = 0.5 * std::sqrt(105.0 / pi) * x * w * z;
  y[11] = c3b * w * (5.0 * z2 - 1.0);
  y[12] = 0.25 * std::sqrt(7.0 / pi) * z * (5.0 * z2 - 3.0);
  y[13] = c3b * x * (5.0 * z2 - 1.0);
  y[14] = 0.25 * std::sqrt(105.0 / pi) * z * (x2 - w2);
  y[15] = c3a * x * (x2 - 3.0 * w2);
  if (n <= 16)
    return;
  const double c4a = 0.75 * std::sqrt(35.0 / (2.0 * pi));
  const double c4b = 0.75 * std::sqrt(5.0 / (2.0 * pi));
  y[16] = 0.75 * std::sqrt(35.0 / pi) * x * w * (x2 - w2);
  y[17] = c4a * w * z * (3.0 * x2 - w2);
  y[18] = 0.75 * std::sqrt(5.0 / pi) * x * w * (7.0 * z2 - 1.0);
  y[19] = c4b * w * z * (7.0 * z2 - 3.0);
  y[20] = 0.1875 * std::sqrt(1.0 / pi) * (35.0 * z2 * z2 - 30.0 * z2 + 3.0);
  y[21] = c4b * x * z * (7.0 * z2 - 3.0);
  y[22] = 0.375 * std::sqrt(5.0 / pi) * (x2 - w2) * (7.0 * z2 - 1.0);
  y[23] = c4a * x * z * (x2 - 3.0 * w2);
  y[24] = 0.1875 * std::sqrt(35.0 / pi) * (x2 * (x2 - 6.0 * w2) + w2 * w2);
}

/**
 * @brief Copy-on-write handle to a monomer's spherically-averaged atoms.
 *
 * Each SphericalAtom holds five dense radial arrays (6000 doubles each by
 * default), and a monomer may be copied for **every placed geometry**
 * (StockholderAtoms::transformed()). Copying the arrays with it dominated a
 * pair evaluation: 80 of the 82 us a naphthalene dimer spent in a spherical-
 * atom electrostatics was that memcpy.
 *
 * The radial profiles are rotation- *and* translation-invariant, so every
 * placed copy can share one immutable buffer. Reads go through operator[] so
 * `atoms[i]` call sites read as for a vector; the rare mutation (build,
 * renormalize_charges) calls mutable_ref(), which detaches first.
 */
class SharedAtoms {
public:
  SharedAtoms()
      : m_p(std::make_shared<std::vector<SphericalAtom>>()) {}

  inline const SphericalAtom &operator[](size_t i) const { return (*m_p)[i]; }
  inline size_t size() const { return m_p->size(); }
  inline bool empty() const { return m_p->empty(); }
  inline auto begin() const { return m_p->begin(); }
  inline auto end() const { return m_p->end(); }
  inline const std::vector<SphericalAtom> &vec() const { return *m_p; }

  /// Detach into a private buffer, then hand out mutable access.
  inline std::vector<SphericalAtom> &mutable_ref() {
    if (m_p.use_count() > 1)
      m_p = std::make_shared<std::vector<SphericalAtom>>(*m_p);
    return *m_p;
  }

private:
  std::shared_ptr<std::vector<SphericalAtom>> m_p;
};

/**
 * @brief A molecule's stockholder (Hirshfeld or ISA) atoms: everything that
 *        can be computed once per monomer and reused at every geometry.
 *
 * Each atom is represented by its spherically-averaged stockholder density plus
 * the multipoles of the aspherical remainder. The spherical part carries the
 * whole atomic charge, so the remainder has **zero monopole** by
 * construction and its leading moment is the dipole.
 *
 * This is the expensive part (one SCF + grids); a model evaluated at many
 * geometries then only touches `atoms` and `multipoles`.
 */
struct StockholderAtoms {
  IVec atomic_numbers;                  ///< (n_atoms), true Z
  Vec nuclear_charges;                  ///< (n_atoms), Z - ECP core electrons
  Mat3N positions;                      ///< (3, n_atoms), bohr
  SharedAtoms atoms;                    ///< spherically-averaged Hirshfeld atoms (shared, COW)
  /// Aspherical remainder in Stone convention, kept in the monomer *body*
  /// frame. It is never rotated in place -- the body->lab rotation is carried in
  /// `rotation` and applied by the Cartesian T-tensor engine (the tested path;
  /// rotating the spherical-harmonic components directly is error-prone).
  std::vector<occ::dma::Mult> multipoles;
  /// Body->lab rotation for `multipoles`. Identity for a freshly built monomer.
  Mat3 rotation{Mat3::Identity()};
  /// Cartesian dipole of the aspherical remainder (lab frame). Used by the
  /// direct Gauss-field terms, which rotate trivially as R d.
  std::vector<Vec3> dipoles;
  Vec charges;                          ///< q_a = Z_a - N_a(inf)
  /// Cartesian traceless quadrupole of the aspherical remainder, Buckingham
  /// convention Q_ij = 1/2 int rho (3 x_i x_j - r^2 d_ij). Kept alongside the
  /// Stone multipoles because the spherical atoms' field is *not* a multipole
  /// (it has penetration), so those terms are evaluated directly from Gauss's
  /// law rather than through the T-tensor engine.
  std::vector<Mat3> quadrupoles;
  /// int delta' r^2 dV per atom: the trace part the traceless quadrupole drops.
  Vec second_moments;

  /// Radial grid the shape channels are sampled on (bohr).
  Vec channel_radii;
  /// Angular channels of each atom's **total** density, in the monomer body
  /// frame: shape_channels[a](c, i) = int rho_a(r_i, Omega) Y_c(Omega) dOmega,
  /// with c running over the 25 real spherical harmonics through l = 4 in the
  /// order of real_spherical_harmonics().
  ///
  /// Row 0 is sqrt(4 pi) times the spherical average, i.e. the spherical atom
  /// the model already treats exactly. **Rows 1.. are therefore exactly the
  /// aspherical remainder d' = w_a rho_mol - rho_a^sph, decomposed by angular
  /// momentum**, which can be integrated against a partner's spherical
  /// potential exactly at every separation (a point-multipole expansion of
  /// that potential diverges once the remainder reaches past the partner's
  /// nearest nucleus, as it does at contact).
  ///
  /// Body frame, like shape_shift: carried through transformed() unrotated,
  /// with consumers taking the interatomic direction into the body frame via
  /// `rotation`.
  std::vector<Mat> shape_channels;

  /// Moments of the same channels, (25, n_atoms), body frame:
  /// shape_moments(c, a) = int rho_a(r) Y_c(Omega) r^l dV for channel c of
  /// degree l (row 0, the monopole, is left zero). For ISA they are integrated
  /// on the molecular grid; for Hirshfeld, from shape_channels.
  Mat shape_moments;

  /// Direction-dependent shift of the repulsive wall, (25, n_atoms), as real
  /// spherical harmonic coefficients through l = 4 in the monomer body frame.
  ///
  ///     delta_a(Omega) = sigmabar_a - sigma_a(Omega)          [bohr]
  ///
  /// where sigma_a(Omega) is the radius at which this atom's own density falls
  /// to `StockholderSettings::shape_isovalue` along Omega, and sigmabar_a is its
  /// angular mean. The l = 0 coefficient is therefore exactly zero: this is a
  /// pure modulation, and the spherically-averaged wall stays the tabulated one.
  ///
  /// The repulsion consumes it as a shift of the *contact distance*, not of the
  /// amplitude:
  ///
  ///     E_rep = k sum_ab S_ab(R + delta_a(Rhat) + delta_b(-Rhat))
  ///
  /// which is the Williams / Stone anisotropic-repulsion form with the shape
  /// function derived from the density rather than fitted. Note this is NOT
  /// equivalent to the multiplicative factor S * w_a * w_b tried previously: a
  /// prefactor is only a *constant* distance shift, and evaluating it at a
  /// radius that moves with R (r* = R/2) makes the implied shift grow with
  /// separation, corrupting the wall's slope rather than just its height.
  ///
  /// An isodensity radius also behaves far better as a function on the sphere
  /// than a density ratio does -- it is smooth, bounded and positive, so the
  /// l <= 4 expansion needs no clamping to stay physical.
  ///
  /// Body frame, like `shape_channels`: carried through `transformed()`
  /// unrotated, with consumers taking the interatomic direction into the body
  /// frame via `rotation`.
  Mat shape_shift;

  /// Radial grid the pro-atoms below live on (bohr).
  Vec proatom_radii;
  /// The partition's converged pro-atom densities -- for ISA the iterated
  /// weight functions, for Hirshfeld the Thakkar free atoms sampled on the same
  /// grid. Feed them to occ::xdm::XDM::set_proatom_densities so the dispersion
  /// is partitioned the same way the electrostatics and repulsion are; passing
  /// the Hirshfeld ones is a no-op by construction, which is how that path is
  /// tested.
  ///
  /// Shared rather than copied: they are rotation- and translation-invariant
  /// like the spherical atoms, and a monomer is copied for every placed
  /// geometry (see SharedAtoms for what that cost the electrostatics).
  std::shared_ptr<const std::vector<Vec>> proatom_densities;

  /// Did the ISA fixed point actually converge, and what did it reach?
  ///
  /// Recorded rather than only logged: the warning goes to a level the Python
  /// bindings do not print by default, so an unconverged partition could be
  /// built, fitted against and shipped with nothing anywhere to show for it.
  /// Hirshfeld leaves these at {true, 0, 0} -- there is no iteration.
  bool isa_converged{true};
  int isa_iterations{0};  ///< Newton steps
  double isa_change{0.0}; ///< largest population change in the last step (e)

  inline size_t size() const { return atoms.size(); }

  /// Rigid-body copy under p -> rotation * p + translation (bohr), matching
  /// occ::qm::Wavefunction::apply_transformation. The spherical Hirshfeld atoms
  /// are rotation-invariant, so they are *shared*, not copied, and only the
  /// positions and the aspherical moments move.
  ///
  /// The Stone multipoles are **not** rotated here: they stay in the body frame
  /// and the composed body->lab rotation is carried in `rotation`, to be applied
  /// by the Cartesian T-tensor kernel. Rotating the spherical-harmonic
  /// components directly (occ::dma Wigner-D) is broken for this data -- Mult
  /// always allocates q at size 121 while the D-matrix is (l+1)^2, so the
  /// product is silently truncated and spherical_to_cartesian<4> then reads past
  /// the end. Only the Cartesian dipole and quadrupole, which feed the direct
  /// Gauss-field terms, are rotated (d -> R d, Q -> R Q R^T).
  StockholderAtoms transformed(const Mat3 &rotation,
                             const Vec3 &translation) const;

  /// Pin each atom's net charge to target_charges(a) by rescaling its spherical
  /// density, and zero the aspherical remainder's monopole so the *total* atomic
  /// monopole is exactly target_charges(a). The monomer net charge (the term
  /// that drives the long-range / CSP lattice sum) then comes from an accurate
  /// source (XDM Hirshfeld charges on the SCF grid), independent of the
  /// partition's build grid -- so that grid can be made coarse/cheap without a charge leak.
  void renormalize_charges(const Vec &target_charges);

  /// Pin the *monomer* net charge with no external per-atom reference.
  ///
  /// ISA has no counterpart to occ::xdm's Hirshfeld charges, and pinning ISA
  /// atoms to Hirshfeld ones would reinstate exactly the inconsistency ISA
  /// removes. What still has to be exact is the monomer net charge -- it drives
  /// the long-range lattice sum, and a coarse build grid leaks a few times
  /// 1e-3 e -- so the leak is shared equally across atoms, keeping the
  /// partition's own charge pattern.
  void renormalize_total_charge(double total_charge);
};

/// Which stockholder partition defines the atomic densities.
enum class StockholderPartition {
  /// Classic Hirshfeld: weights from the Thakkar free-atom promolecule, applied
  /// once. Cheap, and what every parameter in this model was fitted against.
  Hirshfeld,
  /// Iterated Stockholder Atoms (Lillestolen & Wheatley, JCP 129 234101 (2008)):
  /// iterate each atom's weight function until it equals the spherical average
  /// of that atom's own share of the molecular density.
  ///
  /// Why this partition, for this model. The spherical part of each atom is
  /// treated **exactly** here -- penetration included, via the pair tables -- and
  /// only the aspherical remainder d' = w_a rho_mol - rho_a^sph is approximated,
  /// as point multipoles. The partition is therefore pure bookkeeping for the
  /// total: what it decides is how much work d' has to do. ISA minimises exactly
  /// that, by construction.
  ///
  /// This is a *different objective* from DMA's, which is to reproduce the
  /// electrostatic potential from a truncated multipole expansion. Benchmarks
  /// finding DMA better than ISA at that do not carry over: here the spherical
  /// part is not a multipole expansion at all.
  ///
  /// Cost is modest -- the molecular density on the grids is evaluated once and
  /// the iteration only re-weights it -- but it is not free, and the converged
  /// atoms differ enough that every fitted parameter must be refitted.
  ISA,
};

/// Anisotropic wall shift delta_a(u) in bohr for atom `a`, with `u` a unit
/// vector in the LAB frame (it is taken into the body frame here). Returns 0 if
/// the monomer carries no shape data. Diagnostics and fitting; the repulsion
/// inlines the same expression.
double wall_shift(const StockholderAtoms &atoms, size_t a, const Vec3 &u_lab);

/// Settings for building the spherical average.
struct StockholderSettings {
  /// Radii at which the angular average is evaluated. This grid times
  /// lebedev_points is the density-evaluation cost, which dominates the monomer
  /// build (~80%). 800 keeps the monomer net-charge leak <=2e-3 e (within the
  /// molecule-dependent 1e-4..3e-3 range 1600 already produces) at ~2x the speed.
  /// The charge leak is dominated by lebedev_points, not this grid, so this can
  /// be cut for speed while the angular order stays high. A monopole
  /// renormalisation (rescale so the monomer electron count is exact) would make
  /// the net charge leak-free regardless of grid and unlock a further ~3-5x.
  int num_radial_sample{800};
  double r_min{1.0e-4};
  double r_max{20.0};
  /// Lebedev order for the angular average (exact well past the anisotropy of
  /// an atom-in-molecule density).
  int lebedev_points{110};
  /// Grid the radial integrals run on, and the grid each SphericalAtom stores.
  ///
  /// Must be fine enough that N_a(inf) reproduces the atomic charge: stockholder
  /// weights sum to 1 exactly, so electrons lost here appear as a spurious *net
  /// charge* on the monomer and wreck the long-range limit. 200 radii leak
  /// 9e-3 e; 2000 leak 3.5e-5, and the monomer charge is pinned afterwards
  /// regardless.
  ///
  /// It also sets the cost of the electrostatics pair tables, whose 1-D
  /// quadrature runs over this grid once per atom pair per knot. Measured on a
  /// naphthalene homodimer (256 pairs, 90 knots): 6000 -> 0.67 s, 2000 -> 0.23 s
  /// for 0.034 kJ/mol on E_ES and 0.003 on E_rep -- i.e. 3x faster tables and 3x
  /// less memory per atom, for ~1% of the model's own error. The saving grows
  /// with molecule size, since the table build is O(n_atoms^2 * num_radial_fine).
  int num_radial_fine{2000};
  double r_max_fine{25.0};
  /// Maximum rank of the aspherical remainder's multipoles.
  int max_rank{2};

  /// Partition used for the atomic densities.
  ///
  /// A model fitted on top of these atoms (DES-XFF's model0, say) is specific
  /// to the partition it was fitted with.
  ///
  /// Watch renormalize_charges() too: pinning ISA atoms to occ::xdm's
  /// *classic Hirshfeld* charges would reintroduce precisely the inconsistency
  /// ISA is meant to remove.
  StockholderPartition partition{StockholderPartition::ISA};

  /// ISA only: cap on Newton steps. X23 monomers need 5-12.
  int isa_max_iterations{100};
  /// ISA only: convergence target in electrons. Converged when a full Newton
  /// step changes no pro-atom's population, and moves no pro-atom (as an L1
  /// norm weighted like a population), by more than a tenth of this. Newton
  /// converging fast, the charges are then well within this of the optimum.
  ///
  /// This replaces a test on the change per plain/Anderson cycle, which the
  /// iteration's slow mode (rate > 0.999 per cycle on polar or buried atoms)
  /// fooled: at 1e-8 on the profiles, charges were still 1e-3..1e-2 e from the
  /// fixed point.
  double isa_charge_tolerance{1.0e-4};
  /// ISA only: the molecular grid ISA is solved on and the charges and
  /// multipoles are integrated on -- per atom, the DFT grids' radii to this
  /// precision by Lebedev spheres of up to isa_grid_angular points (pruned
  /// near the nucleus), with Stratmann-Scuseria partition weights.
  ///
  /// Each pro-atom is a nonnegative combination of cubic B-splines in r with
  /// one knot per radial shell of the coarsest atom's grid, so it can never
  /// vary faster than the grid resolves, and refining the grid refines the
  /// pro-atoms with it. Knots finer than the shells let the fit chase the
  /// quadrature instead of the density (half a shell apart moves a charge
  /// by 1e-2..6e-2 e at any grid setting). At 1e-16, CO2's, acetic acid's
  /// and hexamine's charges are within ~1e-4 e of those on finer radial
  /// (1e-18, 1e-20) and angular (974) grids; at 1e-14 the coarser knots
  /// move hexamine's by 5e-4 e.
  double isa_grid_radial_precision{1e-16};
  int isa_grid_angular{590};

  /// Density isovalue (e/bohr^3) defining the atomic surface whose radius the
  /// anisotropic wall shift is measured from. 0.002 is the standard molecular
  /// surface isovalue -- a literature constant, not a fitted parameter, which is
  /// the whole point of deriving the anisotropy rather than fitting it. It sits
  /// in the contact region the repulsion actually samples (a free hydrogen
  /// reaches it at 2.5 bohr).
  double shape_isovalue{2.0e-3};

  /// Per-block shell screening tolerance on |phi| for the molecular density
  /// evaluation. <= 0 disables it (dense evaluation).
  ///
  /// This only pays once the molecule is larger than the shells reach: the most
  /// diffuse def2-svp exponents fall below 1e-12 at ~15 bohr, so for anything
  /// smaller than that -- naphthalene spans 13 -- nothing is screened and the
  /// cost is a bounding sphere per block. It is left on because the overhead is
  /// negligible and CSP-sized monomers are past the crossover.
  double screening_threshold{1.0e-12};

  /// Pro-atom density below which an atom is skipped when building stockholder
  /// weights. <= 0 disables it.
  ///
  /// A stockholder weight is a ratio, so an atom contributing 1e-16 to a total
  /// of order 1 changes nothing -- but the pass is O(n_atoms) per grid point,
  /// making an ISA iteration quadratic in atom count, so most of that work is
  /// spent proving distant atoms are absent. Unlike the basis screening this
  /// pays at any molecule size, because it removes the quadratic term rather
  /// than trimming a constant.
  double proatom_screening_threshold{1.0e-16};
};

/**
 * @brief Spherically average each Hirshfeld atom of a monomer wavefunction.
 *
 * Stockholder weights come from occ's Thakkar promolecule (the same densities
 * occ::xdm uses for free-atom volumes), so the partition is consistent with the
 * XDM data used elsewhere in the model.
 */
StockholderAtoms build_stockholder_atoms(const occ::qm::Wavefunction &wfn,
                                     const StockholderSettings &settings = {});

} // namespace occ::dma
