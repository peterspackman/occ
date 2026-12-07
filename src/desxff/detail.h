#pragma once
/// Declarations shared by the DES-XFF sources and nothing else.
#include <occ/desxff/frames.h>
#include <occ/desxff/kernels.h>
#include <occ/desxff/model.h>
#include <vector>

namespace occ::desxff {

/// SI Eq. 5 and its derivatives: dE/dR (R = r_j - r_i) and the potentials
/// dE/dq_i, dE/dq_j.
struct PairDerivatives {
  double energy{0};
  Vec3 dR{Vec3::Zero()};
  Set vi{}, vj{};
};
PairDerivatives contract_derivatives(const Set &qi, const Set &qj,
                                     const double *T);

/// Bonded neighbours of each atom from a bond list.
std::vector<std::vector<int>>
neighbours_from_bonds(int n, const std::vector<std::array<int, 2>> &bonds);

/// Topological classes: start from Z, refine by sorted neighbour classes
/// until the number of classes stops changing.
std::vector<int> topological_classes(const std::vector<int> &atomic_numbers,
                                     const std::vector<std::vector<int>> &nb);

/// One frame per atom from the bond graph at `positions` (3 x n, any unit).
std::vector<LocalFrame> assign_local_frames(
    const std::vector<std::vector<int>> &nb, const Mat3N &positions,
    const std::vector<int> &atomic_numbers, const std::vector<int> &classes);

/// The axis of a frame that is a cross product of two of the geometry's
/// vectors, and so flips under a mirror while the others follow it: a mirror
/// image's local sets are the template's with this axis negated.
int mirror_axis(FrameKind kind);

/// How atom a's frame turns as atoms move: the frame's infinitesimal
/// rotation is dtheta = sum_k J[k] dr_k over k = a, B1, B2, B3 (J[1 + i] for
/// B_i; zero where unused). Mirroring does not change it. A torque tau on the
/// frame (dE = tau . dtheta) is the force J[k]^T tau on atom k.
std::array<Mat3, 4> frame_rotation_derivatives(const LocalFrame &frame, int a,
                                               const Mat3N &positions);

/// dE/dtheta of a lab-frame set q turned by dtheta, given the potential
/// v = dE/dq: the rotation moves each moment's coordinates by dtheta x r.
Vec3 set_torque(const Set &v, const Set &q);

/// The static (permanent, polarising) set is rank <= 2: 10 components.
inline constexpr int kStaticSize = 10;

/// A local-frame polarisability (Voigt xx yy zz xy xz yz) as a matrix.
Mat3 voigt_matrix(const std::array<double, 6> &v);

/// model0's bonds: d < 1.2 (r_i + r_j) with covalent radii
/// H 0.31, C 0.76, N 0.71, O 0.66, S 1.05 Angstrom, other elements occ's
/// covalent radius. Positions in Bohr.
std::vector<std::array<int, 2>>
model0_bonds(const std::vector<int> &atomic_numbers, const Mat3N &positions);

/// The taper: 1 at r <= on, 0 at r >= off, the cubic between (occ::mults'
/// cubic cutoff spline, as klasp's cutoff_spline); on == off is a hard cut.
double taper(double r, double on, double off);
/// Where a cutoff's taper of `width` starts: max(cut / 2, cut - width), or
/// the cutoff itself for width <= 0.
double taper_start(double cutoff, double width);

} // namespace occ::desxff
