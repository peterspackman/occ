#pragma once
#include <occ/core/linear_algebra.h>
#include <vector>

/// Rigid-body pieces of the `Rigid` packing comparison (after klasp): every
/// molecule is a placement (centroid c, orthogonal orientation M) of one body,
/// so two placements differ by
///     RMSD^2 = |c_a - c_b|^2 + (2/m) (tr G - max_Q tr(M_a^T M_b Q G))
/// with G the body's gyration tensor and Q its own symmetry operations,
/// improper ones included (a planar body is carried onto itself by the mirror
/// in its plane).
namespace occ::descriptors::rigid {

/// Handedness of a fitted orthogonal transform.
enum class Handedness {
  Proper,   ///< a rotation
  Improper, ///< a rotation-reflection
  /// whichever fits better; a rank-deficient (planar or collinear) fit, which
  /// both fit equally, is proper
  Best,
};

/// The orthogonal R maximising tr(R H) for the covariance
/// H = sum_k (from_k - from_bar)(onto_k - onto_bar)^T, i.e. taking `from` onto
/// `onto`.
Mat3 rotation_from_covariance(const Mat3 &covariance, Handedness handedness);

/// Kabsch: R and t with onto ~ R from + t (both 3 x n). Returns the RMSD.
double kabsch_fit(const Mat3N &from, const Mat3N &onto, Handedness handedness,
                  Mat3 &rotation, Vec3 &translation);

struct RigidBody {
  IVec atomic_numbers;         ///< the counted atoms
  Mat3N positions;             ///< counted atoms, centroid at the origin
  Mat3 gyration{Mat3::Zero()}; ///< sum_k p_k p_k^T
  double trace_gyration{0.0};
  std::vector<Mat3> operations; ///< own symmetry, identity first
  /// (Q G)^T for each operation, so tr(P Q G) is a dot product with P
  std::vector<Mat3> qg_transposed;
  bool heavy_only{false};       ///< whether hydrogens were left out

  int size() const { return static_cast<int>(atomic_numbers.size()); }
  /// Which of a molecule's atoms this body counts.
  std::vector<int> counted(const IVec &atomic_numbers) const;
};

/// The body of a molecule's counted atoms (heavy atoms with `heavy_only`),
/// with its own symmetry found at `symmetry_tolerance` Angstrom.
RigidBody make_rigid_body(const IVec &atomic_numbers, const Mat3N &positions,
                          bool heavy_only, double symmetry_tolerance = 0.05);

/// The orthogonal operations carrying every atom of a centred body onto one of
/// its element within `tolerance`, the identity first: from the inertia axes
/// (a planar body's mirror, a linear body's mirrors and inversion) and from
/// where a reference triangle of atoms can go, closed under composition.
std::vector<Mat3> self_symmetry_operations(const IVec &atomic_numbers,
                                           const Mat3N &centred,
                                           double tolerance);

struct BodyPlacement {
  Vec3 centroid{Vec3::Zero()};
  Mat3 orientation{Mat3::Identity()}; ///< body to crystal; det may be -1
  double rmsd{0.0};                   ///< of the fit, Angstrom
  bool ok{false};                     ///< false: not this molecule
};

/// Place the body onto a molecule's atoms: atom correspondence seeded from
/// sorted intramolecular distances and from congruent triangles, refined by
/// alternating Kabsch and assignment. Mirror-image fits are accepted.
BodyPlacement fit_to_body(const RigidBody &body, const IVec &atomic_numbers,
                          const Mat3N &positions, int max_iterations = 8);

/// Squared RMSD between two placements of the body, minimised over its own
/// operations; `best_operation` receives the operation that achieved it.
inline double placement_rmsd2(const RigidBody &body, const Vec3 &ca,
                              const Mat3 &ma, const Vec3 &cb, const Mat3 &mb,
                              int *best_operation = nullptr) {
  const double dc2 = (ca - cb).squaredNorm();
  if (best_operation)
    *best_operation = 0;
  if (body.size() == 0)
    return dc2;
  const Mat3 p = ma.transpose() * mb;
  double best = -1e300;
  for (size_t o = 0; o < body.qg_transposed.size(); o++) {
    const double tr = p.cwiseProduct(body.qg_transposed[o]).sum();
    if (tr > best) {
      best = tr;
      if (best_operation)
        *best_operation = static_cast<int>(o);
    }
  }
  const double orient = 2.0 * (body.trace_gyration - best) / body.size();
  return dc2 + (orient > 0.0 ? orient : 0.0);
}

} // namespace occ::descriptors::rigid
