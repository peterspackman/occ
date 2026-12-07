#pragma once
/// Local frames of DES-XFF atoms (SI section I) and rotation of Cartesian
/// sets between frames.
///
/// The paper gives the axis formulas for each frame kind but not how the
/// defining atoms B1, B2, B3 are chosen. A model file in local frames is only
/// meaningful with the same choice as the code that wrote it, so the choice
/// here is klasp's exactly:
/// candidates ranked heaviest element first, then topological class, then
/// index; three atoms are collinear below sin = 1e-4. (klasp's "local2"
/// variant, which also walks straight chains, is not supported.)
#include <array>
#include <occ/core/linear_algebra.h>
#include <occ/desxff/kernels.h>
#include <vector>

namespace occ::desxff {

enum class FrameKind {
  TwoNeighbours,
  NeighbourAndSecond,
  NeighbourAndTwoSeconds,
  Diatomic,
  Atom
};

struct LocalFrame {
  FrameKind kind{FrameKind::Atom};
  std::array<int, 3> b{-1, -1, -1}; ///< B1, B2, B3; unused entries -1
  bool operator==(const LocalFrame &) const = default;
};

/// Axes of atom a's frame as the columns of R (x, y, z): a local vector v is
/// R v in the lab. Throws for a degenerate frame.
Mat3 frame_axes(const LocalFrame &frame, int a, const Mat3N &positions);

/// The set averaged over every rotation about the frame's z axis: what
/// remains of it is symmetric about z (each rank's m = 0 part).
Set axial_average(const Set &q);
/// The set averaged over every rotation: its monopole and the trace of its
/// rank 2, spread evenly over xx, yy and zz.
Set spherical_average(const Set &q);

/// The set with every rank rotated by R: q'_{a1..al} = R_{a1b1}..R_{albl}
/// q_{b1..bl} on the full symmetric tensor. Rank 0 is copied.
Set rotate_set(const Set &q, const Mat3 &R);

} // namespace occ::desxff
