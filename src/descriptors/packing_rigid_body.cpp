#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <occ/core/linear_assignment.h>
#include <occ/descriptors/packing_rigid_body.h>

namespace occ::descriptors::rigid {

namespace {

// Must stay finite: the assignment does arithmetic with it.
constexpr double forbidden = 1e6;
// No molecular point group has more operations.
constexpr size_t max_operations = 48;

Mat3 mirror(const Vec3 &normal) {
  return Mat3::Identity() - 2.0 * normal * normal.transpose();
}

// Sorted distances from each atom to the others, one column per atom:
// invariant under rigid motion and reflection.
Mat sorted_distances(const Mat3N &p) {
  const int m = static_cast<int>(p.cols());
  Mat d(std::max(m - 1, 0), m);
  for (int i = 0; i < m; i++) {
    int w = 0;
    for (int j = 0; j < m; j++)
      if (j != i)
        d(w++, i) = (p.col(i) - p.col(j)).norm();
    std::sort(d.col(i).data(), d.col(i).data() + d.rows());
  }
  return d;
}

} // namespace

Mat3 rotation_from_covariance(const Mat3 &covariance, Handedness handedness) {
  Eigen::JacobiSVD<Mat3> svd(covariance,
                             Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Vec3 s = svd.singularValues();
  const Mat3 u = svd.matrixU();
  Mat3 v = svd.matrixV();
  const double scale = s(0) > 0 ? s(0) : 1.0;
  const int rank = static_cast<int>((s.array() > 1e-6 * scale).count());
  const bool reflection = (v * u.transpose()).determinant() < 0.0;
  bool flip = false;
  switch (handedness) {
  case Handedness::Proper:
    flip = reflection;
    break;
  case Handedness::Improper:
    flip = !reflection;
    break;
  case Handedness::Best:
    flip = reflection && rank < 3;
    break;
  }
  if (flip)
    v.col(2) = -v.col(2);
  return v * u.transpose();
}

double kabsch_fit(const Mat3N &from, const Mat3N &onto, Handedness handedness,
                  Mat3 &rotation, Vec3 &translation) {
  rotation = Mat3::Identity();
  translation = Vec3::Zero();
  if (from.cols() == 0)
    return 0.0;
  const Vec3 cf = from.rowwise().mean(), co = onto.rowwise().mean();
  const Mat3 h = (from.colwise() - cf) * (onto.colwise() - co).transpose();
  rotation = rotation_from_covariance(h, handedness);
  translation = co - rotation * cf;
  const Mat3N moved = (rotation * from).colwise() + translation;
  return std::sqrt((moved - onto).colwise().squaredNorm().mean());
}

std::vector<int> RigidBody::counted(const IVec &numbers) const {
  std::vector<int> keep;
  for (int i = 0; i < numbers.size(); i++)
    if (!heavy_only || numbers(i) > 1)
      keep.push_back(i);
  return keep;
}

std::vector<Mat3> self_symmetry_operations(const IVec &numbers, const Mat3N &p,
                                           double tolerance) {
  std::vector<Mat3> operations{Mat3::Identity()};
  const int m = static_cast<int>(p.cols());
  if (m < 2)
    return operations;
  const Mat3 gyration = p * p.transpose();
  const double trace = gyration.trace();
  const double radius = trace > 0 ? std::sqrt(trace / m) : 1.0;
  // Two operations are the same when they differ by less than the tolerance
  // at the body's radius; comparing their action on the atoms instead would
  // merge a planar body's mirror with the identity.
  const double limit = tolerance / std::max(radius, 1e-9);

  auto is_symmetry = [&](const Mat3 &q) {
    const Mat3N moved = q * p;
    for (int k = 0; k < m; k++) {
      bool hit = false;
      for (int l = 0; l < m && !hit; l++)
        hit = numbers(l) == numbers(k) &&
              (moved.col(k) - p.col(l)).norm() <= tolerance;
      if (!hit)
        return false;
    }
    return true;
  };
  auto consider = [&](const Mat3 &q) {
    if (operations.size() >= max_operations)
      return;
    // must be orthogonal: is_symmetry alone would accept a projection onto
    // the atoms' plane
    if (!(q * q.transpose()).isApprox(Mat3::Identity(), 1e-6))
      return;
    for (const auto &o : operations)
      if ((o - q).norm() < limit)
        return;
    if (is_symmetry(q))
      operations.push_back(q);
  };

  // Operations that permute no atoms, which a triangle search cannot find.
  // sqrt of G's smallest eigenvalue bounds every atom's distance from the best
  // plane, and of the two smallest, from the best line.
  Eigen::SelfAdjointEigenSolver<Mat3> eig(gyration);
  const Vec3 values = eig.eigenvalues().cwiseMax(0.0);
  const Mat3 vectors = eig.eigenvectors();
  if (std::sqrt(values(0)) < tolerance) // planar: its own mirror plane
    consider(mirror(vectors.col(0)));
  if (std::sqrt(values(0) + values(1)) < tolerance) {
    // linear: G depends only on the axis, so a mirror containing it, the
    // mirror across it and the inversion represent the continuous group
    consider(mirror(vectors.col(1)));
    consider(mirror(vectors.col(2)));
    consider(-Mat3::Identity());
  }

  // Operations that permute atoms, from where a reference triangle can go: an
  // atom maps only onto one of the same element and distance from the centre.
  if (m >= 3) {
    auto r = [&](int k) { return p.col(k).norm(); };
    auto d = [&](int a, int b) { return (p.col(a) - p.col(b)).norm(); };
    int i0 = 0;
    for (int k = 1; k < m; k++)
      if (r(k) > r(i0))
        i0 = k;
    int i1 = -1;
    for (int k = 0; k < m; k++)
      if (k != i0 && (i1 < 0 || d(i0, k) > d(i0, i1)))
        i1 = k;
    int i2 = -1;
    double best_area = 0.0;
    for (int k = 0; k < m; k++) {
      if (k == i0 || k == i1)
        continue;
      const double area =
          (p.col(i1) - p.col(i0)).cross(p.col(k) - p.col(i0)).norm();
      if (area > best_area) {
        best_area = area;
        i2 = k;
      }
    }
    if (i2 >= 0 && best_area > 1e-6) {
      Mat3N from(3, 3);
      from << p.col(i0), p.col(i1), p.col(i2);
      // three points never decide what happens across their own plane, so
      // each map is also tried through the reflection in it
      const Vec3 normal =
          (from.col(1) - from.col(0)).cross(from.col(2) - from.col(0));
      const Mat3 reflect = mirror(normal.normalized());
      for (int j0 = 0; j0 < m; j0++) {
        if (numbers(j0) != numbers(i0) || std::abs(r(j0) - r(i0)) > tolerance)
          continue;
        for (int j1 = 0; j1 < m; j1++) {
          if (j1 == j0 || numbers(j1) != numbers(i1) ||
              std::abs(d(j0, j1) - d(i0, i1)) > tolerance)
            continue;
          for (int j2 = 0; j2 < m; j2++) {
            if (j2 == j0 || j2 == j1 || numbers(j2) != numbers(i2))
              continue;
            if (std::abs(d(j0, j2) - d(i0, i2)) > tolerance ||
                std::abs(d(j1, j2) - d(i1, i2)) > tolerance)
              continue;
            Mat3N onto(3, 3);
            onto << p.col(j0), p.col(j1), p.col(j2);
            Mat3 q;
            Vec3 t;
            // both triples are about the body's origin: drop the translation
            kabsch_fit(from, onto, Handedness::Best, q, t);
            consider(q);
            consider(q * reflect);
          }
        }
      }
    }
  }

  // close under composition so the set is the whole group
  for (int pass = 0; pass < 4; pass++) {
    const auto current = operations;
    for (const auto &a : current)
      for (const auto &b : current)
        consider(a * b);
    if (operations.size() == current.size())
      break;
  }
  return operations;
}

RigidBody make_rigid_body(const IVec &numbers, const Mat3N &positions,
                          bool heavy_only, double symmetry_tolerance) {
  RigidBody body;
  body.heavy_only = heavy_only;
  const auto keep = body.counted(numbers);
  body.atomic_numbers.resize(keep.size());
  body.positions.resize(3, keep.size());
  for (size_t k = 0; k < keep.size(); k++) {
    body.atomic_numbers(k) = numbers(keep[k]);
    body.positions.col(k) = positions.col(keep[k]);
  }
  body.operations = {Mat3::Identity()};
  body.qg_transposed = {Mat3::Zero()};
  if (keep.empty())
    return body;
  // centroid at the origin: the RMSD identity drops its cross term only when
  // sum_k p_k vanishes
  body.positions.colwise() -= body.positions.rowwise().mean();
  body.gyration = body.positions * body.positions.transpose();
  body.trace_gyration = body.gyration.trace();
  body.operations = self_symmetry_operations(
      body.atomic_numbers, body.positions, symmetry_tolerance);
  body.qg_transposed.clear();
  for (const auto &q : body.operations)
    body.qg_transposed.push_back((q * body.gyration).transpose());
  return body;
}

BodyPlacement fit_to_body(const RigidBody &body, const IVec &numbers,
                          const Mat3N &positions, int max_iterations) {
  BodyPlacement best;
  const int m = body.size();
  const auto keep = body.counted(numbers);
  if (m == 0 || static_cast<int>(keep.size()) != m)
    return best;
  IVec z(m);
  Mat3N q(3, m);
  for (int k = 0; k < m; k++) {
    z(k) = numbers(keep[k]);
    q.col(k) = positions.col(keep[k]);
  }
  {
    IVec a = z, b = body.atomic_numbers;
    std::sort(a.data(), a.data() + m);
    std::sort(b.data(), b.data() + m);
    if (a != b)
      return best;
  }
  const Mat3N &p = body.positions;
  auto same = [&](int i, int j) { return body.atomic_numbers(i) == z(j); };

  Mat cost(m, m);
  std::vector<int> perm;
  auto ordered = [&](const std::vector<int> &pm) {
    Mat3N out(3, m);
    for (int k = 0; k < m; k++)
      out.col(k) = q.col(pm[k]);
    return out;
  };
  // proximity cost of the body moved by (r, t) against the molecule
  auto proximity = [&](const Mat3 &r, const Vec3 &t) {
    const Mat3N moved = (r * p).colwise() + t;
    for (int i = 0; i < m; i++)
      for (int j = 0; j < m; j++)
        cost(i, j) =
            same(i, j) ? (moved.col(i) - q.col(j)).squaredNorm() : forbidden;
  };
  auto complete = [&](const std::vector<int> &pm) {
    return std::none_of(pm.begin(), pm.end(), [](int j) { return j < 0; });
  };

  // overlay, reassign by distance, repeat until the correspondence settles
  auto consider = [&](std::vector<int> pm) {
    Mat3 r;
    Vec3 t;
    for (int iter = 0; iter < max_iterations; iter++) {
      kabsch_fit(p, ordered(pm), Handedness::Best, r, t);
      proximity(r, t);
      std::vector<int> next;
      occ::core::min_cost_assignment(cost, next);
      if (!complete(next))
        return;
      if (next == pm)
        break;
      pm = next;
    }
    const double rmsd = kabsch_fit(p, ordered(pm), Handedness::Best, r, t);
    if (!best.ok || rmsd < best.rmsd) {
      best.ok = true;
      best.rmsd = rmsd;
      best.orientation = r;
      // the body is centred, so the fitted translation is the centroid
      best.centroid = t;
    }
  };

  // seed: sorted intramolecular distances, within each element
  {
    const Mat db = sorted_distances(p), dq = sorted_distances(q);
    for (int i = 0; i < m; i++)
      for (int j = 0; j < m; j++)
        cost(i, j) = same(i, j) ? (db.col(i) - dq.col(j)).norm() : forbidden;
    occ::core::min_cost_assignment(cost, perm);
    if (!complete(perm))
      return best; // no matching within elements: not the same molecule
    consider(perm);
  }

  // seed: a well-spread triangle of the body against every congruent
  // triangle of the molecule, for a symmetric molecule whose distances cannot
  // tell its atoms apart
  if (best.ok && best.rmsd > 1e-8 && m >= 3) {
    auto d = [](const Mat3N &x, int i, int j) {
      return (x.col(i) - x.col(j)).norm();
    };
    int a1 = 1;
    for (int k = 1; k < m; k++)
      if (d(p, 0, k) > d(p, 0, a1))
        a1 = k;
    int a2 = -1;
    double best_area = 0.0;
    for (int k = 1; k < m; k++) {
      if (k == a1)
        continue;
      const double area =
          (p.col(a1) - p.col(0)).cross(p.col(k) - p.col(0)).norm();
      if (area > best_area) {
        best_area = area;
        a2 = k;
      }
    }
    if (a2 >= 0 && best_area > 1e-6) {
      const int anchor[3] = {0, a1, a2};
      // loose: the refinement handles conformational differences
      constexpr double edge_tolerance = 0.25;
      Mat3N from(3, 3);
      from << p.col(0), p.col(a1), p.col(a2);
      for (int i = 0; i < m && best.rmsd > 1e-8; i++) {
        if (!same(anchor[0], i))
          continue;
        for (int j = 0; j < m && best.rmsd > 1e-8; j++) {
          if (j == i || !same(anchor[1], j) ||
              std::abs(d(q, i, j) - d(p, 0, a1)) > edge_tolerance)
            continue;
          for (int k = 0; k < m && best.rmsd > 1e-8; k++) {
            if (k == i || k == j || !same(anchor[2], k))
              continue;
            if (std::abs(d(q, i, k) - d(p, 0, a2)) > edge_tolerance ||
                std::abs(d(q, j, k) - d(p, a1, a2)) > edge_tolerance)
              continue;
            Mat3N onto(3, 3);
            onto << q.col(i), q.col(j), q.col(k);
            Mat3 r;
            Vec3 t;
            kabsch_fit(from, onto, Handedness::Best, r, t);
            proximity(r, t);
            occ::core::min_cost_assignment(cost, perm);
            if (complete(perm))
              consider(perm);
          }
        }
      }
    }
  }
  return best;
}

} // namespace occ::descriptors::rigid
