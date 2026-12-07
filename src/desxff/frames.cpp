#include "detail.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <fmt/core.h>
#include <numbers>
#include <occ/desxff/frames.h>
#include <occ/mults/cartesian_rotation.h>
#include <stdexcept>

namespace occ::desxff {

namespace {

// A cross product shorter than this, relative to its inputs, is a degenerate
// frame, and three atoms this close to a line are collinear (klasp
// kDegenerate).
constexpr double kDegenerate = 1e-4;

Vec3 unit(const Vec3 &a) { return a / a.norm(); }

Vec3 checked_unit_cross(const Vec3 &a, const Vec3 &b, int atom) {
  const Vec3 c = a.cross(b);
  if (!(c.norm() > kDegenerate * a.norm() * b.norm()))
    throw std::runtime_error(fmt::format(
        "local frame of atom {} is degenerate: its defining bonds are "
        "collinear",
        atom));
  return unit(c);
}

int frame_atom_count(FrameKind kind) {
  switch (kind) {
  case FrameKind::TwoNeighbours:
  case FrameKind::NeighbourAndSecond:
    return 2;
  case FrameKind::NeighbourAndTwoSeconds:
    return 3;
  case FrameKind::Diatomic:
    return 1;
  case FrameKind::Atom:
    return 0;
  }
  return 0;
}

} // namespace

std::vector<std::vector<int>>
neighbours_from_bonds(int n, const std::vector<std::array<int, 2>> &bonds) {
  std::vector<std::vector<int>> nb(n);
  for (const auto &[i, j] : bonds) {
    if (i < 0 || j < 0 || i >= n || j >= n || i == j)
      throw std::runtime_error(
          fmt::format("bond ({}, {}) is out of range for {} atoms", i, j, n));
    nb[i].push_back(j);
    nb[j].push_back(i);
  }
  return nb;
}

std::vector<int> topological_classes(const std::vector<int> &Z,
                                     const std::vector<std::vector<int>> &nb) {
  const int n = static_cast<int>(Z.size());
  std::vector<int> cls(Z);
  int count = -1;
  while (true) {
    std::vector<std::vector<int>> sig(n);
    for (int a = 0; a < n; ++a) {
      sig[a] = {cls[a]};
      std::vector<int> nc;
      for (int b : nb[a])
        nc.push_back(cls[b]);
      std::sort(nc.begin(), nc.end());
      sig[a].insert(sig[a].end(), nc.begin(), nc.end());
    }
    auto uniq = sig;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (int a = 0; a < n; ++a)
      cls[a] = static_cast<int>(
          std::lower_bound(uniq.begin(), uniq.end(), sig[a]) - uniq.begin());
    if (static_cast<int>(uniq.size()) == count)
      break;
    count = static_cast<int>(uniq.size());
  }
  return cls;
}

std::vector<LocalFrame>
assign_local_frames(const std::vector<std::vector<int>> &nb, const Mat3N &p,
                    const std::vector<int> &Z, const std::vector<int> &cls) {
  const int n = static_cast<int>(nb.size());
  std::vector<LocalFrame> frames(n);
  auto collinear = [&](int a, int b, int c) {
    const Vec3 u = unit(p.col(a) - p.col(b)), v = unit(p.col(a) - p.col(c));
    return !(u.cross(v).norm() > kDegenerate);
  };
  auto ranked = [&](std::vector<int> v) {
    std::sort(v.begin(), v.end(), [&](int x, int y) {
      if (Z[x] != Z[y])
        return Z[x] > Z[y];
      if (cls[x] != cls[y])
        return cls[x] < cls[y];
      return x < y;
    });
    return v;
  };
  auto bonded_to = [&](int a, int c) {
    return std::find(nb[a].begin(), nb[a].end(), c) != nb[a].end();
  };
  // the top-ranked candidate alone, or with its classmate
  auto pick = [&](int a, int b1, std::vector<int> cand, FrameKind one,
                  FrameKind two) {
    cand = ranked(cand);
    if (cand.size() >= 2 && cls[cand[0]] == cls[cand[1]])
      frames[a] = {two, {b1, cand[0], cand[1]}};
    else
      frames[a] = {one, {b1, cand[0], -1}};
  };
  for (int a = 0; a < n; ++a) {
    const std::vector<int> first = ranked(nb[a]);
    bool done = false;
    for (size_t i = 0; i < first.size() && !done; ++i)
      for (size_t j = i + 1; j < first.size() && !done; ++j)
        if (!collinear(a, first[i], first[j])) {
          frames[a] = {FrameKind::TwoNeighbours, {first[i], first[j], -1}};
          done = true;
        }
    for (size_t i = 0; i < first.size() && !done; ++i) {
      const int b1 = first[i];
      std::vector<int> second;
      for (int c : nb[b1])
        if (c != a && !bonded_to(a, c) && !collinear(b1, a, c))
          second.push_back(c);
      if (second.empty())
        continue;
      pick(a, b1, second, FrameKind::NeighbourAndSecond,
           FrameKind::NeighbourAndTwoSeconds);
      done = true;
    }
    if (!done && !first.empty()) {
      frames[a] = {FrameKind::Diatomic, {first[0], -1, -1}};
      done = true;
    }
    if (!done)
      frames[a] = {FrameKind::Atom, {-1, -1, -1}};
  }
  return frames;
}

int mirror_axis(FrameKind kind) {
  // TwoNeighbours: z = u1 x u2, y and x then true vectors; otherwise z is a
  // bond and y = z x v. Diatomic and Atom frames (lab-fixed about z) carry
  // only axial or spherical sets, which the choice does not touch.
  return kind == FrameKind::TwoNeighbours ? 2 : 1;
}

Mat3 frame_axes(const LocalFrame &f, int a, const Mat3N &p) {
  const int need = frame_atom_count(f.kind);
  for (int k = 0; k < need; ++k)
    if (f.b[k] < 0 || f.b[k] >= p.cols() || f.b[k] == a)
      throw std::runtime_error(
          fmt::format("local frame of atom {} names an invalid atom", a));
  const Vec3 rA = p.col(a);
  Vec3 x, y, z;
  switch (f.kind) {
  case FrameKind::TwoNeighbours: {
    const Vec3 u1 = unit(rA - p.col(f.b[0]));
    const Vec3 u2 = unit(rA - p.col(f.b[1]));
    z = checked_unit_cross(u1, u2, a);
    y = checked_unit_cross(z, (u1 + u2).cross(z), a);
    break;
  }
  case FrameKind::NeighbourAndSecond: {
    z = unit(rA - p.col(f.b[0]));
    y = checked_unit_cross(z, unit(p.col(f.b[0]) - p.col(f.b[1])), a);
    break;
  }
  case FrameKind::NeighbourAndTwoSeconds: {
    z = unit(rA - p.col(f.b[0]));
    y = checked_unit_cross(z,
                           unit(p.col(f.b[0]) - p.col(f.b[1])) -
                               unit(p.col(f.b[0]) - p.col(f.b[2])),
                           a);
    break;
  }
  case FrameKind::Diatomic: {
    z = unit(rA - p.col(f.b[0]));
    // the Cartesian axis furthest from z; the turn about z is arbitrary
    int k = 0;
    for (int c = 1; c < 3; ++c)
      if (std::abs(z[c]) < std::abs(z[k]))
        k = c;
    Vec3 e = Vec3::Zero();
    e[k] = 1.0;
    y = checked_unit_cross(z, e, a);
    break;
  }
  case FrameKind::Atom:
    z = Vec3(0, 0, 1);
    y = Vec3(0, 1, 0);
    break;
  }
  x = unit(y.cross(z));
  Mat3 R;
  R.col(0) = x;
  R.col(1) = y;
  R.col(2) = z;
  return R;
}

namespace {

/// d unit(v) / dv.
Mat3 unit_derivative(const Vec3 &v) {
  const double r = v.norm();
  const Vec3 u = v / r;
  return (Mat3::Identity() - u * u.transpose()) / r;
}

} // namespace

std::array<Mat3, 4> frame_rotation_derivatives(const LocalFrame &f, int a,
                                               const Mat3N &p) {
  // With the axes x, y, z turned by dtheta (dz = dtheta x z, ...):
  //   dtheta = x (z . dy) + y (x . dz) + z (y . dx).
  std::array<Mat3, 4> J;
  for (auto &m : J)
    m.setZero();
  const Vec3 rA = p.col(a);
  switch (f.kind) {
  case FrameKind::TwoNeighbours: {
    // z = unit(c), c = u1 x u2; y = unit(s), s = u1 + u2 (s is normal to z)
    const Vec3 d1 = rA - p.col(f.b[0]), d2 = rA - p.col(f.b[1]);
    const Vec3 u1 = d1.normalized(), u2 = d2.normalized();
    const Vec3 c = u1.cross(u2), s = u1 + u2;
    const Vec3 z = c.normalized(), y = s.normalized(), x = y.cross(z);
    // x (z . ds) / |s| - z (x . ds) / |s| + y (x . dc) / |c|, with
    // x . dc = (u2 x x) . du1 + (x x u1) . du2
    const Mat3 A = (x * z.transpose() - z * x.transpose()) / s.norm();
    const Mat3 K1 =
        (A + y * u2.cross(x).transpose() / c.norm()) * unit_derivative(d1);
    const Mat3 K2 =
        (A + y * x.cross(u1).transpose() / c.norm()) * unit_derivative(d2);
    J[0] = K1 + K2;
    J[1] = -K1;
    J[2] = -K2;
    break;
  }
  case FrameKind::NeighbourAndSecond:
  case FrameKind::NeighbourAndTwoSeconds:
  case FrameKind::Diatomic: {
    // z = unit(rA - B1), y = unit(c), c = z x w, w as frame_axes has it:
    //   dtheta = (y x^T - x y^T) dz - z [(w x x) . dz - y . dw] / |c|
    const Vec3 d = rA - p.col(f.b[0]);
    const Vec3 z = d.normalized();
    Vec3 w;
    if (f.kind == FrameKind::Diatomic) {
      int k = 0;
      for (int i = 1; i < 3; ++i)
        if (std::abs(z[i]) < std::abs(z[k]))
          k = i;
      w = Vec3::Unit(k); // fixed: no dw
    } else if (f.kind == FrameKind::NeighbourAndSecond) {
      w = (p.col(f.b[0]) - p.col(f.b[1])).normalized();
    } else {
      w = (p.col(f.b[0]) - p.col(f.b[1])).normalized() -
          (p.col(f.b[0]) - p.col(f.b[2])).normalized();
    }
    const Vec3 c = z.cross(w);
    const Vec3 y = c.normalized(), x = y.cross(z);
    const Mat3 Jz = (y * x.transpose() - x * y.transpose() -
                     z * w.cross(x).transpose() / c.norm()) *
                    unit_derivative(d);
    J[0] += Jz;
    J[1] -= Jz;
    const Mat3 Nw = z * y.transpose() / c.norm();
    if (f.kind == FrameKind::NeighbourAndSecond) {
      const Mat3 K = Nw * unit_derivative(p.col(f.b[0]) - p.col(f.b[1]));
      J[1] += K;
      J[2] -= K;
    } else if (f.kind == FrameKind::NeighbourAndTwoSeconds) {
      const Mat3 K1 = Nw * unit_derivative(p.col(f.b[0]) - p.col(f.b[1]));
      const Mat3 K2 = Nw * unit_derivative(p.col(f.b[0]) - p.col(f.b[2]));
      J[1] += K1 - K2;
      J[2] -= K1;
      J[3] += K2;
    }
    break;
  }
  case FrameKind::Atom:
    break;
  }
  return J;
}

Vec3 set_torque(const Set &v, const Set &q) {
  // d(x^t y^u z^v) under dr = dtheta x r, with dx = th_y z - th_z y,
  // dy = th_z x - th_x z, dz = th_x y - th_y x
  auto M = [&q](int t, int u, int w) { return q[hermite_index(t, u, w)]; };
  Vec3 tau = Vec3::Zero();
  for (int l = 1; l <= 3; ++l)
    for (int t = l; t >= 0; --t)
      for (int u = l - t; u >= 0; --u) {
        const int w = l - t - u;
        const double vn = v[hermite_index(t, u, w)];
        if (vn == 0.0)
          continue;
        if (u > 0)
          tau.x() -= vn * u * M(t, u - 1, w + 1);
        if (w > 0)
          tau.x() += vn * w * M(t, u + 1, w - 1);
        if (t > 0)
          tau.y() += vn * t * M(t - 1, u, w + 1);
        if (w > 0)
          tau.y() -= vn * w * M(t + 1, u, w - 1);
        if (t > 0)
          tau.z() -= vn * t * M(t - 1, u + 1, w);
        if (u > 0)
          tau.z() += vn * u * M(t + 1, u - 1, w);
      }
  return tau;
}

Set axial_average(const Set &q) {
  // the set's dependence on the angle is a Fourier series to |m| = 3, so
  // equally spaced angles average it exactly from eight on
  constexpr int n = 8;
  Set out{};
  for (int k = 0; k < n; ++k) {
    const Mat3 R =
        Eigen::AngleAxisd(2.0 * std::numbers::pi * k / n, Vec3::UnitZ())
            .toRotationMatrix();
    const Set r = rotate_set(q, R);
    for (int c = 0; c < kSetSize; ++c)
      out[c] += r[c] / n;
  }
  return out;
}

Set spherical_average(const Set &q) {
  Set out{};
  out[0] = q[0];
  const int xx = hermite_index(2, 0, 0), yy = hermite_index(0, 2, 0),
            zz = hermite_index(0, 0, 2);
  const double trace = (q[xx] + q[yy] + q[zz]) / 3.0;
  out[xx] = out[yy] = out[zz] = trace;
  return out;
}

Set rotate_set(const Set &q, const Mat3 &R) {
  // the primitive moments of every rank turn as occ::mults' Cartesian
  // multipoles do (the rotation is linear, traced or not)
  occ::mults::CartesianMultipole<3> body, lab;
  std::copy(q.begin(), q.end(), body.data);
  occ::mults::rotate_cartesian_multipole<3>(body, R, lab);
  Set out;
  std::copy(lab.data, lab.data + kSetSize, out.begin());
  return out;
}

} // namespace occ::desxff
