#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <occ/core/element.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/mults/crystal_calculator.h>

namespace occ::mults {

namespace {
constexpr double kAngstrom = occ::units::BOHR_TO_ANGSTROM;
constexpr double kHartree = 1.0 / occ::units::AU_TO_KJ_PER_MOL;
} // namespace

CrystalCalculator::CrystalCalculator(CrystalEnergySetup setup)
    : m_energy(setup) {
  const auto initial = m_energy.initial_states();
  int n = 0;
  for (const auto &rm : setup.molecules)
    n += static_cast<int>(rm.atoms.size());
  m_numbers.resize(n);
  m_positions.resize(3, n);
  int i = 0;
  for (size_t m = 0; m < setup.molecules.size(); ++m) {
    const auto &rm = setup.molecules[m];
    Body b;
    b.parity = initial[m].parity;
    b.body.resize(3, rm.atoms.size());
    b.masses.resize(rm.atoms.size());
    const Mat3 R = rm.rotation_matrix();
    for (size_t a = 0; a < rm.atoms.size(); ++a, ++i) {
      b.atoms.push_back(i);
      b.body.col(a) = rm.atoms[a].position;
      b.masses(a) = occ::core::Element(rm.atoms[a].atomic_number).mass();
      m_numbers(i) = rm.atoms[a].atomic_number;
      m_positions.col(i) = (rm.com + R * rm.atoms[a].position) / kAngstrom;
    }
    m_bodies.push_back(std::move(b));
  }
  m_lattice = setup.unit_cell.direct() / kAngstrom;
  if (setup.reference_crystal)
    m_symmetry = setup.reference_crystal->symmetry_operations();
}

occ::crystal::PeriodicStructure CrystalCalculator::structure() const {
  occ::crystal::PeriodicStructure s;
  s.atomic_numbers = m_numbers;
  s.positions = m_positions;
  s.lattice = m_lattice;
  for (const auto &b : m_bodies)
    s.molecules.push_back(b.atoms);
  s.symmetry = m_symmetry;
  return s;
}

bool CrystalCalculator::update_neighbours(const Mat3N &positions,
                                          const Mat3 &lattice, bool force) {
  const double skin = m_energy.neighbor_skin();
  const bool smooth = m_energy.pair_switch_width() > 0.0;
  if (m_have_neighbours && !force) {
    const Mat3 F = lattice * m_built_lattice.inverse();
    const double e = Eigen::JacobiSVD<Mat3>(F - Mat3::Identity())
                         .singularValues()(0);
    const double u =
        (positions - F * m_built_positions).colwise().norm().maxCoeff() *
        kAngstrom;
    const double rc = m_energy.neighbor_pair_cutoff();
    if (smooth ? 2.0 * u + e * (rc + skin) <= skin : u == 0.0 && e == 0.0)
      return false;
  }
  states(positions, lattice, true);
  // a complete list gives the same energy as the last one
  return !smooth;
}

std::vector<MoleculeState> CrystalCalculator::states(const Mat3N &positions,
                                                     const Mat3 &lattice,
                                                     bool rebuild) {
  std::vector<MoleculeState> out;
  for (const auto &b : m_bodies) {
    const int n = static_cast<int>(b.atoms.size());
    Mat3N x(3, n);
    for (int a = 0; a < n; ++a)
      x.col(a) = positions.col(b.atoms[a]) * kAngstrom;
    const double M = b.masses.sum();
    const Vec3 com = x * b.masses / M;
    const Vec3 body_com = b.body * b.masses / M;
    // the rotation (of the body's parity) taking the body onto the atoms,
    // both about their centroids
    const Mat3 H = (x.colwise() - x.rowwise().mean()) *
                   (b.body.colwise() - b.body.rowwise().mean()).transpose();
    Eigen::JacobiSVD<Mat3> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Mat3 D = Mat3::Identity();
    const double det = (svd.matrixU() * svd.matrixV().transpose()).determinant();
    D(2, 2) = (det * b.parity > 0) ? 1.0 : -1.0;
    const Mat3 R = svd.matrixU() * D * svd.matrixV().transpose();
    auto s = MoleculeState::from_rotation(com - R * body_com, R);
    out.push_back(s);
  }
  const occ::crystal::Crystal cell(
      occ::crystal::AsymmetricUnit{}, occ::crystal::SpaceGroup("P1"),
      occ::crystal::UnitCell::from_lattice_vectors(lattice * kAngstrom));
  m_energy.update_lattice(cell, out);
  if (rebuild || !m_have_neighbours) {
    m_energy.update_neighbors(out);
    m_have_neighbours = true;
    m_built_lattice = lattice;
    m_built_positions = positions;
  }
  return out;
}

occ::crystal::LatticeCalculatorResult
CrystalCalculator::compute(const Mat3N &positions, const Mat3 &lattice) {
  const auto st = states(positions, lattice, false);
  const auto r = m_energy.compute(st);
  occ::crystal::LatticeCalculatorResult out;
  out.energy = r.total_energy * kHartree;
  out.components = {{"electrostatic", r.electrostatic_energy * kHartree},
                    {"repulsion-dispersion", r.repulsion_dispersion * kHartree}};
  // Voigt E4 = yz, E5 = xz, E6 = xy with eps_ij = E/2 off the diagonal
  const auto &e = r.strain_gradient;
  out.strain_derivative << e(0), e(5), e(4), e(5), e(1), e(3), e(4), e(3),
      e(2);
  out.strain_derivative *= kHartree;
  out.gradient = Mat3N::Zero(3, positions.cols());
  for (size_t m = 0; m < m_bodies.size(); ++m) {
    const auto &b = m_bodies[m];
    const int n = static_cast<int>(b.atoms.size());
    const double M = b.masses.sum();
    Mat3N x(3, n);
    for (int a = 0; a < n; ++a)
      x.col(a) = positions.col(b.atoms[a]);
    const Vec3 com = x * b.masses / M;
    const Mat3N d = x.colwise() - com;
    const Mat3N e = x.colwise() - x.rowwise().mean();
    // dE/dc (Hartree/Bohr) and the lab-frame torque (Hartree/rad)
    const Vec3 dc = -r.forces[m] * kHartree * kAngstrom;
    const Vec3 tau = r.torques[m] * kHartree;
    Mat3 I = Mat3::Zero();
    for (int a = 0; a < n; ++a)
      I += e.col(a).squaredNorm() * Mat3::Identity() -
           e.col(a) * e.col(a).transpose();
    // about a linear molecule's axis (or for one atom) there is no torque
    // to spread
    Eigen::SelfAdjointEigenSolver<Mat3> eig(I);
    Vec3 lambda = Vec3::Zero();
    const double top = eig.eigenvalues().maxCoeff();
    for (int k = 0; k < 3; ++k)
      if (eig.eigenvalues()(k) > 1e-8 * top)
        lambda += eig.eigenvectors().col(k) *
                  (eig.eigenvectors().col(k).dot(tau) / eig.eigenvalues()(k));
    for (int a = 0; a < n; ++a) {
      const Vec3 g = (b.masses(a) / M) * dc + lambda.cross(e.col(a));
      out.gradient.col(b.atoms[a]) = g;
      // CrystalEnergy's strain derivative is only the symmetric part of
      // the rigid one (moving the centres without turning the molecules is
      // not a rotation of the crystal); the full one is symmetric, so the
      // antisymmetric part of this term is what the rigid one lacks.
      const Mat3 gd = g * d.col(a).transpose();
      out.strain_derivative += 0.5 * (gd + gd.transpose());
    }
  }
  return out;
}

} // namespace occ::mults
