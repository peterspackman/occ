#include <occ/mults/crystal_energy.h>
#include <occ/mults/strain_ad.h>
#include <occ/mults/ewald_sum.h>
#include <occ/core/log.h>
#include <occ/core/units.h>
#include <occ/core/timings.h>
#include <Eigen/LU>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>    

namespace occ::mults {

namespace {

// AD6/AD6R3 dual-number types and compute_ewald_explicit_strain_terms
// moved to strain_ad.h/cpp.
// TypedSelfBuckingham, williams_typed_self_params, bonded_neighbors,
// classify_williams_type moved to force_field_params.cpp.


void add_pair_strain_gradient(Vec6& strain_grad,
                              const Vec3& force_on_i,
                              const Vec3& disp_ij,
                              double weight) {
    const auto& B = voigt_basis_matrices();
    for (int a = 0; a < 6; ++a) {
        strain_grad[a] += weight * force_on_i.dot(B[a] * disp_ij);
    }
}


bool is_canonical_explicit_pair(int i, int j, const IVec3& shift) {
    if (i < j) {
        return true;
    }
    if (i > j) {
        return false;
    }
    // For i == j keep only one of (+shift, -shift) to avoid mirrored duplicates.
    if (shift[0] != 0) return shift[0] > 0;
    if (shift[1] != 0) return shift[1] > 0;
    return shift[2] > 0;
}



} // namespace

const std::array<Mat3, 6>& voigt_basis_matrices() {
    static const std::array<Mat3, 6> B = [] {
        std::array<Mat3, 6> out{};
        out[0].setZero();
        out[0](0, 0) = 1.0;
        out[1].setZero();
        out[1](1, 1) = 1.0;
        out[2].setZero();
        out[2](2, 2) = 1.0;
        out[3].setZero();
        out[3](1, 2) = out[3](2, 1) = 0.5;
        out[4].setZero();
        out[4](0, 2) = out[4](2, 0) = 0.5;
        out[5].setZero();
        out[5](0, 1) = out[5](1, 0) = 0.5;
        return out;
    }();
    return B;
}

// ============================================================================
// MoleculeState
// ============================================================================

Mat3 MoleculeState::proper_rotation_matrix() const {
    double angle = angle_axis.norm();
    if (angle < 1e-12) {
        return Mat3::Identity();
    }
    Vec3 axis = angle_axis / angle;
    return Eigen::AngleAxisd(angle, axis).toRotationMatrix();
}

Mat3 MoleculeState::rotation_matrix() const {
    const int p = (parity < 0) ? -1 : 1;
    return static_cast<double>(p) * proper_rotation_matrix();
}

MoleculeState MoleculeState::from_rotation(const Vec3& pos, const Mat3& R) {
    MoleculeState state;
    state.position = pos;
    state.parity = 1;

    // Use exact orthogonal input directly (common in finite-difference
    // perturbations) to avoid introducing SVD gauge noise into the
    // angle-axis extraction. Reproject only when needed.
    Mat3 Q = R;
    const Mat3 I = Mat3::Identity();
    const double ortho_err = (R.transpose() * R - I).norm();
    const double det_err = std::abs(std::abs(R.determinant()) - 1.0);
    if (ortho_err > 1e-10 || det_err > 1e-10) {
        Eigen::JacobiSVD<Mat3> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Q = svd.matrixU() * svd.matrixV().transpose();
    }

    // Represent O(3) orientation as parity * SO(3) rotation.
    if (Q.determinant() < 0.0) {
        state.parity = -1;
        Q = -Q;
    }

    Eigen::AngleAxisd aa(Q);
    state.angle_axis = aa.angle() * aa.axis();
    return state;
}

// ============================================================================
// CrystalEnergyResult
// ============================================================================

Vec CrystalEnergyResult::pack_gradient() const {
    const int n = static_cast<int>(forces.size());
    Vec grad(6 * n);
    for (int i = 0; i < n; ++i) {
        grad.segment<3>(6 * i) = forces[i];
        grad.segment<3>(6 * i + 3) = torques[i];
    }
    return grad;
}

// Williams DE params, typed params, type labels, and type atomic numbers
// now in ForceFieldParams (force_field_params.cpp)

// ============================================================================
// CrystalEnergy Constructor
// ============================================================================

// ============================================================================
// New constructor from CrystalEnergySetup
// ============================================================================

CrystalEnergy::CrystalEnergy(CrystalEnergySetup setup)
    : m_crystal(crystal::AsymmetricUnit{}, crystal::SpaceGroup("P1"),
                setup.unit_cell)
    , m_cutoff_radius(setup.cutoff_radius)
    , m_force_field(setup.force_field)
    , m_use_cartesian(true)
    , m_use_ewald(setup.use_ewald)
    , m_ewald_accuracy(setup.ewald_accuracy)
    , m_ewald_eta(setup.ewald_eta)
    , m_ewald_kmax(setup.ewald_kmax)
    , m_max_interaction_order(setup.max_interaction_order) {

    const int n_mol = static_cast<int>(setup.molecules.size());
    if (n_mol == 0) {
        throw std::invalid_argument("CrystalEnergySetup: no molecules");
    }

    // Build MultipleSources and MoleculeGeometry from RigidMolecules
    m_multipoles.reserve(n_mol);
    m_geometry.reserve(n_mol);
    m_initial_states.reserve(n_mol);
    std::vector<Vec3> mol_coms;
    mol_coms.reserve(n_mol);

    for (int m = 0; m < n_mol; ++m) {
        const auto &rm = setup.molecules[m];

        // Build MultipoleSource from RigidMolecule sites
        std::vector<MultipoleSource::BodySite> body_sites;
        body_sites.reserve(rm.sites.size());
        for (const auto &s : rm.sites) {
            MultipoleSource::BodySite bs;
            bs.multipole = s.multipole;
            bs.offset = s.position;
            bs.atomic_number =
                (s.atom_index >= 0 &&
                 s.atom_index < static_cast<int>(rm.atoms.size()))
                    ? rm.atoms[s.atom_index].atomic_number
                    : 0;
            bs.short_range_type_code = s.short_range_type;
            bs.aniso_axis = s.aniso_axis;
            body_sites.push_back(std::move(bs));
        }
        m_multipoles.emplace_back(std::move(body_sites));
        m_multipoles.back().set_orientation(rm.rotation_matrix(), rm.com);

        // Build MoleculeGeometry from RigidMolecule atoms
        MoleculeGeometry geom;
        geom.center_of_mass = rm.com;
        for (const auto &atom : rm.atoms) {
            geom.atomic_numbers.push_back(atom.atomic_number);
            geom.atom_positions.push_back(atom.position);
            geom.aniso_body_axes.emplace_back(Vec3::Zero());
        }
        // Propagate aniso axes from sites to their linked atoms
        for (const auto &s : rm.sites) {
            if (s.atom_index >= 0 &&
                s.atom_index < static_cast<int>(geom.aniso_body_axes.size())) {
                geom.aniso_body_axes[s.atom_index] = s.aniso_axis;
            }
        }
        // Short-range type codes per atom
        geom.short_range_type_codes.assign(rm.atoms.size(), 0);
        for (const auto &s : rm.sites) {
            if (s.atom_index >= 0 &&
                s.atom_index < static_cast<int>(geom.short_range_type_codes.size())) {
                geom.short_range_type_codes[s.atom_index] = s.short_range_type;
            }
        }
        m_geometry.push_back(std::move(geom));

        // Build MoleculeState
        MoleculeState state;
        state.position = rm.com;
        state.angle_axis = rm.angle_axis;
        state.parity = rm.parity;
        m_initial_states.push_back(state);

        mol_coms.push_back(rm.com);
    }

    // Set force field parameters
    for (const auto &[key, params] : setup.buckingham_params) {
        m_ff.set_buckingham(key.first, key.second, params);
    }
    if (!setup.typed_buckingham.empty()) {
        m_ff.set_typed_buckingham(setup.typed_buckingham);
    }
    if (!setup.type_labels.empty()) {
        m_ff.set_type_labels(setup.type_labels);
    }
    if (!setup.aniso_params.empty()) {
        m_ff.set_typed_aniso(setup.aniso_params);
    }

    // Tapering
    if (setup.taper_off > setup.taper_on && setup.taper_on > 0.0) {
        m_electrostatic_taper =
            CutoffSpline{true, setup.taper_on, setup.taper_off, setup.taper_order};
        m_short_range_taper =
            CutoffSpline{true, setup.taper_on, setup.taper_off, setup.taper_order};
        m_elec_site_cutoff = setup.taper_off;
        m_buck_site_cutoff = setup.taper_off;
        m_use_com_elec_gate = false;
    }

    if (setup.pair_switch_width > 0.0)
        set_pair_switch(setup.pair_switch_width, setup.neighbor_skin);

    // Initialize force field (loads Williams DE params for BuckinghamDE)
    initialize_force_field();

    // Build neighbor list from explicit COM positions
    build_neighbor_list_from_positions(mol_coms);
}

// ============================================================================
// Legacy constructor
// ============================================================================

CrystalEnergy::CrystalEnergy(const crystal::Crystal& crystal,
                             std::vector<MultipoleSource> multipoles,
                             double cutoff_radius,
                             ForceFieldType ff,
                             bool use_cartesian,
                             bool use_ewald,
                             double ewald_accuracy,
                             double ewald_eta,
                             int ewald_kmax,
                             bool defer_setup)
    : m_crystal(crystal)
    , m_multipoles(std::move(multipoles))
    , m_cutoff_radius(cutoff_radius)
    , m_force_field(ff)
    , m_use_cartesian(use_cartesian)
    , m_use_ewald(use_ewald)
    , m_ewald_accuracy(ewald_accuracy)
    , m_ewald_eta(ewald_eta)
    , m_ewald_kmax(ewald_kmax) {

    if (m_multipoles.empty()) {
        throw std::invalid_argument("CrystalEnergy: no multipoles provided");
    }

    if (!defer_setup) {
        build_neighbor_list();
        build_molecule_geometry();
        initialize_force_field();
    }
}

CrystalEnergy::~CrystalEnergy() = default;
CrystalEnergy::CrystalEnergy(CrystalEnergy&&) noexcept = default;
CrystalEnergy& CrystalEnergy::operator=(CrystalEnergy&&) noexcept = default;

void CrystalEnergy::invalidate_ewald_params() {
    m_ewald_params_initialized = false;
    m_ewald_lattice_cache.reset();
}

void CrystalEnergy::ensure_ewald_params_initialized() const {
    if (m_ewald_params_initialized) {
        return;
    }

    double ewald_real_cutoff = m_use_com_elec_gate
        ? effective_electrostatic_com_cutoff()
        : effective_neighbor_pair_cutoff();
    const double elec_site_cutoff = effective_electrostatic_site_cutoff();
    if (elec_site_cutoff > 0.0) {
        ewald_real_cutoff = std::max(ewald_real_cutoff, elec_site_cutoff);
    }

    if (m_ewald_eta > 0.0) {
        m_ewald_alpha_fixed = m_ewald_eta;
    } else {
        const double x = std::sqrt(-std::log(m_ewald_accuracy));
        m_ewald_alpha_fixed = x / ewald_real_cutoff;
    }

    if (m_ewald_kmax > 0) {
        m_ewald_kmax_fixed = m_ewald_kmax;
    } else {
        const auto& uc = m_crystal.unit_cell();
        const double min_len = std::min({uc.a(), uc.b(), uc.c()});
        const double G_max =
            2.0 * m_ewald_alpha_fixed * std::sqrt(-std::log(m_ewald_accuracy));
        m_ewald_kmax_fixed = std::max(
            1, static_cast<int>(std::ceil(G_max * min_len / (2.0 * std::numbers::pi_v<double>))));
    }

    m_ewald_params_initialized = true;
    occ::log::info("Ewald parameters fixed for this calculation: alpha={:.6f} /Ang, kmax={}",
                   m_ewald_alpha_fixed, m_ewald_kmax_fixed);
}

void CrystalEnergy::set_cutoff_radius(double cutoff) {
    if (cutoff <= 0.0) {
        throw std::invalid_argument("CrystalEnergy::set_cutoff_radius: cutoff must be > 0");
    }
    m_cutoff_radius = cutoff;
    invalidate_ewald_params();
    if (!m_explicit_neighbors) {
        build_neighbor_list();
    }
}

void CrystalEnergy::set_electrostatic_taper(double r_on, double r_off, int order) {
    if (r_off <= r_on) {
        throw std::invalid_argument("CrystalEnergy::set_electrostatic_taper: require r_off > r_on");
    }
    if (order != 3 && order != 5) {
        throw std::invalid_argument("CrystalEnergy::set_electrostatic_taper: order must be 3 or 5");
    }
    m_electrostatic_taper = {true, r_on, r_off, order};
    invalidate_ewald_params();
}

void CrystalEnergy::set_short_range_taper(double r_on, double r_off, int order) {
    if (r_off <= r_on) {
        throw std::invalid_argument("CrystalEnergy::set_short_range_taper: require r_off > r_on");
    }
    if (order != 3 && order != 5) {
        throw std::invalid_argument("CrystalEnergy::set_short_range_taper: order must be 3 or 5");
    }
    m_short_range_taper = {true, r_on, r_off, order};
    invalidate_ewald_params();
}

void CrystalEnergy::set_pair_switch(double width, double skin) {
    if (width < 0.0 || skin < 0.0 || width >= m_cutoff_radius)
        throw std::invalid_argument(
            "CrystalEnergy::set_pair_switch: need 0 <= width < cutoff, skin >= 0");
    m_pair_switch_width = width;
    m_neighbor_skin = skin;
    if (width > 0.0) {
        m_short_range_taper = {true, m_cutoff_radius - width, m_cutoff_radius, 5};
        m_buck_site_cutoff = m_cutoff_radius;
    }
    invalidate_ewald_params();
}

double CrystalEnergy::effective_electrostatic_com_cutoff() const {
    double cutoff = m_cutoff_radius;
    if (m_electrostatic_taper.is_valid()) {
        cutoff = std::max(cutoff, m_electrostatic_taper.r_off);
    }
    return cutoff;
}

double CrystalEnergy::effective_electrostatic_site_cutoff() const {
    double cutoff = m_elec_site_cutoff;
    if (m_electrostatic_taper.is_valid()) {
        cutoff = (cutoff > 0.0) ? std::max(cutoff, m_electrostatic_taper.r_off)
                                : m_electrostatic_taper.r_off;
    }
    return cutoff;
}

double CrystalEnergy::effective_buckingham_site_cutoff() const {
    double cutoff = (m_buck_site_cutoff > 0.0) ? m_buck_site_cutoff : m_cutoff_radius;
    if (m_short_range_taper.is_valid()) {
        cutoff = std::max(cutoff, m_short_range_taper.r_off);
    }
    return cutoff;
}

double CrystalEnergy::effective_neighbor_pair_cutoff() const {
    double cutoff = std::max(m_cutoff_radius, effective_buckingham_site_cutoff());
    if (m_use_com_elec_gate) {
        cutoff = std::max(cutoff, effective_electrostatic_com_cutoff());
    }
    return cutoff;
}

// ============================================================================
// Neighbor List Construction
// ============================================================================

void CrystalEnergy::build_neighbor_list() {
    m_neighbors.clear();

    auto dimers = m_crystal.symmetry_unique_dimers(effective_neighbor_pair_cutoff());

    const int num_unique = static_cast<int>(m_multipoles.size());

    for (size_t i = 0; i < dimers.molecule_neighbors.size(); ++i) {
        for (const auto& neighbor : dimers.molecule_neighbors[i]) {
            const auto& dimer = neighbor.dimer;

            // Get molecule indices
            int mol_i = static_cast<int>(i);
            // Get the asymmetric molecule index of the neighbor (molecule B in dimer)
            int mol_j = dimer.b().asymmetric_molecule_idx();

            // Validate indices
            if (mol_i < 0 || mol_i >= num_unique || mol_j < 0 || mol_j >= num_unique) {
                occ::log::debug("Skipping invalid neighbor pair: mol_i={}, mol_j={}, num_unique={}",
                               mol_i, mol_j, num_unique);
                continue;
            }

            // Compute cell shift from molecule B's position
            const auto& mol_a = dimer.a();
            const auto& mol_b = dimer.b();

            Vec3 center_a = mol_a.center_of_mass();
            Vec3 center_b = mol_b.center_of_mass();

            // Convert to fractional and find integer shift
            Vec3 frac_a = m_crystal.to_fractional(center_a);
            Vec3 frac_b = m_crystal.to_fractional(center_b);
            Vec3 diff = frac_b - frac_a;

            IVec3 cell_shift;
            cell_shift << static_cast<int>(std::round(diff[0])),
                         static_cast<int>(std::round(diff[1])),
                         static_cast<int>(std::round(diff[2]));

            // Weight: 0.5 for self-interaction, 1.0 otherwise
            double weight = (mol_i == mol_j && cell_shift == IVec3::Zero()) ? 0.5 : 1.0;

            // Skip true self (same molecule, no translation)
            if (mol_i == mol_j && cell_shift == IVec3::Zero()) {
                continue;
            }

            m_neighbors.push_back({mol_i, mol_j, cell_shift, weight});
        }
    }

    occ::log::debug("Built neighbor list with {} pairs", m_neighbors.size());
}

void CrystalEnergy::update_neighbors() {
    if (m_explicit_neighbors) {
        // Neighbor list was set externally (build_neighbor_list_from_positions
        // or set_neighbor_list). Don't rebuild via symmetry_unique_dimers as
        // that would corrupt an all-pairs list for Z UC molecules.
        occ::log::debug("Skipping neighbor list rebuild (explicit neighbor list)");
        return;
    }
    build_neighbor_list();
}

void CrystalEnergy::update_neighbors(const std::vector<MoleculeState>& states) {
    if (m_explicit_neighbors) {
        std::vector<Vec3> coms;
        coms.reserve(states.size());
        for (const auto& s : states) {
            coms.push_back(s.position);
        }
        build_neighbor_list_from_positions(coms, false, &states);
        return;
    }
    build_neighbor_list();
}

void CrystalEnergy::update_lattice(const crystal::Crystal& strained_crystal,
                                    std::vector<MoleculeState> new_states) {
    m_crystal = strained_crystal;
    m_initial_states = std::move(new_states);
    m_ewald_lattice_cache.reset();  // Invalidate: lattice changed
}

void CrystalEnergy::build_neighbor_list_from_positions(
        const std::vector<Vec3>& mol_coms, bool force_com_cutoff,
        const std::vector<MoleculeState>* orientation_states) {
    m_neighbors.clear();
    int n_mol = static_cast<int>(mol_coms.size());

    const auto& uc = m_crystal.unit_cell();

    // Use atom-based cutoff: include pair if any atom-atom distance < cutoff.
    // When force_com_cutoff=true, use COM distance (matches DMACRYS TBLCNT).
    // Need extra margin for COM-to-atom extent when determining cell search range.
    bool use_atom_cutoff = !m_geometry.empty() && !force_com_cutoff;
    double max_atom_extent = 0.0;
    // Pre-compute crystal-frame atom positions for each molecule
    std::vector<std::vector<Vec3>> crystal_atoms(n_mol);
    if (use_atom_cutoff) {
        const std::vector<MoleculeState>* orient_states = orientation_states;
        if (!orient_states ||
            static_cast<int>(orient_states->size()) != n_mol) {
            orient_states = &m_initial_states;
        }
        for (int m = 0; m < n_mol; ++m) {
            const auto& geom = m_geometry[m];
            Mat3 R = (orient_states &&
                      static_cast<int>(orient_states->size()) == n_mol)
                         ? (*orient_states)[m].rotation_matrix()
                         : Mat3::Identity();
            crystal_atoms[m].reserve(geom.atom_positions.size());
            for (const auto& bp : geom.atom_positions) {
                Vec3 cart = mol_coms[m] + R * bp;
                crystal_atoms[m].push_back(cart);
                double ext = (R * bp).norm();
                if (ext > max_atom_extent)
                    max_atom_extent = ext;
            }
        }
    }

    const double pair_cutoff = effective_neighbor_pair_cutoff() + m_neighbor_skin;
    const bool switched = m_pair_switch_width > 0.0;
    double search_radius = pair_cutoff + 2.0 * max_atom_extent;
    // Use anisotropic search extents from reciprocal lattice norms, matching
    // the DMACRYS TBLCNT-style bound N(i) ~ R * |b_i*| + 1.
    const Mat3 reciprocal = uc.reciprocal();
    IVec3 nmax = IVec3::Zero();
    for (int axis = 0; axis < 3; ++axis) {
        const double bnorm = reciprocal.col(axis).norm();
        int ni = static_cast<int>(std::ceil(search_radius * bnorm)) + 1;
        if (ni < 1) ni = 1;
        nmax[axis] = ni;
    }

    for (int i = 0; i < n_mol; ++i) {
        for (int j = 0; j < n_mol; ++j) {
            for (int nx = -nmax[0]; nx <= nmax[0]; ++nx) {
                for (int ny = -nmax[1]; ny <= nmax[1]; ++ny) {
                    for (int nz = -nmax[2]; nz <= nmax[2]; ++nz) {
                        if (i == j && nx == 0 && ny == 0 && nz == 0)
                            continue;

                        IVec3 shift(nx, ny, nz);
                        if (!is_canonical_explicit_pair(i, j, shift)) {
                            continue;
                        }
                        Vec3 trans = uc.to_cartesian(shift.cast<double>());

                        bool include = false;
                        // switched electrostatics need every pair whose
                        // centres are within the cutoff, whatever its atoms
                        if (switched &&
                            (mol_coms[j] + trans - mol_coms[i]).norm() <
                                pair_cutoff)
                            include = true;
                        if (!include && use_atom_cutoff) {
                            // Check minimum atom-atom distance
                            for (const auto& ai : crystal_atoms[i]) {
                                for (const auto& aj : crystal_atoms[j]) {
                                    double d = (aj + trans - ai).norm();
                                    if (d < pair_cutoff) {
                                        include = true;
                                        break;
                                    }
                                }
                                if (include) break;
                            }
                        } else if (!include) {
                            double dist = (mol_coms[j] + trans - mol_coms[i]).norm();
                            include = (dist < pair_cutoff);
                        }

                        if (include) {
                            // Canonical unique pair list (no mirrored duplicates).
                            double com_dist = (mol_coms[j] + trans - mol_coms[i]).norm();
                            m_neighbors.push_back({i, j, shift, 1.0, com_dist});
                        }
                    }
                }
            }
        }
    }

    m_explicit_neighbors = true;
    occ::log::debug("Built neighbor list from positions: {} pairs for {} molecules (atom-based cutoff: {})",
                    m_neighbors.size(), n_mol, use_atom_cutoff);
}

void CrystalEnergy::set_neighbor_list(const std::vector<NeighborPair>& neighbors) {
    m_neighbors = neighbors;
    m_explicit_neighbors = true;
}

void CrystalEnergy::set_molecule_geometry(std::vector<MoleculeGeometry> geometry) {
    m_geometry = std::move(geometry);
    if (m_force_field == ForceFieldType::BuckinghamDE) {
        assign_williams_atom_types();
    }
}

void CrystalEnergy::set_initial_states(std::vector<MoleculeState> states) {
    m_initial_states = std::move(states);
}

// ============================================================================
// Molecule Geometry
// ============================================================================

void CrystalEnergy::build_molecule_geometry() {
    m_geometry.clear();
    m_geometry.reserve(m_multipoles.size());

    const auto& unique_mols = m_crystal.symmetry_unique_molecules();

    for (size_t i = 0; i < m_multipoles.size() && i < unique_mols.size(); ++i) {
        const auto& mol = unique_mols[i];
        MoleculeGeometry geom;

        geom.center_of_mass = mol.center_of_mass();

        for (int j = 0; j < mol.size(); ++j) {
            geom.atomic_numbers.push_back(mol.atomic_numbers()(j));
            // Store in body frame (relative to COM)
            geom.atom_positions.push_back(mol.positions().col(j) - geom.center_of_mass);
        }
        geom.short_range_type_codes.assign(geom.atomic_numbers.size(), 0);

        m_geometry.push_back(std::move(geom));
    }
}

void CrystalEnergy::assign_williams_atom_types() {
    for (auto& geom : m_geometry) {
        geom.short_range_type_codes = ForceFieldParams::classify_atom_types(
            geom.atomic_numbers, geom.atom_positions);
    }
    m_ff.set_use_short_range_typing(true);
}

// ============================================================================
// Force Field Initialization
// ============================================================================

void CrystalEnergy::initialize_force_field() {
    if (m_force_field == ForceFieldType::BuckinghamDE) {
        // Element-based params (used as fallback when typed params are missing)
        for (const auto& [key, p] : ForceFieldParams::williams_de_params()) {
            m_ff.set_buckingham(key.first, key.second, p);
        }
        // Type-code-based params (Williams atom typing)
        m_ff.set_typed_buckingham(ForceFieldParams::williams_typed_params());
        assign_williams_atom_types();
        m_ff.set_use_williams_atom_typing(true);
        m_ff.set_use_short_range_typing(true);
    }
}

// Force field parameter methods moved to force_field_params.cpp;
// CrystalEnergy methods are now inline wrappers in crystal_energy.h.

// ============================================================================
// Initial States
// ============================================================================

std::vector<MoleculeState> CrystalEnergy::initial_states() const {
    if (!m_initial_states.empty()) {
        return m_initial_states;
    }

    std::vector<MoleculeState> states;
    states.reserve(m_multipoles.size());

    const auto& unique_mols = m_crystal.symmetry_unique_molecules();

    for (size_t i = 0; i < m_multipoles.size() && i < unique_mols.size(); ++i) {
        MoleculeState state;
        state.position = unique_mols[i].center_of_mass();
        state.angle_axis = Vec3::Zero();  // Identity rotation
        states.push_back(state);
    }

    return states;
}

// ============================================================================
// Buckingham Site-Pair Masks
// ============================================================================

std::vector<std::vector<bool>> CrystalEnergy::compute_buckingham_site_masks(
    const std::vector<MoleculeState>& states) const {

    const double buck_cutoff = effective_buckingham_site_cutoff();

    std::vector<std::vector<bool>> masks(m_neighbors.size());
    for (size_t pair_idx = 0; pair_idx < m_neighbors.size(); ++pair_idx) {
        const auto& pair = m_neighbors[pair_idx];
        int mi = pair.mol_i;
        int mj = pair.mol_j;
        const auto& geom_i = m_geometry[mi];
        const auto& geom_j = m_geometry[mj];
        const size_t nA = geom_i.atom_positions.size();
        const size_t nB = geom_j.atom_positions.size();

        masks[pair_idx].resize(nA * nB, false);

        Mat3 R_i = states[mi].rotation_matrix();
        Mat3 R_j = states[mj].rotation_matrix();
        Vec3 cell_translation = m_crystal.unit_cell().to_cartesian(
            pair.cell_shift.cast<double>());

        for (size_t a = 0; a < nA; ++a) {
            Vec3 pos_a = states[mi].position + R_i * geom_i.atom_positions[a];
            for (size_t b = 0; b < nB; ++b) {
                Vec3 pos_b = states[mj].position + cell_translation +
                             R_j * geom_j.atom_positions[b];
                double r = (pos_b - pos_a).norm();
                if (r <= buck_cutoff && r >= 0.1) {
                    masks[pair_idx][a * nB + b] = true;
                }
            }
        }
    }

    return masks;
}

// ============================================================================
// Short-Range Pair Computation
// ============================================================================

void CrystalEnergy::compute_short_range_pair(
    int mol_i, int mol_j,
    const MoleculeState& state_i,
    const MoleculeState& state_j,
    const Vec3& translation,
    double weight,
    double& energy,
    Vec3& force_i, Vec3& force_j,
    Vec3& torque_i, Vec3& torque_j,
    int neighbor_idx,
    const MoleculeCache* cache_i,
    const MoleculeCache* cache_j,
    int* short_range_site_pairs) const {

    if (m_force_field == ForceFieldType::None) {
        return;
    }

    const auto& geom_i = m_geometry[mol_i];
    const auto& geom_j = m_geometry[mol_j];
    const size_t nA = geom_i.atom_positions.size();
    const size_t nB = geom_j.atom_positions.size();

    // Check if we have frozen site masks for this neighbor pair
    const bool use_frozen = (neighbor_idx >= 0 &&
                             static_cast<size_t>(neighbor_idx) < m_fixed_site_masks.size() &&
                             !m_fixed_site_masks[neighbor_idx].empty());

    // Use cached rotation matrices or compute them
    Mat3 R_i_storage, R_j_storage;
    const Mat3& R_i = cache_i ? cache_i->rotation : (R_i_storage = state_i.rotation_matrix());
    const Mat3& R_j = cache_j ? cache_j->rotation : (R_j_storage = state_j.rotation_matrix());

    // Loop over atom pairs
    for (size_t a = 0; a < nA; ++a) {
        int Z_a = geom_i.atomic_numbers[a];
        Vec3 pos_a = cache_i ? cache_i->lab_atom_positions[a]
                             : (state_i.position + R_i * geom_i.atom_positions[a]);

        for (size_t b = 0; b < nB; ++b) {
            // Apply frozen mask or distance cutoff
            if (use_frozen) {
                if (!m_fixed_site_masks[neighbor_idx][a * nB + b]) {
                    continue;
                }
            }

            int Z_b = geom_j.atomic_numbers[b];
            Vec3 pos_b;
            if (cache_j) {
                pos_b = cache_j->lab_atom_positions[b] + translation;
            } else {
                pos_b = state_j.position + translation + R_j * geom_j.atom_positions[b];
            }

            Vec3 r_ab = pos_b - pos_a;
            double r = r_ab.norm();

            if (!use_frozen) {
                double buck_cutoff = effective_buckingham_site_cutoff();
                if (r > buck_cutoff || r < 0.1) {
                    continue;
                }
            }

            ShortRangeInteraction::EnergyAndDerivatives sr;

            const bool has_type_codes =
                m_ff.use_short_range_typing() &&
                a < geom_i.short_range_type_codes.size() &&
                b < geom_j.short_range_type_codes.size() &&
                geom_i.short_range_type_codes[a] > 0 &&
                geom_j.short_range_type_codes[b] > 0;

            if (m_force_field == ForceFieldType::BuckinghamDE ||
                m_force_field == ForceFieldType::Custom) {
                BuckinghamParams params;
                if (has_type_codes) {
                    const int t1 = geom_i.short_range_type_codes[a];
                    const int t2 = geom_j.short_range_type_codes[b];
                    if (has_typed_buckingham_params(t1, t2)) {
                        params = get_buckingham_params_for_types(t1, t2);
                    } else {
                        params = get_buckingham_params(Z_a, Z_b);
                    }
                } else {
                    params = get_buckingham_params(Z_a, Z_b);
                }
                sr = ShortRangeInteraction::buckingham_all(r, params);
            } else if (m_force_field == ForceFieldType::LennardJones) {
                auto it = m_ff.lj_params().find({Z_a, Z_b});
                if (it == m_ff.lj_params().end()) {
                    continue;
                }
                sr = ShortRangeInteraction::lennard_jones_all(r, it->second);
            }

            if (m_short_range_taper.is_valid()) {
                auto sw = evaluate_cutoff_spline(r, m_short_range_taper);
                if (sw.value <= 0.0) {
                    continue;
                }
                const double e0 = sr.energy;
                const double d10 = sr.first_derivative;
                const double d20 = sr.second_derivative;
                sr.energy = sw.value * e0;
                sr.first_derivative = sw.value * d10 + e0 * sw.first_derivative;
                sr.second_derivative = sw.value * d20 +
                                       2.0 * sw.first_derivative * d10 +
                                       e0 * sw.second_derivative;
            }

            if (short_range_site_pairs) {
                ++(*short_range_site_pairs);
            }

            energy += weight * sr.energy;

            // Force from derivative
            Vec3 force_on_a = ShortRangeInteraction::derivative_to_force(sr.first_derivative, r_ab);

            // Weighted forces
            Vec3 wf = weight * force_on_a;
            force_i += wf;
            force_j -= wf;

            // Torque from lever arm
            Vec3 lever_a = R_i * geom_i.atom_positions[a];
            Vec3 lever_b = R_j * geom_j.atom_positions[b];

            // Torque in lab frame
            Vec3 torque_lab_a = lever_a.cross(wf);
            Vec3 torque_lab_b = lever_b.cross(-wf);

            // Lever-arm rotational gradient in lab frame:
            // torque_lab = lever × force = lever × (-dE/dr) = -dE/dψ_lab
            // so -torque_lab = +dE/dψ_lab
            torque_i -= torque_lab_a;
            torque_j -= torque_lab_b;

            // Anisotropic repulsion (additive to isotropic Buckingham)
            if (m_ff.has_any_aniso() && has_type_codes) {
                const int t1 = geom_i.short_range_type_codes[a];
                const int t2 = geom_j.short_range_type_codes[b];
                if (has_aniso_params(t1, t2)) {
                    const auto aniso_params = get_aniso_params(t1, t2);

                    // Get body-frame aniso axes and rotate to lab frame
                    Vec3 axis_a_lab = Vec3::Zero();
                    Vec3 axis_b_lab = Vec3::Zero();
                    if (a < geom_i.aniso_body_axes.size()) {
                        axis_a_lab = R_i * geom_i.aniso_body_axes[a];
                    }
                    if (b < geom_j.aniso_body_axes.size()) {
                        axis_b_lab = R_j * geom_j.aniso_body_axes[b];
                    }

                    auto aniso = ShortRangeInteraction::anisotropic_repulsion(
                        pos_a, pos_b, axis_a_lab, axis_b_lab, aniso_params);

                    // Apply taper if active
                    if (m_short_range_taper.is_valid()) {
                        auto sw = evaluate_cutoff_spline(r, m_short_range_taper);
                        if (sw.value > 0.0) {
                            // Taper: E_tapered = f(r) * E_aniso
                            // F_tapered = f(r)*F_aniso + f'(r)*(E_aniso/r)*r_ab  (chain rule)
                            const double r_inv = 1.0 / r;
                            const Vec3 taper_force_correction =
                                sw.first_derivative * aniso.energy * r_inv * r_ab;
                            energy += weight * sw.value * aniso.energy;

                            Vec3 aniso_fa = sw.value * aniso.force_A - taper_force_correction;
                            Vec3 aniso_fb = sw.value * aniso.force_B + taper_force_correction;
                            force_i += weight * aniso_fa;
                            force_j += weight * aniso_fb;

                            // Lever-arm torque from aniso forces
                            torque_i -= weight * lever_a.cross(aniso_fa);
                            torque_j -= weight * lever_b.cross(aniso_fb);

                            // Axis rotation torque
                            torque_i += weight * sw.value * aniso.torque_axis_A;
                            torque_j += weight * sw.value * aniso.torque_axis_B;
                        }
                    } else {
                        energy += weight * aniso.energy;
                        force_i += weight * aniso.force_A;
                        force_j += weight * aniso.force_B;

                        // Lever-arm torque from aniso forces
                        torque_i -= weight * lever_a.cross(aniso.force_A);
                        torque_j -= weight * lever_b.cross(aniso.force_B);

                        // Axis rotation torque (already dE/dψ_lab form)
                        torque_i += weight * aniso.torque_axis_A;
                        torque_j += weight * aniso.torque_axis_B;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Main Energy Computation
// ============================================================================

CrystalEnergyResult CrystalEnergy::compute(const std::vector<MoleculeState>& molecules) {
    occ::timing::start(occ::timing::crystal_energy);
    occ::timing::StopWatch<6> sw;
    // 0: cache, 1: set_orientation, 2: cartesian(), 3: elec pairs, 4: SR pairs, 5: ewald

    const int N = static_cast<int>(molecules.size());
    CrystalEnergyResult result;
    result.forces.resize(N, Vec3::Zero());
    result.torques.resize(N, Vec3::Zero());
    result.molecule_energies.resize(N, 0.0);

    sw.start(0);
    // Precompute rotation matrices and lab-frame atom positions once
    std::vector<MoleculeCache> mol_cache(N);
    for (int i = 0; i < N; ++i) {
        mol_cache[i].rotation = molecules[i].rotation_matrix();
        if (!m_geometry.empty() && i < static_cast<int>(m_geometry.size())) {
            const auto& geom = m_geometry[i];
            mol_cache[i].lab_atom_positions.resize(geom.atom_positions.size());
            for (size_t a = 0; a < geom.atom_positions.size(); ++a) {
                mol_cache[i].lab_atom_positions[a] =
                    molecules[i].position + mol_cache[i].rotation * geom.atom_positions[a];
            }
        }
    }
    sw.stop(0);

    sw.start(1);
    // Update multipole orientations (modifies m_multipoles in place)
    for (int i = 0; i < N; ++i) {
        m_multipoles[i].set_orientation(
            mol_cache[i].rotation,
            molecules[i].position);
    }
    sw.stop(1);

    sw.start(2);
    // Pre-build all CartesianMolecules ONCE (expensive conversion happens here)
    std::vector<CartesianMolecule> cart_mols;
    cart_mols.reserve(N);
    for (int i = 0; i < N; ++i) {
        cart_mols.push_back(m_multipoles[i].cartesian());
    }
    sw.stop(2);

    // Loop over neighbor pairs
    const double elec_com_cutoff = effective_electrostatic_com_cutoff();
    const double elec_site_cutoff = effective_electrostatic_site_cutoff();
    const CutoffSpline* elec_taper =
        m_electrostatic_taper.is_valid() ? &m_electrostatic_taper : nullptr;
    // With the pair switch: each pair's switch value and derivative at its
    // current centre distance, and its unswitched electrostatic energy
    // (direct here, plus its Ewald real-space correction below), for the
    // switch's own force
    const bool switched = m_pair_switch_width > 0.0;
    std::vector<CutoffSplineValue> pair_switch(switched ? m_neighbors.size() : 0);
    std::vector<double> pair_elec(switched ? m_neighbors.size() : 0, 0.0);
    std::vector<Vec3> pair_disp(switched ? m_neighbors.size() : 0);
    for (size_t pair_idx = 0; pair_idx < m_neighbors.size(); ++pair_idx) {
        const auto& pair = m_neighbors[pair_idx];
        int i = pair.mol_i;
        int j = pair.mol_j;

        // Translation for molecule j
        Vec3 cell_translation = m_crystal.unit_cell().to_cartesian(
            pair.cell_shift.cast<double>());
        const Vec3 disp_ij =
            molecules[j].position + cell_translation - molecules[i].position;

        // Electrostatic interaction.
        // COM gate: skip electrostatics for pairs with COM distance > cutoff.
        // This matches DMACRYS TBLCNT which selects molecule pairs by COM distance.
        // Ewald correction compensates for qq+qμ+μμ regardless of pair selection.
        bool include_elec = m_use_cartesian;
        double elec_weight = pair.weight;
        if (switched) {
            pair_disp[pair_idx] = disp_ij;
            pair_switch[pair_idx] = evaluate_cutoff_spline(
                disp_ij.norm(), elec_com_cutoff - m_pair_switch_width,
                elec_com_cutoff, 5);
            elec_weight *= pair_switch[pair_idx].value;
            if (elec_weight == 0.0) include_elec = false;
        } else if (include_elec && m_use_com_elec_gate &&
                   pair.com_distance > elec_com_cutoff) {
            include_elec = false;
        }
        if (include_elec) {
            sw.start(3);
            // Pass cell_translation as offset_B to avoid copying CartesianMolecule
            auto elec_result = compute_molecule_forces_torques(
                cart_mols[i],
                cart_mols[j],
                elec_site_cutoff,
                m_max_interaction_order,
                cell_translation,
                elec_taper);
            sw.stop(3);

            double e_elec = elec_weight * elec_result.energy;
            if (switched) pair_elec[pair_idx] += pair.weight * elec_result.energy;
            result.electrostatic_energy += e_elec;
            result.molecule_energies[i] += e_elec * 0.5;
            result.molecule_energies[j] += e_elec * 0.5;

            result.forces[i] += elec_weight * elec_result.force_A;
            result.forces[j] += elec_weight * elec_result.force_B;
            result.torques[i] += elec_weight * elec_result.grad_angle_axis_A;
            result.torques[j] += elec_weight * elec_result.grad_angle_axis_B;
            add_pair_strain_gradient(
                result.strain_gradient, elec_result.force_A, disp_ij, elec_weight);
        }

        // Short-range interaction
        double sr_energy = 0.0;
        Vec3 sr_force_i = Vec3::Zero();
        Vec3 sr_force_j = Vec3::Zero();
        Vec3 sr_torque_i = Vec3::Zero();
        Vec3 sr_torque_j = Vec3::Zero();

        sw.start(4);
        compute_short_range_pair(
            i, j,
            molecules[i], molecules[j],
            cell_translation,
            pair.weight,
            sr_energy,
            sr_force_i, sr_force_j,
            sr_torque_i, sr_torque_j,
            static_cast<int>(pair_idx),
            &mol_cache[i], &mol_cache[j]);
        sw.stop(4);

        result.repulsion_dispersion += sr_energy;
        result.molecule_energies[i] += sr_energy * 0.5;
        result.molecule_energies[j] += sr_energy * 0.5;

        result.forces[i] += sr_force_i;
        result.forces[j] += sr_force_j;
        result.torques[i] += sr_torque_i;
        result.torques[j] += sr_torque_j;
        add_pair_strain_gradient(result.strain_gradient, sr_force_i, disp_ij, 1.0);
    }

    // Ewald correction for charge-charge electrostatics
    // (with the pair switch, over the pairs it leaves on, each weighted by it)
    std::vector<NeighborPair> switched_pairs;
    std::vector<size_t> switched_index;
    if (switched) {
        for (size_t k = 0; k < m_neighbors.size(); ++k) {
            if (pair_switch[k].value <= 0.0) continue;
            NeighborPair p = m_neighbors[k];
            p.weight *= pair_switch[k].value;
            switched_pairs.push_back(p);
            switched_index.push_back(k);
        }
    }
    const auto& ewald_pairs = switched ? switched_pairs : m_neighbors;
    const bool ewald_gate = switched ? false : m_use_com_elec_gate;
    if (m_use_ewald) {
        sw.start(5);
        std::vector<double> ewald_pair_energy;
        auto ewald = compute_charge_ewald_correction(
            molecules, cart_mols, ewald_pairs, ewald_gate,
            switched ? &ewald_pair_energy : nullptr);
        for (size_t q = 0; q < ewald_pair_energy.size(); ++q) {
            const size_t k = switched_index[q];
            pair_elec[k] += ewald_pair_energy[q] / pair_switch[k].value;
        }
        sw.stop(5);
        result.electrostatic_energy += ewald.energy;
        for (int i = 0; i < N; ++i) {
            result.forces[i] += ewald.forces[i];
            result.torques[i] += ewald.torques[i];
        }

        // Chain-rule strain contribution from Ewald site-position dependence
        // through molecule COM strain (orientation fixed in this model).
        {
            const auto& B = voigt_basis_matrices();
            for (int m = 0; m < N; ++m) {
                for (int a = 0; a < 6; ++a) {
                    result.strain_gradient[a] +=
                        (-ewald.forces[m]).dot(B[a] * molecules[m].position);
                }
            }
        }

        // Add explicit Ewald lattice/cell contribution to dE/dE at fixed
        // Cartesian site coordinates (image translations, reciprocal lattice,
        // and 1/V prefactor terms).
        auto ewald_sites = gather_ewald_sites(cart_mols, m_ewald_dipole);
        if (!ewald_sites.empty()) {
            auto mol_site_indices = build_mol_site_indices(cart_mols);
            EwaldParams params;
            ensure_ewald_params_initialized();
            params.alpha = m_ewald_alpha_fixed;
            params.kmax = m_ewald_kmax_fixed;
            params.include_dipole = m_ewald_dipole;
            if (!m_ewald_lattice_cache) {
                m_ewald_lattice_cache = std::make_unique<EwaldLatticeCache>(
                    build_ewald_lattice_cache(m_crystal.unit_cell(), params));
            }
            // Full Ewald strain derivatives in the rigid-body strain model:
            // site positions follow molecule COM affine strain (orientation fixed),
            // plus explicit lattice dependence (image vectors, reciprocal lattice, 1/V).
            auto ewald_strain = compute_ewald_explicit_strain_terms(
                ewald_sites, m_crystal.unit_cell(), ewald_pairs, mol_site_indices,
                effective_electrostatic_com_cutoff(), ewald_gate,
                elec_site_cutoff,
                params,
                m_electrostatic_taper.is_valid() ? &m_electrostatic_taper : nullptr,
                m_ewald_lattice_cache.get());
            result.strain_gradient += ewald_strain.grad;
        }
    }

    // The switch's own force: E_k = s(|d|) e_k for the pair's centre
    // separation d, so dE_k/dd = s' e_k d/|d|, on both centres and (through
    // d, which strains with the cell) the strain
    if (switched) {
        for (size_t k = 0; k < m_neighbors.size(); ++k) {
            const double ds = pair_switch[k].first_derivative;
            if (ds == 0.0 || pair_elec[k] == 0.0) continue;
            const Vec3& d = pair_disp[k];
            const Vec3 dE_dd = ds * pair_elec[k] * d / d.norm();
            const auto& pair = m_neighbors[k];
            result.forces[pair.mol_i] += dE_dd;
            result.forces[pair.mol_j] -= dE_dd;
            add_pair_strain_gradient(result.strain_gradient, dE_dd, d, 1.0);
        }
    }

    result.total_energy = result.electrostatic_energy + result.repulsion_dispersion;

    occ::log::debug("compute() timing: cache={:.3f}ms orient={:.3f}ms "
                     "cartesian={:.3f}ms elec={:.3f}ms SR={:.3f}ms ewald={:.3f}ms",
                     sw.read(0)*1e3, sw.read(1)*1e3, sw.read(2)*1e3,
                     sw.read(3)*1e3, sw.read(4)*1e3, sw.read(5)*1e3);

    occ::timing::stop(occ::timing::crystal_energy);
    return result;
}

double CrystalEnergy::compute_energy(const std::vector<MoleculeState>& molecules) {
    // Simplified version without gradient computation
    // For now, just call compute() and return energy
    // Could be optimized later to skip gradient calculation
    return compute(molecules).total_energy;
}

int CrystalEnergy::max_multipole_rank() const {
    int max_rank = 0;
    for (const auto& mp : m_multipoles) {
        const auto& cart = mp.cartesian();
        for (const auto& site : cart.sites) {
            max_rank = std::max(max_rank, site.rank);
        }
    }
    return max_rank;
}

size_t CrystalEnergy::num_sites() const {
    size_t total = 0;
    for (const auto& mp : m_multipoles) {
        total += mp.cartesian().sites.size();
    }
    return total;
}

std::vector<PairEnergyDebug> CrystalEnergy::debug_pair_energies(const std::vector<MoleculeState>& molecules) {
    const int N = static_cast<int>(molecules.size());
    std::vector<PairEnergyDebug> out;
    out.reserve(m_neighbors.size());

    // Update multipole orientations
    for (int i = 0; i < N; ++i) {
        m_multipoles[i].set_orientation(
            molecules[i].rotation_matrix(),
            molecules[i].position);
    }

    // Pre-build Cartesian molecules
    std::vector<CartesianMolecule> cart_mols;
    cart_mols.reserve(N);
    for (int i = 0; i < N; ++i) {
        cart_mols.push_back(m_multipoles[i].cartesian());
    }

    for (const auto& pair : m_neighbors) {
        int i = pair.mol_i;
        int j = pair.mol_j;

        Vec3 cell_translation = m_crystal.unit_cell().to_cartesian(
            pair.cell_shift.cast<double>());

        PairEnergyDebug dbg;
        dbg.mol_i = i;
        dbg.mol_j = j;
        dbg.cell_shift = pair.cell_shift;
        dbg.weight = pair.weight;

        Vec3 com_i = molecules[i].position;
        Vec3 com_j = molecules[j].position + cell_translation;
        dbg.com_distance = (com_j - com_i).norm();

        bool include_elec = m_use_cartesian;
        if (include_elec && m_use_com_elec_gate &&
            pair.com_distance > effective_electrostatic_com_cutoff()) {
            include_elec = false;
        }
        if (include_elec) {
            auto elec = compute_molecule_forces_torques(
                cart_mols[i], cart_mols[j],
                effective_electrostatic_site_cutoff(),
                m_max_interaction_order,
                cell_translation,
                m_electrostatic_taper.is_valid() ? &m_electrostatic_taper : nullptr);
            dbg.electrostatic = pair.weight * elec.energy;
            dbg.total += dbg.electrostatic;
        }

        if (m_force_field != ForceFieldType::None) {
            double sr_energy = 0.0;
            int sr_pairs = 0;
            Vec3 dummyF, dummyF2, dummyT, dummyT2;
            compute_short_range_pair(i, j, molecules[i], molecules[j], cell_translation,
                                     pair.weight, sr_energy, dummyF, dummyF2, dummyT, dummyT2,
                                     -1, nullptr, nullptr, &sr_pairs);
            dbg.short_range = sr_energy;
            dbg.short_range_site_pairs = sr_pairs;
            dbg.total += sr_energy;
        }

        out.push_back(dbg);
    }

    return out;
}

std::vector<int> CrystalEnergy::neighbor_shell_histogram() const {
    std::vector<int> bins(5, 0);
    for (const auto& pair : m_neighbors) {
        Vec3 shift = m_crystal.unit_cell().to_cartesian(pair.cell_shift.cast<double>());
        Vec3 com_i = m_crystal.symmetry_unique_molecules()[pair.mol_i].center_of_mass();
        Vec3 com_j = m_crystal.symmetry_unique_molecules()[pair.mol_j].center_of_mass() + shift;
        double d = (com_j - com_i).norm();
        if (d < 3.0) bins[0]++; else if (d < 6.0) bins[1]++; else if (d < 10.0) bins[2]++; else if (d < 15.0) bins[3]++; else bins[4]++;
    }
    return bins;
}

// ============================================================================
// Charge-Charge Ewald Correction (thin wrapper around standalone engine)
// ============================================================================

CrystalEnergy::EwaldCorrectionResult CrystalEnergy::compute_charge_ewald_correction(
    const std::vector<MoleculeState>& molecules,
    const std::vector<CartesianMolecule>& cart_mols) const {
    return compute_charge_ewald_correction(molecules, cart_mols, m_neighbors,
                                           m_use_com_elec_gate, nullptr);
}

CrystalEnergy::EwaldCorrectionResult CrystalEnergy::compute_charge_ewald_correction(
    const std::vector<MoleculeState>& molecules,
    const std::vector<CartesianMolecule>& cart_mols,
    const std::vector<NeighborPair>& pairs, bool use_com_gate,
    std::vector<double>* pair_energies) const {

    const int N = static_cast<int>(molecules.size());
    EwaldCorrectionResult ewald_result;
    ewald_result.forces.resize(N, Vec3::Zero());
    ewald_result.torques.resize(N, Vec3::Zero());

    // Gather sites and indices from CartesianMolecules
    auto ewald_sites = gather_ewald_sites(cart_mols, m_ewald_dipole);
    auto mol_site_indices = build_mol_site_indices(cart_mols);

    if (ewald_sites.empty()) return ewald_result;

    // Select Ewald parameters
    EwaldParams params;
    ensure_ewald_params_initialized();
    params.alpha = m_ewald_alpha_fixed;
    params.kmax = m_ewald_kmax_fixed;
    double elec_site_cutoff = effective_electrostatic_site_cutoff();
    params.include_dipole = m_ewald_dipole;

    // Lazy-build lattice cache on first call (reused across evaluations
    // while the unit cell and Ewald params don't change).
    if (!m_ewald_lattice_cache) {
        m_ewald_lattice_cache = std::make_unique<EwaldLatticeCache>(
            build_ewald_lattice_cache(m_crystal.unit_cell(), params));
    }

    // Call standalone Ewald engine with cached lattice
    auto raw = compute_ewald_correction(
        ewald_sites, m_crystal.unit_cell(), pairs,
        mol_site_indices, effective_electrostatic_com_cutoff(),
        use_com_gate, elec_site_cutoff, params,
        m_electrostatic_taper.is_valid() ? &m_electrostatic_taper : nullptr,
        m_ewald_lattice_cache.get(), pair_energies);

    ewald_result.energy = raw.energy;

    // Map per-site forces to rigid-body forces and torques
    for (size_t k = 0; k < ewald_sites.size(); ++k) {
        int m = ewald_sites[k].mol_index;
        const Vec3& f_kJ = raw.site_forces[k];

        ewald_result.forces[m] += f_kJ;

        // Lab-frame angular gradient from lever arm:
        // torque_lab = lever × force = -(lever × dE/dr) = -dE/dψ_lab
        // So -torque_lab = +dE/dψ_lab (consistent with grad_angle_axis convention)
        Vec3 lever = ewald_sites[k].position - molecules[m].position;
        Vec3 torque_lab = lever.cross(f_kJ);
        ewald_result.torques[m] -= torque_lab;
    }

    // The Ewald dipoles turn with their molecule: under the left
    // perturbation R -> exp([dpsi]x) R a lab dipole moves by dpsi x mu, so
    // dE/dpsi gains mu x dE/dmu.
    if (params.include_dipole && raw.site_dipole_gradients.rows() > 0) {
        for (size_t k = 0; k < ewald_sites.size(); ++k) {
            const Vec3 dE_dmu =
                raw.site_dipole_gradients.row(static_cast<int>(k)).transpose();
            ewald_result.torques[ewald_sites[k].mol_index] +=
                ewald_sites[k].dipole.cross(dE_dmu);
        }
    }

    return ewald_result;
}

} // namespace occ::mults
