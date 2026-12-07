#include <Eigen/LU>
#include <Eigen/Eigenvalues>
#include <CLI/App.hpp>
#include <filesystem>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <fstream>
#include <fmt/os.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/core/timings.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/io/cifparser.h>
#include <occ/io/cifwriter.h>
#include <occ/io/structure_format.h>
#include <occ/main/occ_ropt.h>
#include <occ/mults/crystal_calculator.h>
#include <occ/mults/crystal_energy.h>
#include <occ/mults/crystal_energy_setup.h>
#include <occ/mults/multipole_source.h>
#include <numbers>

namespace fs = std::filesystem;
using occ::crystal::Crystal;
using occ::mults::CrystalEnergy;
using occ::mults::ForceFieldType;
using occ::mults::MultipoleSource;
using occ::mults::MoleculeState;

namespace {

Crystal read_crystal(const std::string &filename) {
    occ::io::CifParser parser;
    return parser.parse_crystal_from_file(filename).value();
}

void set_charges_and_multiplicities(const std::string &charge_string,
                                    const std::string &multiplicity_string,
                                    std::vector<occ::core::Molecule> &molecules) {
    if (!charge_string.empty()) {
        std::vector<int> charges;
        auto tokens = occ::util::tokenize(charge_string, ",");
        for (const auto &token : tokens) {
            charges.push_back(std::stoi(token));
        }
        if (charges.size() != molecules.size()) {
            throw std::runtime_error(
                fmt::format("Require {} charges to be specified, found {}",
                            molecules.size(), charges.size()));
        }
        for (size_t i = 0; i < charges.size(); i++) {
            occ::log::info("Setting net charge for molecule {} = {}", i, charges[i]);
            molecules[i].set_charge(charges[i]);
        }
    }

    if (!multiplicity_string.empty()) {
        std::vector<int> multiplicities;
        auto tokens = occ::util::tokenize(multiplicity_string, ",");
        for (const auto &token : tokens) {
            multiplicities.push_back(std::stoi(token));
        }
        if (multiplicities.size() != molecules.size()) {
            throw std::runtime_error(
                fmt::format("Require {} multiplicities to be specified, found {}",
                            molecules.size(), multiplicities.size()));
        }
        for (size_t i = 0; i < multiplicities.size(); i++) {
            occ::log::info("Setting multiplicity for molecule {} = {}", i,
                           multiplicities[i]);
            molecules[i].set_multiplicity(multiplicities[i]);
        }
    }
}

struct NeighborInteractionRow {
    int center = -1;
    int neighbor = -1;
    occ::IVec3 shift = occ::IVec3::Zero();
    double nearest_distance = 0.0;
    double com_distance = 0.0;
    double electrostatic = 0.0;
    double short_range = 0.0;
    int short_range_site_pairs = 0;
    double total = 0.0;
};

double compute_nearest_contact_distance(const CrystalEnergy& energy,
                                       const std::vector<MoleculeState>& states,
                                       const occ::mults::PairEnergyDebug& pair) {
    const auto& geom = energy.molecule_geometry();
    if (geom.empty()) {
        return pair.com_distance;
    }

    const int gi = (geom.size() == 1) ? 0 : std::clamp(pair.mol_i, 0, static_cast<int>(geom.size()) - 1);
    const int gj = (geom.size() == 1) ? 0 : std::clamp(pair.mol_j, 0, static_cast<int>(geom.size()) - 1);
    const auto& geom_i = geom[gi];
    const auto& geom_j = geom[gj];
    if (geom_i.atom_positions.empty() || geom_j.atom_positions.empty()) {
        return pair.com_distance;
    }

    const occ::Mat3 R_i = states[pair.mol_i].rotation_matrix();
    const occ::Mat3 R_j = states[pair.mol_j].rotation_matrix();
    const occ::Vec3 t = energy.crystal().unit_cell().to_cartesian(
        pair.cell_shift.cast<double>());

    double r_min = std::numeric_limits<double>::infinity();
    for (const auto& a_body : geom_i.atom_positions) {
        const occ::Vec3 a = states[pair.mol_i].position + R_i * a_body;
        for (const auto& b_body : geom_j.atom_positions) {
            const occ::Vec3 b = states[pair.mol_j].position + t + R_j * b_body;
            r_min = std::min(r_min, (b - a).norm());
        }
    }

    return std::isfinite(r_min) ? r_min : pair.com_distance;
}

void print_neighbor_interaction_table(CrystalEnergy& energy,
                                      const std::vector<MoleculeState>& states) {
    if (states.empty()) {
        return;
    }

    constexpr int max_rows_per_molecule = 24;
    constexpr double nearest_shell_extra = 1.0; // Angstrom beyond the closest contact

    auto pairs = energy.debug_pair_energies(states);
    if (pairs.empty()) {
        occ::log::info("");
        occ::log::info("Nearest-neighbor dimer interaction summary: no neighbor pairs");
        return;
    }

    double pair_sum_elec = 0.0;
    double pair_sum_sr = 0.0;
    double pair_sum_total = 0.0;
    double pair_sum_sr_cross = 0.0;
    double pair_sum_sr_self = 0.0;
    long long pair_sum_sr_site_pairs = 0;
    for (const auto& p : pairs) {
        pair_sum_elec += p.electrostatic;
        pair_sum_sr += p.short_range;
        pair_sum_total += p.total;
        if (p.mol_i == p.mol_j) {
            pair_sum_sr_self += p.short_range;
        } else {
            pair_sum_sr_cross += p.short_range;
        }
        pair_sum_sr_site_pairs += static_cast<long long>(p.short_range_site_pairs);
    }

    const double inv_nmol = 1.0 / static_cast<double>(states.size());
    const double pair_elec_per_mol = pair_sum_elec * inv_nmol;
    const double pair_sr_per_mol = pair_sum_sr * inv_nmol;
    const double pair_total_per_mol = pair_sum_total * inv_nmol;

    // Re-evaluate once to expose full-model (including unresolved Ewald terms)
    // alongside pair-resolved real-space totals.
    const auto full = energy.compute(states);
    const double full_elec_per_mol = full.electrostatic_energy * inv_nmol;
    const double full_sr_per_mol = full.repulsion_dispersion * inv_nmol;
    const double full_total_per_mol = full.total_energy * inv_nmol;

    std::vector<std::vector<NeighborInteractionRow>> rows_by_center(states.size());
    for (const auto& p : pairs) {
        if (p.mol_i < 0 || p.mol_j < 0 ||
            p.mol_i >= static_cast<int>(states.size()) ||
            p.mol_j >= static_cast<int>(states.size())) {
            continue;
        }

        const double rn = compute_nearest_contact_distance(energy, states, p);
        NeighborInteractionRow a;
        a.center = p.mol_i;
        a.neighbor = p.mol_j;
        a.shift = p.cell_shift;
        a.nearest_distance = rn;
        a.com_distance = p.com_distance;
        a.electrostatic = p.electrostatic;
        a.short_range = p.short_range;
        a.short_range_site_pairs = p.short_range_site_pairs;
        a.total = p.total;
        rows_by_center[a.center].push_back(a);

        NeighborInteractionRow b;
        b.center = p.mol_j;
        b.neighbor = p.mol_i;
        b.shift = -p.cell_shift;
        b.nearest_distance = rn;
        b.com_distance = p.com_distance;
        b.electrostatic = p.electrostatic;
        b.short_range = p.short_range;
        b.short_range_site_pairs = p.short_range_site_pairs;
        b.total = p.total;
        rows_by_center[b.center].push_back(b);
    }

    occ::log::info("");
    occ::log::info("Nearest-neighbor dimer interaction summary (final structure):");
    if (energy.use_ewald()) {
        occ::log::info("  Note: pair electrostatics are real-space terms; reciprocal/self Ewald terms are not pair-resolved.");
    }
    occ::log::info("  Pair-resolved (real-space) per molecule: E_elec={:+.3f}  E_sr={:+.3f}  E_tot={:+.3f} kJ/mol",
                   pair_elec_per_mol, pair_sr_per_mol, pair_total_per_mol);
    occ::log::info("    SR decomposition per molecule: cross={:+.3f} self-image={:+.3f} kJ/mol",
                   pair_sum_sr_cross * inv_nmol, pair_sum_sr_self * inv_nmol);
    occ::log::info("  Pair-resolved short-range site pairs (unique, weighted-dimer sum): {}",
                   pair_sum_sr_site_pairs);
    if (energy.use_ewald()) {
        const double unresolved = full_total_per_mol - pair_total_per_mol;
        const double unresolved_elec = full_elec_per_mol - pair_elec_per_mol;
        occ::log::info("  Unresolved (mainly reciprocal/self Ewald) per molecule: E_elec={:+.3f}  E_tot={:+.3f} kJ/mol",
                       unresolved_elec, unresolved);
    }
    occ::log::info("  Full model per molecule: E_elec={:+.3f}  E_sr={:+.3f}  E_tot={:+.3f} kJ/mol",
                   full_elec_per_mol, full_sr_per_mol, full_total_per_mol);

    for (size_t center = 0; center < rows_by_center.size(); ++center) {
        auto& rows = rows_by_center[center];
        if (rows.empty()) {
            continue;
        }
        std::sort(rows.begin(), rows.end(),
                  [](const auto& lhs, const auto& rhs) {
                      if (lhs.nearest_distance != rhs.nearest_distance) {
                          return lhs.nearest_distance < rhs.nearest_distance;
                      }
                      return lhs.com_distance < rhs.com_distance;
                  });

        const double rn_cut = rows.front().nearest_distance + nearest_shell_extra;
        size_t n_shell = 0;
        while (n_shell < rows.size() && rows[n_shell].nearest_distance <= rn_cut) {
            ++n_shell;
        }
        if (n_shell == 0) {
            n_shell = std::min<size_t>(rows.size(), 1);
        }
        const size_t n_show = std::min<size_t>(n_shell, max_rows_per_molecule);

        double total_all = 0.0;
        long long sr_site_pairs_all = 0;
        for (const auto& r : rows) {
            total_all += r.total;
            sr_site_pairs_all += static_cast<long long>(r.short_range_site_pairs);
        }

        occ::log::info("  Molecule {}: {} nearest-shell dimers shown ({} total neighbors)",
                       center, n_show, rows.size());
        occ::log::info("    {:>7s} {:>7s} {:>13s} {:>6s} {:>9s} {:>9s} {:>9s}",
                       "Rn", "Rc", "Shift(hkl)", "Nbr", "E_elec", "E_sr", "E_tot");
        for (size_t i = 0; i < n_show; ++i) {
            const auto& r = rows[i];
            occ::log::info("    {:7.3f} {:7.3f} [{:2d} {:2d} {:2d}] {:6d} {:9.3f} {:9.3f} {:9.3f}",
                           r.nearest_distance, r.com_distance,
                           r.shift[0], r.shift[1], r.shift[2], r.neighbor,
                           r.electrostatic, r.short_range, r.total);
        }
        if (n_show < n_shell) {
            occ::log::info("    ... truncated nearest shell: showing {} of {} entries",
                           n_show, n_shell);
        }
        occ::log::info("    Molecule {} full interaction sum (all neighbors): {:+.3f} kJ/mol", center, total_all);
        occ::log::info("    Molecule {} lattice-energy share from pair terms (1/2 sum): {:+.3f} kJ/mol",
                       center, 0.5 * total_all);
        occ::log::info("    Molecule {} short-range site pairs (all neighbors): {}",
                       center, sr_site_pairs_all);
    }
}

} // anonymous namespace

namespace occ::main {

namespace {

/// The force field: from a structure JSON (explicit rigid bodies and
/// potentials), else multipoles of the crystal's molecules at `level`.
struct PreparedInputs {
    mults::CrystalEnergySetup setup;
    std::optional<occ::io::StructureInput> structure_input;
};

PreparedInputs prepare_from_json(const std::string &json_path) {
    occ::log::info("Loading structure JSON from {}", json_path);
    auto si = occ::io::read_structure_json(json_path);

    occ::log::info("  Title: {}", si.title);
    occ::log::info("  {} molecule types, {} independent molecules",
                   si.molecule_types().size(), si.crystal.molecules.size());
    occ::log::info("  {} Buckingham pairs", si.potentials().buckingham.size());

    if (si.reference.total != 0.0) {
        occ::log::info("  Reference energy: {:.6f} kJ/mol", si.reference.total);
    }
    if (si.settings().spline_min > 0.0) {
        occ::log::info("  SPLI settings: min={:.3f} max={:.3f} order={}",
                       si.settings().spline_min, si.settings().spline_max,
                       si.settings().spline_order);
    }

    auto setup = mults::from_structure_input(si);
    return PreparedInputs{std::move(setup), std::move(si)};
}

PreparedInputs prepare_from_dma(const DmaLatticeSettings &settings,
                                const std::string &filename,
                                const std::string &basename) {
    occ::log::info("Loading crystal from {}", filename);
    Crystal cryst = read_crystal(filename);

    mults::MultipoleConfig mp_config;
    mp_config.method = settings.level;
    mp_config.basename = basename;
    occ::log::info("Distributed multipoles from {} monomer wavefunctions",
                   settings.level);

    auto setup = mults::from_crystal(cryst, mp_config);
    return PreparedInputs{std::move(setup), std::nullopt};
}

bool is_structure_json(const std::string &filename) {
    if (fs::path(filename).extension().string() != ".json")
        return false;
    try {
        return occ::io::is_structure_format(filename);
    } catch (...) {
        return false;
    }
}

} // namespace

void run_dma_lattice_energy(const std::string &filename,
                            const DmaLatticeSettings &settings,
                            const CrystalRelaxOptions &relax,
                            const std::string &basename,
                            const std::string &cif_filename) {
    auto prepared = is_structure_json(filename)
                        ? prepare_from_json(filename)
                        : prepare_from_dma(settings, filename, basename);
    prepared.setup.use_ewald = settings.use_ewald;
    prepared.setup.max_interaction_order = settings.max_interaction_order;
    prepared.setup.cutoff_radius =
        std::max(settings.neighbor_radius, prepared.setup.cutoff_radius);
    prepared.setup.pair_switch_width = settings.switch_width;
    prepared.setup.neighbor_skin =
        settings.switch_width > 0.0 ? settings.neighbor_skin : 0.0;
    CrystalRelaxOptions options = relax;
    options.elastic = options.elastic || settings.elastic;
    if (prepared.structure_input && options.pressure_gpa == 0.0)
        options.pressure_gpa = prepared.structure_input->settings().pressure_gpa;

    occ::log::info("DMA force field: {} molecules, cutoff {:.1f} A (switched "
                   "over the last {:.1f} A), Ewald {}, "
                   "multipole interactions to order {}",
                   prepared.setup.molecules.size(),
                   prepared.setup.cutoff_radius, settings.switch_width,
                   settings.use_ewald ? "on" : "off",
                   settings.max_interaction_order);
    const auto saved_setup = prepared.setup;
    const auto reference = prepared.setup.reference_crystal;
    mults::CrystalCalculator calc(std::move(prepared.setup));
    const auto structure = calc.structure();
    const int z = static_cast<int>(saved_setup.molecules.size());
    constexpr double kj = occ::units::AU_TO_KJ_PER_MOL;

    if (!options.active()) {
        const auto r = calc.compute(structure.positions, structure.lattice);
        occ::log::info("DMA force field lattice energy per molecule ({} in "
                       "the cell): electrostatic {:.3f}, repulsion-dispersion "
                       "{:.3f}, total {:.3f} kJ/mol",
                       z, r.components[0].second * kj / z,
                       r.components[1].second * kj / z, r.energy * kj / z);
        print_neighbor_interaction_table(
            calc.energy(), calc.states(structure.positions, structure.lattice));
        occ::log::info("Lattice energy: {:.3f} kJ/mol", r.energy * kj / z);
        return;
    }

    const auto report =
        relax_and_report(calc, structure, reference ? &*reference : nullptr,
                         options, z, basename, cif_filename);
    const auto &r = report.result;
    occ::log::info("Lattice energy: {:.3f} kJ/mol (relaxed; static {:.3f})",
                   r.final.energy * kj / z, r.initial.energy * kj / z);
    const auto states = calc.states(r.positions, r.lattice);

    if (!reference) {
        // a structure JSON: the relaxed cell in P1
        const auto filename_out =
            cif_filename.empty() ? basename + "_relaxed.cif" : cif_filename;
        const Crystal p1(
            occ::crystal::AsymmetricUnit(r.lattice.inverse() * r.positions,
                                         structure.atomic_numbers),
            occ::crystal::SpaceGroup(1),
            occ::crystal::UnitCell::from_lattice_vectors(
                r.lattice * occ::units::BOHR_TO_ANGSTROM));
        occ::io::CifWriter writer;
        writer.write(filename_out, p1, basename + "_relaxed");
        occ::log::info("wrote the relaxed structure (P1) to {}", filename_out);
    }

    print_neighbor_interaction_table(calc.energy(), states);

    if (!settings.structure_json.empty()) {
        occ::log::info("Writing structure JSON to {}", settings.structure_json);
        auto final_setup = saved_setup;
        for (int m = 0; m < static_cast<int>(states.size()); ++m) {
            final_setup.molecules[m].com = states[m].position;
            final_setup.molecules[m].angle_axis = states[m].angle_axis;
            final_setup.molecules[m].parity = states[m].parity;
        }
        auto si = mults::to_structure_input(final_setup, basename);
        si.basis.settings.pressure_gpa = options.pressure_gpa;
        si.reference.total = r.final.energy * kj / z;
        si.reference.components["electrostatic"] =
            r.final.components[0].second * kj / z;
        si.reference.components["buckingham"] =
            r.final.components[1].second * kj / z;
        try {
            occ::io::write_structure_json(settings.structure_json, si);
        } catch (const std::exception &e) {
            occ::log::warn("Failed to write structure JSON: {}", e.what());
        }
    }
}

CLI::App *add_ropt_subcommand(CLI::App &app) {
    CLI::App *ropt = app.add_subcommand(
        "ropt", "[deprecated: use 'occ elat -m dma --relax'] optimize a "
                "rigid molecule crystal structure with the DMA force field");

    auto config = std::make_shared<RoptSettings>();

    // Input/output
    ropt->add_option("crystal", config->crystal_filename,
                     "input crystal structure (CIF or structure JSON)")
        ->required();
    ropt->add_option("-o,--output", config->output_filename,
                     "output CIF filename (default: <input>_opt.cif)");
    ropt->add_option("--write-structure", config->structure_json,
                     "write structure JSON after optimization");
    ropt->add_option("--write-elastic", config->elastic_tensor_file,
                     "write elastic tensor to file (.json or .txt)");
    ropt->add_flag("--trajectory", config->write_trajectory,
                   "write trajectory to XYZ file");

    // DMA model (CIF path only)
    ropt->add_option("-m,--model", config->model_name,
                     "wavefunction level for the multipoles (default: "
                     "ce-b3lyp; 'occ elat -m dma --dma-level')");
    ropt->add_option("--charges", config->charge_string,
                     "molecular charges (comma-separated; unused)");
    ropt->add_option("--multiplicities", config->multiplicity_string,
                     "spin multiplicities (comma-separated; unused)");

    // Optimization
    ropt->add_option("--optimizer", config->optimizer,
                     "optimization method: mstmin (default), lbfgs, "
                     "trust-region")
        ->check(CLI::IsMember({"trust-region", "lbfgs", "mstmin"}));
    ropt->add_option("-r,--radius", config->neighbor_radius,
                     "neighbor cutoff in Angstrom (default: 20.0)");
    ropt->add_option("--gtol", config->gradient_tolerance,
                     "gradient convergence tolerance, kJ/mol/A, as "
                     "'occ elat --gtol' (default: 0.01)");
    ropt->add_option("--etol", config->energy_tolerance,
                     "ignored (convergence is on the gradient)");
    ropt->add_option("--max-iter", config->max_iterations,
                     "maximum energy evaluations (default: 500)");
    ropt->add_option("--max-order", config->max_interaction_order,
                     "max multipole interaction order lA+lB (default: 4)");

    // Cell optimization
    ropt->add_flag("--optimize-cell", config->optimize_cell,
                   "optimize unit cell (constrained by lattice symmetry)");
    ropt->add_option("--pressure", config->external_pressure_gpa,
                     "external pressure in GPa (enthalpy objective)");
    ropt->add_flag("--no-elastic", [config](int64_t) {
        config->compute_elastic_tensor = false;
    }, "skip elastic tensor after cell optimization");

    // Electrostatics
    ropt->add_flag("--no-ewald", [config](int64_t) {
        config->use_ewald = false;
    }, "disable Ewald electrostatics");

    ropt->fallthrough();
    ropt->callback([config]() { run_ropt_subcommand(*config); });

    return ropt;
}

void run_ropt_subcommand(const RoptSettings &settings) {
    occ::log::warn("'occ ropt' is deprecated: it is 'occ elat -m dma --relax' "
                   "(--fixed-cell unless --optimize-cell)");
    const std::string basename =
        fs::path(settings.crystal_filename).stem().string();

    DmaLatticeSettings dma;
    dma.level = settings.model_name;
    dma.neighbor_radius = settings.neighbor_radius;
    dma.max_interaction_order = settings.max_interaction_order;
    dma.use_ewald = settings.use_ewald;
    dma.elastic = settings.compute_elastic_tensor;
    dma.structure_json = settings.structure_json;

    CrystalRelaxOptions relax;
    relax.relax = true;
    relax.fixed_cell = !settings.optimize_cell;
    relax.pressure_gpa = settings.external_pressure_gpa;
    relax.optimizer = settings.optimizer;
    relax.gradient_tolerance = settings.gradient_tolerance;
    relax.max_iterations = settings.max_iterations;
    relax.elastic_tensor_file = settings.elastic_tensor_file;
    relax.trajectory = settings.write_trajectory;

    run_dma_lattice_energy(settings.crystal_filename, dma, relax, basename,
                           settings.output_filename.empty()
                               ? basename + "_opt.cif"
                               : settings.output_filename);
}

} // namespace occ::main
