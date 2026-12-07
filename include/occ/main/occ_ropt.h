#pragma once
#include <CLI/App.hpp>
#include <occ/main/crystal_relax.h>
#include <string>

namespace occ::main {

/// The DMA force field: distributed multipoles of each molecule (from a
/// monomer wavefunction at `level`) with Williams Buckingham
/// repulsion-dispersion, summed over the periodic crystal (Ewald for the
/// charges and dipoles). `occ elat -m dma`.
struct DmaLatticeSettings {
    /// the monomer wavefunction behind the multipoles (MultipoleConfig::method)
    std::string level = "ce-b3lyp";
    double neighbor_radius = 20.0; ///< Angstrom
    int max_interaction_order = 4;
    bool use_ewald = true;
    /// Angstrom: each molecule pair's electrostatics, and each site pair's
    /// repulsion-dispersion, switched smoothly to zero over this last
    /// stretch below the cutoff, so the energy is smooth for relaxation and
    /// does not depend on when the neighbour list was built; 0 cuts hard
    /// (DMACRYS)
    double switch_width = 1.0;
    /// Angstrom beyond the cutoff the neighbour list reaches (with a switch)
    double neighbor_skin = 2.0;
    /// the elastic tensor after a free-cell relaxation
    bool elastic = true;
    /// write the (relaxed) structure as a structure JSON
    std::string structure_json;
};

/// The lattice energy of a crystal (CIF) or structure JSON with the DMA
/// force field and, with `relax` active, the relaxed energy, structure
/// (`cif_filename`, default <basename>_relaxed.cif) and elastic tensor.
void run_dma_lattice_energy(const std::string &filename,
                            const DmaLatticeSettings &settings,
                            const CrystalRelaxOptions &relax,
                            const std::string &basename,
                            const std::string &cif_filename = "");

/// `occ ropt`, deprecated: `occ elat -m dma --relax`, with ropt's options.
struct RoptSettings {
    // Input/output
    std::string crystal_filename;
    std::string output_filename;
    std::string structure_json;
    std::string elastic_tensor_file;

    // DMA model (CIF path only): the multipoles' wavefunction level
    std::string model_name = "ce-b3lyp";
    std::string charge_string;
    std::string multiplicity_string;

    // Optimization
    std::string optimizer = "mstmin"; // "mstmin", "lbfgs", "trust-region"
    double neighbor_radius = 20.0;
    double gradient_tolerance = 0.01; ///< kJ/mol/Angstrom, as elat --gtol
    double energy_tolerance = 1e-5;   ///< unused
    int max_iterations = 500;         ///< energy evaluations
    int max_interaction_order = 4;

    // Cell optimization
    bool optimize_cell = false;
    bool compute_elastic_tensor = true;
    double external_pressure_gpa = 0.0;

    // Ewald
    bool use_ewald = true;

    // Trajectory
    bool write_trajectory = false;
};

CLI::App *add_ropt_subcommand(CLI::App &app);
void run_ropt_subcommand(const RoptSettings &settings);

} // namespace occ::main
