#pragma once
#include <occ/mults/rigid_molecule.h>
#include <occ/mults/short_range.h>
#include <occ/mults/force_field_params.h>
#include <occ/crystal/crystal.h>
#include <occ/crystal/unitcell.h>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace occ::io {
struct StructureInput;
}

namespace occ::mults {

class MultipoleSource;

/// Complete specification of a crystal energy calculation.
///
/// This is the single entry point for setting up CrystalEnergy.
/// All molecule data is explicit — no Crystal molecule assembly needed.
struct CrystalEnergySetup {
    crystal::UnitCell unit_cell;
    std::vector<RigidMolecule> molecules; ///< all UC molecules

    /// Original crystal (space group + asymmetric unit) when available; used by
    /// CrystalCalculator for the space group of a relaxation. Unset -> P1 assumed.
    std::optional<crystal::Crystal> reference_crystal;

    // Short-range parameters (kJ/mol, Angstrom)
    // Element-based: key = (Z1, Z2) with Z1 <= Z2
    std::map<std::pair<int, int>, BuckinghamParams> buckingham_params;
    // Type-based: key = (type1, type2) — used when sites have short_range_type > 0
    std::map<std::pair<int, int>, BuckinghamParams> typed_buckingham;
    // Type code labels (for logging)
    std::map<int, std::string> type_labels;

    // Anisotropic repulsion (optional)
    std::map<std::pair<int, int>, AnisotropicRepulsionParams> aniso_params;

    // Force field type
    ForceFieldType force_field = ForceFieldType::BuckinghamDE;

    // Settings
    double cutoff_radius = 15.0;
    bool use_ewald = true;
    double ewald_accuracy = 1e-8;
    double ewald_eta = 0.0;  ///< 0 = auto
    int ewald_kmax = 0;      ///< 0 = auto
    int max_interaction_order = 4;

    /// Smooth molecule-pair switch (Angstrom) and neighbour-list skin; see
    /// CrystalEnergy::set_pair_switch. 0: DMACRYS's hard cutoffs.
    double pair_switch_width = 0.0;
    double neighbor_skin = 0.0;

    // Optional tapering
    double taper_on = 0.0;
    double taper_off = 0.0;
    int taper_order = 3;
};

/// Build CrystalEnergySetup from a StructureInput (explicit rigid bodies).
/// No Crystal object needed — orientations are taken directly from the JSON.
CrystalEnergySetup
from_structure_input(const occ::io::StructureInput &si);

/// Build CrystalEnergySetup from a Crystal + MultipleSources.
/// Uses Crystal's unit_cell_molecules() to extract orientations.
CrystalEnergySetup
from_crystal_and_multipoles(const occ::crystal::Crystal &crystal,
                            const std::vector<MultipoleSource> &multipoles);

/// Configuration for multipole computation from a crystal structure.
struct MultipoleConfig {
    /// Wavefunction level as a CE energy model name (ce-b3lyp, ce-hf, ...),
    /// which fixes the basis too; as `occ elat -m dma --level`
    std::string method = "ce-b3lyp";
    std::string basis_set = "6-31G(d,p)"; ///< unused: the level fixes it
    std::string basename = "mol";          ///< Basename for cache files
    int max_rank = 4;                      ///< Maximum multipole rank
};

/// Build CrystalEnergySetup from a Crystal by computing DMA multipoles.
/// Full pipeline: Crystal → SCF → DMA → Williams typing → setup.
CrystalEnergySetup
from_crystal(occ::crystal::Crystal &crystal,
             const MultipoleConfig &config = {});

/// Convert a CrystalEnergySetup to a StructureInput for serialization.
/// Uses the current molecule placements (COM, angle_axis, parity).
occ::io::StructureInput
to_structure_input(const CrystalEnergySetup &setup,
                   const std::string &title = "");

} // namespace occ::mults
