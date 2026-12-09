#include <CLI/App.hpp>
#include <memory>
#include <occ/driver/cg_runner.h>
#include <occ/main/occ_cg.h>
#include <occ/mults/dma_cg.h>
#include <occ/solvent/solvation_correction.h>

namespace occ::main {

CLI::App *add_cg_subcommand(CLI::App &app) {
  CLI::App *cg =
      app.add_subcommand("cg", "compute crystal growth free energies");
  auto config = std::make_shared<occ::driver::CGConfig>();
  cg->add_option("input", config->lattice_settings.crystal_filename,
                 "input CIF");
  cg->add_option("-r,--radius", config->lattice_settings.max_radius,
                 "maximum radius (Angstroms) for neighbours");
  cg->add_option("-m,--model", config->lattice_settings.model_name,
                 "energy model for pair interactions:\n"
                 "  ce-b3lyp (default), ce-hf, ce-1p, ce-2p, ce-5p  "
                 "CrystalExplorer DFT models\n"
                 "  gfn2 (also gfn2-xtb, xtb)                       "
                 "tight-binding via the in-tree xtb backend\n"
                 "  williams, dma                                   "
                 "DMA multipoles + element-based exp-6 (Williams-DE)\n"
                 "  fit, w99                                        "
                 "DMA multipoles + typed exp-6 (FIT / Williams-99)");
  cg->add_option(
      "--dma-model", config->dma_reference.model,
      "DMA reference model implying method+basis (default ce-b3lyp); "
      "only used by the dma/williams models");
  cg->add_option(
      "--dma-method", config->dma_reference.method,
      "override the DMA reference QM method (default: from --dma-model)");
  cg->add_option(
      "--dma-basis", config->dma_reference.basis,
      "override the DMA reference basis set (default: from --dma-model)");
  cg->add_option(
      "--convergence-threshold,--convergence_threshold",
      config->lattice_settings.energy_tolerance,
      "energy convergence threshold (kJ/mol) for direct space summation");
  cg->add_option("-c,--cg-radius", config->cg_radius,
                 "maximum radius (Angstroms) for nearest neighbours in CG "
                 "file (must be <= radius)");
  cg->add_option("-s,--solvent", config->solvent,
                 "solvent name, or a mixture as name:fraction,name:fraction "
                 "(mixtures require --solvation-model cosmo-rs)");
  cg->add_option("--solvation-model", config->solvation_model,
                 "solvation model: smd (default), cosmo-rs, none");
  cg->add_option("--temperature", config->temperature,
                 "temperature in K for the free-energy summary, and for "
                 "cosmo-rs (SMD is parametrised at 298 K and has no "
                 "temperature dependence)");
  cg->add_option("--solvent-probe", config->solvent_probe_radius,
                 "solvent probe radius (Angstrom) for the conductor cavity "
                 "(cosmo-rs only; SMD builds its own cavity)");
  cg->add_flag("--solvation-descriptors", config->print_solvation_descriptors,
               "print a per-contact table of solvation descriptors; which "
               "ones are available depends on the solvation model");
  cg->add_option("--charges", config->charge_string, "system net charge");
  cg->add_option("-w,--wavefunction-choice", config->wavefunction_choice,
                 "wavefunctions used for pair interactions: gas or solvated "
                 "(cosmo-rs supports gas only)")
      ->check(CLI::IsMember({"gas", "solvated"}));
  cg->add_flag("--write-kmcpp", config->write_kmcpp_file,
               "write out an input file for kmcpp program");
  cg->add_flag("--xtb", config->use_xtb, "use xtb for interaction energies");
  cg->add_flag("--dry-run", config->dry_run,
               "don't calculate any interaction energies, but calculate a net "
               "and structure file");
  cg->add_flag("-d,--dump", config->write_dump_files, "Write dump files");
  cg->add_flag("--no-cache", config->no_cache,
               "don't write or reuse cached wavefunctions, monomer energies, "
               "solvation surfaces or pair energies; results files are still "
               "written");
  cg->add_flag("--atomic", config->crystal_is_atomic,
               "Crystal is atomic (i.e. no bonds)");
  cg->add_flag(
      "--asymmetric-solvent-contribution,--asymmetric_solvent_contribution",
      config->asymmetric_solvent_contribution,
      "Crystal growth interactions will not have permutational symmetry (i.e. "
      "A->B != B->A) (default: false)");
  cg->add_flag(
      "--gamma-point-molecules,--gamma_point_molecules",
      config->gamma_point_molecules,
      "Enforce that the resulting unit cell molecules (e.g. in the net file) "
      "must have geometric centroids in the range [0,1) (default: true)");
  cg->add_option("--surface-energies", config->max_facets,
                 "Number of surfaces to compute energies for, writing .gmf "
                 "morphology files. Deprecated: a count can split a Friedel "
                 "pair and skew the Wulff construction; use --surface-d-min");
  cg->add_option("--surface-d-min", config->min_interplanar_spacing,
                 "Calculate surface energies for every face with interplanar "
                 "spacing >= this (Angstrom), and write .gmf morphology "
                 "files. Preferred over --surface-energies");
  cg->add_flag("--morphology", config->compute_morphology,
               "Compute particle size/shape-dependent (surface/edge/corner) "
               "energies; implies --surface-energies");
  cg->add_option("--morphology-sizes", config->morphology_sizes,
                 "particle sizes in molecules for --morphology, comma "
                 "separated (default 1000,2000,4000,8000,16000,32000)")
      ->delimiter(',');
  cg->add_flag("--morphology-bonds", config->morphology_emit_bonds,
               "write the stamped neighbour bonds the particle decomposition "
               "uses into the results file");
  cg->add_option("--morphology-shape", config->morphology_shape,
                 "file of 'h k l distance' lines, one face per form, giving a "
                 "particle shape to use instead of the Wulff shape for "
                 "--morphology. A line 'shape <name>' starts another habit, so "
                 "one file can hold a whole scan: the pair energies and surface "
                 "enumeration are then done once and each extra habit costs "
                 "only its own shape. Results go to 'morphologies' in the JSON "
                 "when there is more than one");
  cg->add_flag("--list-available-solvents", config->list_solvents,
               "List available solvents and exit");
  cg->fallthrough();
  cg->callback([config]() { run_cg_subcommand(*config); });
  return cg;
}

void run_cg_subcommand(occ::driver::CGConfig const &config) {
  if (config.list_solvents) {
    occ::solvent::list_available_solvents();
    return;
  }
  if (config.lattice_settings.crystal_filename.empty())
    throw std::runtime_error("occ cg needs an input CIF");
  (void)occ::mults::run_crystal_growth(config);
}

} // namespace occ::main
