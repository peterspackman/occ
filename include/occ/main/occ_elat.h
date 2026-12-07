#pragma once
#include <CLI/App.hpp>
#include <occ/interaction/lattice_convergence_settings.h>
#include <occ/main/crystal_relax.h>
#include <occ/main/occ_ropt.h>

namespace occ::main {

CLI::App *add_elat_subcommand(CLI::App &app);
void run_elat_subcommand(interaction::LatticeConvergenceSettings const &,
                         CrystalRelaxOptions const &relax = {},
                         DmaLatticeSettings const &dma = {});

} // namespace occ::main
