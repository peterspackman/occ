#include "dma_bindings.h"
#include <fmt/core.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <occ/core/atom.h>
#include <occ/core/units.h>
#include <occ/dma/dma.h>
#include <occ/dma/linear_multipole_calculator.h>
#include <occ/dma/linear_multipole_shifter.h>
#include <occ/dma/mult.h>
#include <occ/dma/multipole_calculator.h>
#include <occ/dma/spherical_atom.h>
#include <occ/dma/stockholder.h>
#include <occ/driver/dma_driver.h>
#include <occ/driver/population.h>
#include <occ/qm/wavefunction.h>

using namespace nb::literals;
using occ::Mat;
using occ::Mat3N;
using occ::Vec;
using occ::Vec3;
using namespace occ::dma;

nb::module_ register_dma_bindings(nb::module_ &m) {

  nb::class_<Mult>(m, "Mult")
      .def(nb::init<int>(), "max_rank"_a)
      .def(nb::init<>())
      .def_rw("max_rank", &Mult::max_rank, "maximum rank of multipole moments")
      .def_rw("q", &Mult::q, "multipole moment coefficients")
      .def("num_components", &Mult::num_components,
           "total number of multipole components")
      .def("to_string", &Mult::to_string, "lm"_a,
           "string representation of specific multipole component")
      // New accessor methods for any multipole component
      .def("get_multipole", 
           nb::overload_cast<int, int>(&Mult::get_multipole, nb::const_),
           "l"_a, "m"_a,
           "Get multipole component by quantum numbers (l, m)")
      .def("get_component", 
           nb::overload_cast<const std::string&>(&Mult::get_component, nb::const_),
           "name"_a,
           "Get multipole component by string name (e.g., 'Q21c', 'Q30')")
      .def_static("component_name_to_lm", &Mult::component_name_to_lm,
                  "name"_a,
                  "Convert component name to (l, m) quantum numbers")
      .def("__repr__", [](const Mult &mult) {
        return fmt::format("<Mult max_rank={} components={}>", mult.max_rank,
                           mult.num_components());
      });

  nb::class_<DMASettings>(m, "DMASettings")
      .def(nb::init<>())
      .def_rw("max_rank", &DMASettings::max_rank, "maximum multipole rank")
      .def_rw("big_exponent", &DMASettings::big_exponent,
              "large exponent threshold for analytical integration")
      .def_rw("include_nuclei", &DMASettings::include_nuclei,
              "include nuclear contributions to multipoles")
      .def("__repr__", [](const DMASettings &settings) {
        return fmt::format("<DMASettings max_rank={} big_exponent={:.2f} "
                           "include_nuclei={}>",
                           settings.max_rank, settings.big_exponent,
                           settings.include_nuclei ? "true" : "false");
      });

  nb::class_<DMAResult>(m, "DMAResult")
      .def(nb::init<>())
      .def_rw("max_rank", &DMAResult::max_rank, "maximum multipole rank")
      .def_rw("multipoles", &DMAResult::multipoles,
              "multipole moments for each site")
      .def("__repr__", [](const DMAResult &result) {
        return fmt::format("<DMAResult max_rank={} num_sites={}>",
                           result.max_rank, result.multipoles.size());
      });

  nb::class_<DMASites>(m, "DMASites")
      .def(nb::init<>())
      .def("size", &DMASites::size, "number of sites")
      .def("num_atoms", &DMASites::num_atoms, "number of atoms")
      .def_rw("atoms", &DMASites::atoms, "atom information")
      .def_rw("name", &DMASites::name, "site names")
      .def_rw("positions", &DMASites::positions, "site positions")
      .def_rw("atom_indices", &DMASites::atom_indices, "atom indices for sites")
      .def_rw("radii", &DMASites::radii, "site radii")
      .def_rw("limits", &DMASites::limits, "multipole rank limits per site")
      .def("__repr__", [](const DMASites &sites) {
        return fmt::format("<DMASites num_sites={} num_atoms={}>", sites.size(),
                           sites.num_atoms());
      });

  nb::class_<DMACalculator>(m, "DMACalculator")
      .def(nb::init<const occ::qm::Wavefunction &>(), "wavefunction"_a)
      .def("update_settings", &DMACalculator::update_settings, "settings"_a,
           "update DMA calculation settings")
      .def("settings", &DMACalculator::settings, "get current settings")
      .def("set_radius_for_element", &DMACalculator::set_radius_for_element,
           "atomic_number"_a, "radius_angs"_a,
           "set site radius for specific element")
      .def("set_limit_for_element", &DMACalculator::set_limit_for_element,
           "atomic_number"_a, "limit"_a,
           "set multipole rank limit for specific element")
      .def("sites", &DMACalculator::sites, "get DMA sites information")
      .def("compute_multipoles", &DMACalculator::compute_multipoles,
           "compute distributed multipole moments")
      .def("compute_total_multipoles", &DMACalculator::compute_total_multipoles,
           "result"_a, "compute total multipole moments from DMA result")
      .def("__repr__", [](const DMACalculator &calc) {
        const auto &sites = calc.sites();
        return fmt::format("<DMACalculator num_sites={} max_rank={}>",
                           sites.size(), calc.settings().max_rank);
      });

  nb::class_<LinearDMASettings>(m, "LinearDMASettings")
      .def(nb::init<>())
      .def_rw("max_rank", &LinearDMASettings::max_rank,
              "maximum multipole rank")
      .def_rw("include_nuclei", &LinearDMASettings::include_nuclei,
              "include nuclear contributions")
      .def_rw("use_slices", &LinearDMASettings::use_slices,
              "use slice-based integration")
      .def_rw("tolerance", &LinearDMASettings::tolerance,
              "numerical significance threshold")
      .def_rw("default_radius", &LinearDMASettings::default_radius,
              "default site radius in Angstrom")
      .def_rw("hydrogen_radius", &LinearDMASettings::hydrogen_radius,
              "hydrogen site radius in Angstrom")
      .def("__repr__", [](const LinearDMASettings &settings) {
        return fmt::format("<LinearDMASettings max_rank={} tolerance={:.2e} "
                           "use_slices={}>",
                           settings.max_rank, settings.tolerance,
                           settings.use_slices ? "true" : "false");
      });

  nb::class_<LinearMultipoleCalculator>(m, "LinearMultipoleCalculator")
      .def(nb::init<const occ::qm::Wavefunction &, const LinearDMASettings &>(),
           "wavefunction"_a, "settings"_a = LinearDMASettings{})
      .def("calculate", &LinearMultipoleCalculator::calculate,
           "calculate multipole moments for linear molecule")
      .def("__repr__", [](const LinearMultipoleCalculator &calc) {
        return fmt::format("<LinearMultipoleCalculator>");
      });

  // DMA Driver bindings
  nb::class_<occ::driver::DMAConfig>(m, "DMAConfig")
      .def(nb::init<>())
      .def_rw("wavefunction_filename", &occ::driver::DMAConfig::wavefunction_filename,
              "path to wavefunction file")
      .def_rw("punch_filename", &occ::driver::DMAConfig::punch_filename,
              "path to punch file output (default: dma.punch)")
      .def_rw("json_filename", &occ::driver::DMAConfig::json_filename,
              "path to structured JSON output; empty disables it")
      .def_rw("settings", &occ::driver::DMAConfig::settings,
              "DMA calculation settings")
      .def_rw("atom_radii", &occ::driver::DMAConfig::atom_radii,
              "atom-specific radii (element symbol -> radius in Angstrom)")
      .def_rw("atom_limits", &occ::driver::DMAConfig::atom_limits,
              "atom-specific max ranks (element symbol -> max rank), "
              "clamped to settings.max_rank")
      .def_rw("wfn_rotation", &occ::driver::DMAConfig::wfn_rotation,
              "rotation applied to the wavefunction before analysis")
      .def_rw("wfn_translation", &occ::driver::DMAConfig::wfn_translation,
              "translation in Angstrom applied after wfn_rotation")
      .def_rw("axis_method", &occ::driver::DMAConfig::axis_method,
              "molecular axis method: none, nc, pca or moi")
      .def_rw("axis_atoms", &occ::driver::DMAConfig::axis_atoms,
              "atom indices (0-based) defining the nc axis frame")
      .def_rw("oriented_xyz_filename",
              &occ::driver::DMAConfig::oriented_xyz_filename,
              "path to write the analysed geometry to")
      .def_rw("axis_filename", &occ::driver::DMAConfig::axis_filename,
              "path to write a neighcrys-compatible axis file to")
      .def_rw("csp_input_filename", &occ::driver::DMAConfig::csp_input_filename,
              "path to write force-field JSON for CSP programs to")
      .def_rw("csp_force_field", &occ::driver::DMAConfig::csp_force_field,
              "short-range parameter set for csp_input_filename "
              "(w99, fit, williams-de, none)")
      .def_rw("write_punch", &occ::driver::DMAConfig::write_punch,
              "whether to write punch file (default: True)")
      .def_rw("charge_schemes", &occ::driver::DMAConfig::charge_schemes,
              "partial charge schemes to compute (see partial_charge_schemes)")
      .def_rw("bond_orders", &occ::driver::DMAConfig::bond_orders,
              "whether to compute Mayer bond orders")
      .def("__repr__", [](const occ::driver::DMAConfig &config) {
        return fmt::format("<DMAConfig wavefunction='{}' punch='{}' write_punch={}>",
                           config.wavefunction_filename, config.punch_filename,
                           config.write_punch ? "True" : "False");
      });

  nb::class_<occ::driver::DMADriver::DMAOutput>(m, "DMAOutput")
      .def_rw("result", &occ::driver::DMADriver::DMAOutput::result,
              "DMA calculation result")
      .def_rw("sites", &occ::driver::DMADriver::DMAOutput::sites,
              "DMA sites information")
      .def_rw("total", &occ::driver::DMADriver::DMAOutput::total,
              "total multipoles about the origin of the analysis frame")
      .def_rw("rotation", &occ::driver::DMADriver::DMAOutput::rotation,
              "rotation taking the input frame to the analysis frame")
      .def_rw("translation", &occ::driver::DMADriver::DMAOutput::translation,
              "translation in Bohr, applied after the rotation")
      .def_rw("axis_method", &occ::driver::DMADriver::DMAOutput::axis_method,
              "axis method that actually ran (not always the one requested)")
      .def_rw("axis_atoms", &occ::driver::DMADriver::DMAOutput::axis_atoms,
              "atom indices that defined the axis frame")
      .def_rw("charges", &occ::driver::DMADriver::DMAOutput::charges,
              "partial charges (e) per scheme, in wavefunction atom order")
      .def_rw("bond_orders", &occ::driver::DMADriver::DMAOutput::bond_orders,
              "Mayer bond orders (empty unless requested)")
      .def("__repr__", [](const occ::driver::DMADriver::DMAOutput &output) {
        return fmt::format("<DMAOutput num_sites={} max_rank={}>",
                           output.sites.size(), output.result.max_rank);
      });

  nb::class_<occ::driver::DMADriver>(m, "DMADriver")
      .def(nb::init<>())
      .def(nb::init<const occ::driver::DMAConfig &>(), "config"_a)
      .def("set_config", &occ::driver::DMADriver::set_config, "config"_a,
           "set DMA configuration")
      .def("config", &occ::driver::DMADriver::config, "get current configuration")
      .def("run", nb::overload_cast<>(&occ::driver::DMADriver::run),
           "run DMA calculation loading wavefunction from file")
      .def("run", nb::overload_cast<const occ::qm::Wavefunction &>(&occ::driver::DMADriver::run),
           "wavefunction"_a, "run DMA calculation with provided wavefunction")
      .def_static("generate_punch_file", &occ::driver::DMADriver::generate_punch_file,
                  "result"_a, "sites"_a, "generate punch file content as string")
      .def_static("write_punch_file", &occ::driver::DMADriver::write_punch_file,
                  "filename"_a, "result"_a, "sites"_a, "write punch file to disk")
      .def_static("generate_json", &occ::driver::DMADriver::generate_json,
                  "config"_a, "output"_a,
                  "structured results as JSON text")
      .def_static("write_json", &occ::driver::DMADriver::write_json,
                  "filename"_a, "config"_a, "output"_a,
                  "write structured results as JSON to disk")
      .def("__repr__", [](const occ::driver::DMADriver &driver) {
        return fmt::format("<DMADriver>");
      });

  m.def("partial_charge_schemes", &occ::driver::partial_charge_schemes,
        "names accepted by partial_charges");
  m.def("partial_charges", &occ::driver::partial_charges, "wavefunction"_a,
        "scheme"_a,
        "partial atomic charges (e): mulliken, lowdin, chelpg, hirshfeld, "
        "eeq or xtb");

  // Convenience function for punch file generation
  m.def("generate_punch_file", &occ::driver::DMADriver::generate_punch_file,
        "result"_a, "sites"_a,
        "Generate GDMA-compatible punch file content from DMA results");

  m.def("write_punch_file", &occ::driver::DMADriver::write_punch_file,
        "filename"_a, "result"_a, "sites"_a,
        "Write GDMA-compatible punch file from DMA results");

  // stockholder partitioning (Hirshfeld, ISA) into spherical atoms
  nb::class_<SphericalAtom>(m, "SphericalAtom",
                            "Spherical atomic charge distribution: point "
                            "nucleus + radial electron density.")
      .def(nb::init<>())
      .def_static("thakkar", &SphericalAtom::thakkar, "atomic_number"_a,
                  "Free (neutral) Thakkar atom.")
      .def("rho", &SphericalAtom::rho, "r"_a)
      .def("enclosed_electrons", &SphericalAtom::enclosed_electrons, "r"_a)
      .def("effective_charge", &SphericalAtom::effective_charge, "r"_a,
           "Q_eff(r) = Z - N(r), i.e. r^2 * E_field(r) by Gauss's law.")
      .def("potential", &SphericalAtom::potential, "r"_a)
      .def("g_kernel", &SphericalAtom::g_kernel, "r"_a)
      .def_prop_ro("net_charge", &SphericalAtom::net_charge)
      .def_prop_ro("num_electrons", &SphericalAtom::num_electrons)
      .def_prop_ro("nuclear_charge", &SphericalAtom::nuclear_charge,
                   "Screened nuclear charge (Z - ECP core), NOT an element "
                   "number: iodine with def2-ECP reports 25.");

  m.def("spherical_pair_energy", &spherical_pair_energy, "a"_a, "b"_a, "R"_a,
        "Exact Coulomb interaction of two spherical atoms at separation R "
        "(bohr). Penetration exact; tends to q_a q_b / R at long range.");

  nb::enum_<StockholderPartition>(m, "StockholderPartition",
                                  "Stockholder partition for the atomic "
                                  "densities.")
      .value("Hirshfeld", StockholderPartition::Hirshfeld,
             "Thakkar free-atom weights, applied once.")
      .value("ISA", StockholderPartition::ISA,
             "Iterated Stockholder Atoms: weights iterated until each equals "
             "its own atom's spherical average. Minimises the aspherical "
             "remainder, which is the only part of E_ES this model "
             "approximates.");

  nb::class_<StockholderSettings>(m, "StockholderSettings")
      .def(nb::init<>())
      .def_rw("num_radial_sample", &StockholderSettings::num_radial_sample)
      .def_rw("r_min", &StockholderSettings::r_min)
      .def_rw("r_max", &StockholderSettings::r_max)
      .def_rw("lebedev_points", &StockholderSettings::lebedev_points)
      .def_rw("num_radial_fine", &StockholderSettings::num_radial_fine)
      .def_rw("r_max_fine", &StockholderSettings::r_max_fine)
      .def_rw("max_rank", &StockholderSettings::max_rank)
      .def_rw("partition", &StockholderSettings::partition)
      .def_rw("isa_max_iterations", &StockholderSettings::isa_max_iterations)
      .def_rw("isa_charge_tolerance", &StockholderSettings::isa_charge_tolerance)
      .def_rw("shape_isovalue", &StockholderSettings::shape_isovalue)
      .def_rw("screening_threshold", &StockholderSettings::screening_threshold)
      .def_rw("proatom_screening_threshold",
              &StockholderSettings::proatom_screening_threshold);

  nb::class_<StockholderAtoms>(m, "StockholderAtoms",
                             "A molecule's stockholder atoms: spherically-"
                             "averaged atomic densities + aspherical multipoles.")
      .def_ro("atomic_numbers", &StockholderAtoms::atomic_numbers)
      .def_rw("positions", &StockholderAtoms::positions,
              "Atom positions (3, n) in bohr. Writable so a cached monomer can "
              "be translated in place, keeping it consistent with the "
              "wavefunction it was built from.")
      .def_prop_ro("atoms",
                   [](const StockholderAtoms &h)
                       -> const std::vector<SphericalAtom> & {
                     return h.atoms.vec();
                   },
                   nb::rv_policy::reference_internal)
      .def_ro("multipoles", &StockholderAtoms::multipoles)
      .def_ro("charges", &StockholderAtoms::charges)
      .def_ro("nuclear_charges", &StockholderAtoms::nuclear_charges)
      .def_ro("channel_radii", &StockholderAtoms::channel_radii)
      .def_ro("shape_channels", &StockholderAtoms::shape_channels,
              "Per-atom angular channels of the total density in the monomer "
              "body frame, (9, n_radii): real spherical harmonics through l=2.")
      .def_ro("shape_shift", &StockholderAtoms::shape_shift,
              "Direction-dependent wall shift (25, n_atoms) in bohr, as real "
              "spherical harmonic coefficients through l=4 in the body frame. "
              "delta(Omega) = <sigma> - sigma(Omega) for the isodensity radius "
              "sigma; the l=0 coefficient is zero by construction.")
      .def_ro("proatom_radii", &StockholderAtoms::proatom_radii,
              "Radial grid (bohr) of the partition's pro-atom densities.")
      .def_prop_ro("proatom_densities",
                   [](const StockholderAtoms &h) {
                     return h.proatom_densities
                                ? *h.proatom_densities
                                : std::vector<occ::Vec>{};
                   },
                   "The partition's converged pro-atom densities (ISA weight "
                   "functions, or Thakkar free atoms for the Hirshfeld "
                   "partition). Pass to XDM.set_proatom_densities so the "
                   "dispersion is partitioned like the rest of the model.")
      .def_ro("isa_converged", &StockholderAtoms::isa_converged,
              "Did the ISA fixed point converge? True for Hirshfeld, which "
              "does not iterate. Check it: the C++ warning is below the "
              "default log level here.")
      .def_ro("isa_iterations", &StockholderAtoms::isa_iterations)
      .def_ro("isa_change", &StockholderAtoms::isa_change,
              "Largest atomic population change in the last Newton step (electrons).")
      .def_ro("rotation", &StockholderAtoms::rotation)
      .def("renormalize_charges", &StockholderAtoms::renormalize_charges,
           "target_charges"_a,
           "Pin each atom's net charge to target_charges (e.g. XDM Hirshfeld "
           "charges) by rescaling its spherical density; lets the build grid be "
           "coarse without a charge leak.");

  m.def("wall_shift",
        [](const StockholderAtoms &h, size_t a, const occ::Vec3 &u) {
          return wall_shift(h, a, u.normalized());
        },
        "atoms"_a, "atom"_a, "direction"_a,
        "Anisotropic wall shift (bohr) for one atom along a LAB-frame "
        "direction, normalised here. Positive means the wall is pushed out, "
        "i.e. that direction is flattened relative to the atom's mean.");

  m.def("build_stockholder_atoms", &build_stockholder_atoms, "wavefunction"_a,
        "settings"_a = StockholderSettings{},
        "Spherically average each Hirshfeld atom of a monomer wavefunction.");
  m.def("density_overlap", &density_overlap, "a"_a, "b"_a, "R"_a,
        "Density overlap int rho_a rho_b of two spherical atoms R bohr apart.");

  return m;
}
