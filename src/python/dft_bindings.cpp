#include "dft_bindings.h"
#include <fmt/core.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <occ/dft/dft.h>
#include <occ/qm/scf.h>
#include <occ/qm/hessians.h>
#include <occ/qm/gradients.h>
#include <occ/qm/external_potential.h>
#include <occ/xdm/xdm.h>

using namespace nb::literals;
using occ::dft::DFT;
using occ::numint::GridSettings;
using occ::gto::AOBasis;
using occ::qm::MolecularOrbitals;
using occ::qm::SCF;
using occ::qm::SpinorbitalKind;

constexpr auto R = occ::qm::SpinorbitalKind::Restricted;
constexpr auto U = occ::qm::SpinorbitalKind::Unrestricted;

nb::module_ register_dft_bindings(nb::module_ &m) {

  nb::class_<GridSettings>(m, "GridSettings")
      .def(nb::init<>())
      .def_rw("max_angular_points", &GridSettings::max_angular_points)
      .def_rw("min_angular_points", &GridSettings::min_angular_points)
      .def_rw("radial_points", &GridSettings::radial_points)
      .def_rw("radial_precision", &GridSettings::radial_precision)
      .def("__repr__", [](const GridSettings &settings) {
        return fmt::format("<GridSettings ang=({},{}) radial={}, prec={:.2g}>",
                           settings.min_angular_points,
                           settings.max_angular_points, settings.radial_points,
                           settings.radial_precision);
      });

  using KS = SCF<DFT>;

  nb::class_<KS>(m, "KS")
      // SCF<T> stores a reference to the procedure: keep the DFT object
      // alive as long as the SCF wrapper exists.
      .def(nb::init<DFT &>(), nb::keep_alive<1, 2>())
      .def(nb::init<DFT &, SpinorbitalKind>(), nb::keep_alive<1, 2>())
      .def_rw("convergence_settings", &KS::convergence_settings)
      .def("set_charge_multiplicity", &KS::set_charge_multiplicity)
      .def("set_initial_guess", &KS::set_initial_guess_from_wfn)
      .def("set_external_potential",
           [](KS &scf, const occ::Mat &V_ext, double nuclear_energy,
              std::string_view label) {
             scf.set_external_potential(V_ext, nuclear_energy, label);
           },
           "V_ext"_a, "nuclear_energy"_a, "label"_a,
           "Generic external-potential entry point — provide V_ext "
           "(nbf×nbf), nuclear–external energy, and an energy-key label.")
      .def("set_external_potential",
           [](KS &scf, const occ::qm::PointChargePotential &pot) {
             scf.set_external_potential(pot);
           },
           "potential"_a,
           "Route a `PointChargePotential` engine into SCF.")
      .def("set_external_potential",
           [](KS &scf, const occ::qm::WolfPointChargePotential &pot) {
             scf.set_external_potential(pot);
           },
           "potential"_a,
           "Route a `WolfPointChargePotential` engine into SCF.")
      .def("scf_kind", &KS::scf_kind)
      .def("run", &KS::compute_scf_energy)
      .def("compute_scf_energy", &KS::compute_scf_energy)
      .def("wavefunction", &KS::wavefunction)
      .def("__repr__", [](const KS &ks) {
        return fmt::format("<SCF(KS) ({}, {} atoms)>",
                           ks.m_procedure.aobasis().name(),
                           ks.m_procedure.atoms().size());
      });

  nb::class_<DFT>(m, "DFT")
      .def(nb::init<const std::string &, const AOBasis &>())
      .def(nb::init<const std::string &, const AOBasis &,
                    const GridSettings &>())
      .def("nuclear_attraction_matrix", &DFT::compute_nuclear_attraction_matrix)
      .def("kinetic_matrix", &DFT::compute_kinetic_matrix)
      .def("set_density_fitting_basis", &DFT::set_density_fitting_basis,
           "basis"_a, "auto_aux_threshold"_a = 1e-4)
      .def("set_density_fitting_policy", &DFT::set_density_fitting_policy,
           "policy"_a,
           "Direct recomputes the 3-centre integrals each iteration; Stored "
           "keeps them, packed over the screened shell pairs; Choose stores "
           "what fits the memory limit")
      .def("set_density_fitting_memory_limit",
           &DFT::set_density_fitting_memory_limit, "bytes"_a,
           "Bytes the stored 3-centre integrals may take under Choose")
      .def("overlap_matrix", &DFT::compute_overlap_matrix)
      .def("nuclear_repulsion", &DFT::nuclear_repulsion_energy)
      .def("set_precision", &DFT::set_precision)
      .def("set_method", &DFT::set_method)
      .def("fock_matrix",
           [](DFT &dft, const MolecularOrbitals &mo) {
             return dft.compute_fock(mo);
           })
      .def(
          "scf",
          [](DFT &dft, SpinorbitalKind kind = SpinorbitalKind::Restricted) {
            return KS(dft, kind);
          },
          "unrestricted"_a = SpinorbitalKind::Restricted,
          // The returned SCF holds a reference to this DFT; without this,
          // `DFT("b3lyp", basis).scf()` dangles and segfaults later.
          nb::keep_alive<0, 1>())
      .def("compute_gradient",
           [](DFT &dft, const MolecularOrbitals &mo) {
             occ::qm::GradientEvaluator<DFT> grad(dft);
             return grad(mo);
           }, "mo"_a, "Compute atomic gradients for the given molecular orbitals")
      .def("hessian_evaluator",
           [](DFT &dft) {
             return occ::qm::HessianEvaluator<DFT>(dft);
           }, "Create a Hessian evaluator for this DFT object",
           nb::keep_alive<0, 1>())
      .def("__repr__", [](const DFT &dft) {
        return fmt::format("<DFT {} ({}, {} atoms)>", dft.method_string(),
                           dft.aobasis().name(), dft.atoms().size());
      });

  // Hessian evaluator for DFT
  nb::class_<occ::qm::HessianEvaluator<DFT>>(m, "HessianEvaluatorDFT")
      .def(nb::init<DFT &>(), "dft"_a)
      .def("set_method", &occ::qm::HessianEvaluator<DFT>::set_method, "method"_a)
      .def("set_step_size", &occ::qm::HessianEvaluator<DFT>::set_step_size, "h"_a,
           "Set finite differences step size in Bohr")
      .def("set_use_acoustic_sum_rule", &occ::qm::HessianEvaluator<DFT>::set_use_acoustic_sum_rule, "use"_a,
           "Enable/disable acoustic sum rule optimization")
      .def("step_size", &occ::qm::HessianEvaluator<DFT>::step_size,
           "Get current step size")
      .def("use_acoustic_sum_rule", &occ::qm::HessianEvaluator<DFT>::use_acoustic_sum_rule,
           "Check if acoustic sum rule is enabled")
      .def("nuclear_repulsion", &occ::qm::HessianEvaluator<DFT>::nuclear_repulsion,
           "Compute nuclear repulsion Hessian")
      .def("__call__", &occ::qm::HessianEvaluator<DFT>::operator(), "mo"_a,
           "Compute the full molecular Hessian")
      .def("__repr__", [](const occ::qm::HessianEvaluator<DFT> &hess) {
        return fmt::format("<HessianEvaluatorDFT step_size={:.4f} acoustic_sum_rule={}>",
                           hess.step_size(), hess.use_acoustic_sum_rule());
      });

  // External-potential strategies (point-charge / Wolf-sum) are bound in
  // qm_bindings.cpp. Hand them to `KS.set_external_potential(potential)` to
  // route into DFT SCF.

  // XDM - Exchange-hole dipole moment dispersion
  nb::class_<occ::xdm::XDM::Parameters>(m, "XDMParameters")
      .def(nb::init<>())
      .def_rw("a1", &occ::xdm::XDM::Parameters::a1,
              "XDM damping parameter a1")
      .def_rw("a2", &occ::xdm::XDM::Parameters::a2,
              "XDM damping parameter a2 (Angstroms)")
      .def("__repr__", [](const occ::xdm::XDM::Parameters &p) {
        return fmt::format("<XDMParameters a1={:.4f} a2={:.4f}>", p.a1, p.a2);
      });

  nb::class_<occ::xdm::XDM>(m, "XDM")
      .def(nb::init<const occ::gto::AOBasis &, int,
                    const occ::xdm::XDM::Parameters &>(),
           "basis"_a, "charge"_a = 0, "params"_a = occ::xdm::XDM::Parameters{},
           "Create XDM dispersion calculator")
      .def("energy", &occ::xdm::XDM::energy, "mo"_a,
           "Compute XDM dispersion energy for given molecular orbitals")
      .def("forces", &occ::xdm::XDM::forces, "mo"_a,
           "Compute XDM dispersion forces")
      .def("moments", &occ::xdm::XDM::moments,
           "Get atomic moments (M2 values)")
      .def("moment_tensors", &occ::xdm::XDM::moment_tensors,
           "Anisotropic <M1^2> exchange-hole dipole tensors, (6, n_atoms) as "
           "xx, yy, zz, xy, xz, yz; trace = moments()[0]")
      .def("volume_tensors", &occ::xdm::XDM::volume_tensors,
           "Hirshfeld r^3 volume tensors, (6, n_atoms) as xx, yy, zz, xy, xz, "
           "yz; trace = atom_volume()")
      .def("hirshfeld_charges", &occ::xdm::XDM::hirshfeld_charges,
           "Get Hirshfeld partial charges")
      .def("atom_volume", &occ::xdm::XDM::atom_volume,
           "Get atomic volumes")
      .def("free_atom_volume", &occ::xdm::XDM::free_atom_volume,
           "Get free atom volumes")
      .def("polarizabilities", &occ::xdm::XDM::polarizabilities,
           "Get atomic polarizabilities")
      .def("set_proatom_densities",
           [](occ::xdm::XDM &x, const occ::Vec &radii,
              const std::vector<occ::Vec> &densities) {
             x.set_proatom_densities({radii, densities});
           },
           "radii"_a, "densities"_a,
           "Partition the density with these pro-atoms instead of the Thakkar "
           "free atoms (e.g. StockholderAtoms.proatom_radii / "
           "proatom_densities). Must be called before energy(). Free-atom "
           "reference volumes are unaffected -- they stay Thakkar by "
           "definition.")
      .def("parameters", &occ::xdm::XDM::parameters,
           "Get XDM parameters")
      .def("__repr__", [](const occ::xdm::XDM &xdm) {
        const auto &p = xdm.parameters();
        return fmt::format("<XDM a1={:.4f} a2={:.4f}>", p.a1, p.a2);
      });

  return m;
}
