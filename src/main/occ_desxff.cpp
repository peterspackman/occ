#include <filesystem>
#include <optional>
#include <fmt/core.h>
#include <fmt/os.h>
#include <occ/core/log.h>
#include <occ/core/units.h>
#include <occ/crystal/crystal.h>
#include <occ/desxff/calculator.h>
#include <occ/desxff/crystal.h>
#include <occ/desxff/derive.h>
#include <occ/desxff/evaluator.h>
#include <occ/desxff/extxyz.h>
#include <occ/desxff/model.h>
#include <occ/driver/single_point.h>
#include <occ/io/cifparser.h>
#include <occ/io/cifwriter.h>
#include <occ/io/occ_input.h>
#include <occ/io/xyz.h>
#include <occ/main/crystal_relax.h>
#include <occ/main/occ_desxff.h>

namespace occ::main {

namespace dx = occ::desxff;

namespace {
// model0's monomer SCF: a 1e-8 commutator, where the ISA charges stop moving
// (urea's C moves by 1e-2 e between densities at the default 1e-5). With
// COSX exchange the commutator stalls between 1e-8 and 5e-8 (anthracene: the
// grid's noise), so the accelerated SCF stops at 1e-7.
constexpr double kModel0CommutatorThreshold = 1e-8;
constexpr double kModel0AcceleratedCommutatorThreshold = 1e-7;
constexpr double kModel0EnergyThreshold = 1e-10;

constexpr double kKjPerMol = occ::units::AU_TO_KJ_PER_MOL;
constexpr double kAngstromPerBohr = 1.0 / occ::units::ANGSTROM_TO_BOHR;

/// One structure to evaluate or relax, from an extended XYZ frame or from a
/// crystal (its unit cell, on the model's templates in occ's atom order).
struct Structure {
  std::string name;
  std::vector<dx::PlacedMolecule> molecules;
  std::optional<Mat3> lattice; ///< Bohr
  std::optional<double> reference; ///< an extended XYZ frame's energy=
  std::optional<occ::crystal::Crystal> crystal;
};

std::vector<Structure> read_structures(const dx::Model &model,
                                       const std::string &filename) {
  const std::filesystem::path path(filename);
  std::vector<Structure> out;
  if (path.extension() == ".cif") {
    occ::io::CifParser parser;
    auto crystal = parser.parse_crystal_from_file(filename);
    if (!crystal)
      throw std::runtime_error("could not read a crystal from " + filename);
    auto cell = dx::unit_cell(model, *crystal);
    out.push_back({path.stem().string(), std::move(cell.molecules),
                   cell.lattice, std::nullopt, std::move(*crystal)});
    return out;
  }
  for (const auto &frame : dx::read_extxyz(filename)) {
    Structure st;
    st.name = frame.info.count("name") ? frame.info.at("name") : "";
    st.molecules = dx::placed_molecules(model, frame);
    st.lattice = dx::cell(frame);
    if (frame.info.count("energy"))
      st.reference = std::stod(frame.info.at("energy"));
    out.push_back(std::move(st));
  }
  return out;
}

/// Per molecule, kJ/mol, by term.
void log_terms(const std::string &label, const dx::Terms &t, int z) {
  const double k = kKjPerMol / z;
  occ::log::info("");
  occ::log::info("{} per molecule ({} in the cell), kJ/mol", label, z);
  const std::pair<const char *, double> rows[] = {
      {"es", t.es}, {"ex", t.ex},     {"ds", t.ds},
      {"ind", t.ind}, {"datm", t.datm}, {"core", t.core}};
  for (const auto &[name, e] : rows)
    occ::log::info("  {:<8s} {:>12.3f}", name, e * k);
  occ::log::info("  {}", std::string(21, '-'));
  occ::log::info("  {:<8s} {:>12.3f}", "total", t.total() * k);
  occ::log::info("");
}

/// One relaxed structure as an extended XYZ frame (klasp's format).
std::string extxyz_frame(const dx::Model &model,
                         const std::vector<dx::PlacedMolecule> &molecules,
                         const Mat3 &lattice, double energy,
                         const std::string &name) {
  // extended XYZ files use klasp's Angstrom
  constexpr double bohr = 1.0 / dx::kExtxyzAngstromToBohr;
  int n = 0;
  for (const auto &m : molecules)
    n += m.positions.cols();
  const Mat3 L = lattice * bohr;
  std::string xyz = fmt::format(
      "{}\nLattice=\"{:.10f} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f} "
      "{:.10f} {:.10f}\" Properties=species:S:1:pos:R:3:molecule:I:1 "
      "name=\"{}\" energy={:.6f} pbc=\"T T T\"\n",
      n, L(0, 0), L(1, 0), L(2, 0), L(0, 1), L(1, 1), L(2, 1), L(0, 2),
      L(1, 2), L(2, 2), name, energy * kKjPerMol);
  for (size_t m = 0; m < molecules.size(); ++m) {
    const auto &pm = molecules[m];
    const auto &tmpl = model.molecules[pm.template_index];
    for (int a = 0; a < pm.positions.cols(); ++a) {
      const Vec3 p = pm.positions.col(a) * bohr;
      xyz += fmt::format("{} {:.10f} {:.10f} {:.10f} {}\n", tmpl.elements[a],
                         p.x(), p.y(), p.z(), m);
    }
  }
  return xyz;
}

} // namespace

void run_desxff_eval(const DesxffEvalConfig &config) {
  const auto model = dx::read_model(config.model_filename);
  const auto structures = read_structures(model, config.frames_filename);
  occ::log::info("DES-XFF model {}: {} molecule template(s)",
                 config.model_filename, model.molecules.size());
  occ::log::info("{} structure(s) from {}", structures.size(),
                 config.frames_filename);

  // kJ/mol, per cell for a periodic structure
  std::string out = "frame,name,es,ex,ds,ind,mbd,core,total,reference\n";
  double sum_abs = 0.0;
  int nref = 0;
  for (size_t f = 0; f < structures.size(); ++f) {
    const auto &st = structures[f];
    const auto t =
        dx::Evaluator(model, st.molecules, st.lattice).terms();
    std::string ref;
    if (st.reference) {
      ref = fmt::format("{:.6f}", *st.reference);
      sum_abs += std::abs(t.total() * kKjPerMol - *st.reference);
      nref++;
    }
    out += fmt::format(
        "{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{}\n", f,
        st.name, t.es * kKjPerMol, t.ex * kKjPerMol, t.ds * kKjPerMol,
        t.ind * kKjPerMol, t.datm * kKjPerMol, t.core * kKjPerMol,
        t.total() * kKjPerMol, ref);
  }
  if (nref > 0)
    occ::log::info("MAE against energy= over {} frame(s): {:.4f} kJ/mol", nref,
                   sum_abs / nref);
  if (config.output_filename.empty()) {
    fmt::print("{}", out);
  } else {
    auto file = fmt::output_file(config.output_filename);
    file.print("{}", out);
  }
}

occ::qm::Wavefunction model0_wavefunction(const occ::core::Molecule &mol,
                                          const dx::Model0Settings &settings,
                                          bool exact_integrals) {
  dx::require_closed_shell(mol);
  occ::io::OccInput input;
  input.method.name = settings.method;
  input.basis.name = settings.basis;
  input.basis.spherical = true;
  // the driver's default acceleration (RI-J, COSX or DF-K by its own choice)
  // unless exact integrals are asked for, as the constants were fitted with
  if (exact_integrals)
    input.method.ri_policy = occ::io::RIPolicy::None;
  input.geometry.set_molecule(mol);
  input.electronic.charge = mol.charge();
  input.electronic.multiplicity = mol.multiplicity();
  // The ISA charges of buried atoms follow density noise the SCF energy
  // cannot see (derive.h), so converge tightly in the one SCF.
  const double commutator = exact_integrals
                                ? kModel0CommutatorThreshold
                                : kModel0AcceleratedCommutatorThreshold;
  input.method.scf_energy_threshold = kModel0EnergyThreshold;
  input.method.scf_commutator_threshold = commutator;
  occ::log::info("DES-XFF model0 from a {}/{} monomer SCF (commutator {:.0e})",
                 settings.method, settings.basis, commutator);
  return occ::driver::single_point(input);
}

void run_desxff_lattice_energy(const occ::crystal::Crystal &crystal,
                               const std::vector<occ::core::Molecule> &unique,
                               const DesxffLatticeSettings &settings,
                               const std::string &basename) {
  dx::Model model;
  if (!settings.model_filename.empty()) {
    model = dx::read_model(settings.model_filename);
    occ::log::info("DES-XFF model from {}", settings.model_filename);
  } else {
    const dx::Model0Settings model0_settings;
    std::vector<occ::qm::Wavefunction> wfns;
    for (const auto &m : unique)
      wfns.push_back(model0_wavefunction(m, model0_settings));
    model = dx::model0(wfns, model0_settings);
    for (size_t u = 0; u < unique.size(); ++u)
      model.molecules[u].name = fmt::format("{}_{}", basename, u);
    const auto out = basename + "_desxff_model.json";
    dx::write_model(model, out);
    occ::log::info("wrote the derived DES-XFF model0 to {}", out);
  }

  // many-body (induction, an Ewald sum, three-body dispersion): the energy
  // of the periodic cell, not a sum over dimers
  const auto cell = dx::unit_cell(model, crystal);
  const int z = static_cast<int>(cell.molecules.size());
  if (!settings.relax.active()) {
    const auto t = dx::Evaluator(model, cell.molecules, cell.lattice).terms();
    log_terms("DES-XFF lattice energy", t, z);
    occ::log::info("Lattice energy: {:.3f} kJ/mol", t.total() * kKjPerMol / z);
    return;
  }
  dx::CrystalCalculator calc(model, cell.molecules);
  const auto report = relax_and_report(
      calc, calc.structure(cell.lattice, crystal.symmetry_operations()),
      &crystal, settings.relax, z, basename);
  occ::log::info("Lattice energy: {:.3f} kJ/mol (relaxed; static {:.3f})",
                 report.result.final.energy * kKjPerMol / z,
                 report.result.initial.energy * kKjPerMol / z);
}

void run_desxff_derive(const DesxffDeriveConfig &config) {
  const std::filesystem::path path(config.geometry_filename);
  auto stem = path.stem(); // "x" of x.xyz and of x.owf.json
  if (stem.extension() == ".owf")
    stem = stem.stem();
  // a geometry gets the SCF; a saved wavefunction is used as it is
  occ::qm::Wavefunction wfn;
  if (path.extension() == ".xyz") {
    auto mol = occ::io::molecule_from_xyz_file(config.geometry_filename);
    mol.set_charge(config.charge);
    wfn = model0_wavefunction(mol, config.settings, config.exact_integrals);
  } else {
    wfn = occ::qm::Wavefunction::load(config.geometry_filename);
    occ::log::info("DES-XFF model0 from the wavefunction in {} ({})",
                   config.geometry_filename, wfn.basis.name());
  }

  std::vector<dx::Model0Atoms> atoms;
  auto model = dx::model0({wfn}, config.settings, &atoms);
  auto &t = model.molecules[0];
  t.name = config.name.empty() ? stem.string() : config.name;

  const auto &d = atoms[0];
  occ::log::info("{:>4s} {:>2s} {:>9s} {:>9s} {:>7s} {:>9s} {:>7s} {:>9s} "
                 "{:>7s} {:>8s}",
                 "atom", "el", "q", "q_cloud", "w_es", "q_ex", "w_ex", "q_ds",
                 "w_ds", "alpha");
  for (int a = 0; a < d.q.size(); ++a)
    occ::log::info("{:>4d} {:>2s} {:>9.5f} {:>9.5f} {:>7.4f} {:>9.4f} {:>7.4f} "
                   "{:>9.4f} {:>7.4f} {:>8.3f}{}",
                   a, t.elements[a], d.q(a), d.q_cloud(a), d.w_es(a), d.q_ex(a),
                   d.w_ex(a), d.q_ds(a), d.w_ds(a), d.polarizability(a),
                   d.sp[a] ? "  sp" : "");

  const auto out = config.output_filename.empty()
                       ? stem.string() + "_model0.json"
                       : config.output_filename;
  dx::write_model(model, out);
  occ::log::info("wrote {}", out);
}

void run_desxff_relax(const DesxffRelaxConfig &config) {
  const auto model = dx::read_model(config.model_filename);
  const auto structures = read_structures(model, config.frames_filename);
  const bool cif_output = config.output_filename.ends_with(".cif");
  if (cif_output && (structures.size() != 1 || !structures[0].crystal))
    throw std::runtime_error("desxff relax: a CIF output needs one crystal "
                             "read from a CIF");
  auto options = config.relax;
  options.relax = true;

  // kJ/mol per molecule; volumes in Angstrom^3
  constexpr double bohr3 = kAngstromPerBohr * kAngstromPerBohr *
                           kAngstromPerBohr;
  std::string csv = "name,Z,start,relaxed,es,ex,ds,ind,mbd,core,V0,V,"
                    "iterations,converged\n";
  std::string xyz;
  for (const auto &st : structures) {
    if (!st.lattice)
      throw std::runtime_error("desxff relax: every frame needs a Lattice");
    const int z = static_cast<int>(st.molecules.size());
    dx::CrystalCalculator calc(model, st.molecules);
    // a crystal relaxes under its space group, a frame in P1
    const auto structure =
        calc.structure(*st.lattice, st.crystal
                                        ? st.crystal->symmetry_operations()
                                        : std::vector<occ::crystal::SymmetryOperation>{});
    const auto report = relax_and_report(
        calc, structure, st.crystal ? &*st.crystal : nullptr, options, z,
        st.name, cif_output ? config.output_filename : "");
    const auto &r = report.result;
    const double k = kKjPerMol / z;
    csv += fmt::format("{},{},{:.4f},{:.4f}", st.name, z,
                       r.initial.energy * k, r.final.energy * k);
    for (const auto &c : r.final.components)
      csv += fmt::format(",{:.4f}", c.second * k);
    csv += fmt::format(",{:.3f},{:.3f},{},{}\n",
                       std::abs(st.lattice->determinant()) * bohr3,
                       std::abs(r.lattice.determinant()) * bohr3,
                       r.iterations, r.converged ? 1 : 0);
    if (!cif_output)
      xyz += extxyz_frame(model, calc.place(r.positions), r.lattice,
                          r.final.energy, st.name);
  }
  fmt::print("{}", csv);
  if (!config.output_filename.empty() && !cif_output) {
    auto file = fmt::output_file(config.output_filename);
    file.print("{}", xyz);
  }
}

CLI::App *add_desxff_subcommand(CLI::App &app) {
  CLI::App *desxff = app.add_subcommand(
      "desxff", "DES-XFF force field models (arXiv 2611.41399)");
  desxff->fallthrough();
  desxff->require_subcommand();

  auto eval_cfg = std::make_shared<DesxffEvalConfig>();
  CLI::App *eval = desxff->add_subcommand(
      "eval", "energies by term (kJ/mol, CSV) of every frame of an extended "
              "XYZ file, or of a crystal's unit cell (CIF): es, ex, ds, ind, "
              "mbd, core; per cell for a periodic structure (whole molecules)");
  eval->add_option("model", eval_cfg->model_filename, "model file (JSON)")
      ->required()
      ->check(CLI::ExistingFile);
  eval->add_option("frames", eval_cfg->frames_filename,
                   "structures (extended XYZ; a 'molecule' column groups "
                   "atoms into molecules), or a crystal (CIF; templates in "
                   "occ's atom order)")
      ->required()
      ->check(CLI::ExistingFile);
  eval->add_option("-o,--output", eval_cfg->output_filename,
                   "CSV output file (default: stdout)");
  eval->callback([eval_cfg]() { run_desxff_eval(*eval_cfg); });

  auto derive_cfg = std::make_shared<DesxffDeriveConfig>();
  auto &s = derive_cfg->settings;
  CLI::App *derive = desxff->add_subcommand(
      "derive", "derive model0, a rigid DES-XFF model, from one monomer "
                "wavefunction (ISA atoms + XDM; nothing fitted to dimers)");
  derive
      ->add_option("geometry", derive_cfg->geometry_filename,
                   "monomer geometry (.xyz, Angstrom), or a converged "
                   "wavefunction (.owf.json, .fchk, ...) to use as it is")
      ->required()
      ->check(CLI::ExistingFile);
  derive->add_option("-o,--output", derive_cfg->output_filename,
                     "model file (default <stem>_model0.json)");
  derive->add_option("--name", derive_cfg->name,
                     "molecule template name (default the file stem)");
  derive->add_option("--charge", derive_cfg->charge,
                     "net charge of the monomer given as geometry (it must "
                     "be closed-shell)");
  derive->add_option("--method", s.method,
                     "SCF method (the constants were fitted at wB97X)");
  derive->add_option("--basis", s.basis,
                     "basis set (the constants were fitted at def2-SVPD)");
  derive->add_flag("--exact-integrals", derive_cfg->exact_integrals,
                   "run the SCF on exact 4-centre integrals, as the constants "
                   "were fitted with (default: occ's usual SCF acceleration, "
                   "RI-J with COSX or DF-K)");
  derive->add_option("--isa-charge-tolerance", s.isa_charge_tolerance,
                     "ISA convergence on the atomic charges (electrons)");
  derive->add_option("--dipole-width-margin", s.constants.dipole_width_margin,
                     "raise induced dipole widths to cbrt(alpha / (48 "
                     "margin)) (default 0: the ES widths, as the paper)");
  derive->add_flag("--datm", s.datm,
                   "add three-body dispersion (DATM) from the XDM data");
  derive
      ->add_option("--es-rank", s.es_rank,
                   "highest multipole rank of the ES set (0-3)")
      ->check(CLI::Range(0, 3));
  derive
      ->add_option("--ex-rank", s.ex_rank,
                   "highest multipole rank of the EX set (0-3)")
      ->check(CLI::Range(0, 3));
  derive->callback([derive_cfg]() { run_desxff_derive(*derive_cfg); });

  auto relax_cfg = std::make_shared<DesxffRelaxConfig>();
  CLI::App *relax = desxff->add_subcommand(
      "relax", "relax crystals of rigid molecules (positions, orientations "
               "and the cell) and report their lattice energies (kJ/mol per "
               "molecule, CSV)");
  relax->add_option("model", relax_cfg->model_filename, "model file (JSON)")
      ->required()
      ->check(CLI::ExistingFile);
  relax
      ->add_option("frames", relax_cfg->frames_filename,
                   "crystals (extended XYZ with a Lattice and a 'molecule' "
                   "column), or a crystal (CIF; templates in occ's atom "
                   "order)")
      ->required()
      ->check(CLI::ExistingFile);
  relax->add_option("-o,--output", relax_cfg->output_filename,
                    "relaxed structures: extended XYZ, or (*.cif, from a CIF) "
                    "the crystal in its space group");
  add_crystal_relax_options(relax, relax_cfg->relax, false);
  relax->callback([relax_cfg]() { run_desxff_relax(*relax_cfg); });
  return desxff;
}

} // namespace occ::main
