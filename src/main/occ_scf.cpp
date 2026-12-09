#include <algorithm>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <filesystem>
#include <fmt/core.h>
#include <fmt/ostream.h>
#include <occ/core/log.h>
#include <occ/core/parallel.h>
#include <occ/core/timings.h>
#include <occ/core/units.h>
#include <occ/core/util.h>
#include <occ/driver/geometry_optimization.h>
#include <occ/driver/neb.h>
#include <occ/driver/single_point.h>
#include <occ/driver/vibrational_analysis.h>
#include <occ/interaction/pair_energy.h>
#include <occ/io/crystal_json.h>
#include <occ/qm/io/fchkwriter.h>
#include <occ/qm/io/gaussian_input_file.h>
#include <occ/io/occ_input.h>
#include <occ/io/pc.h>
#include <occ/qm/io/qcschema.h>
#include <occ/qm/io/wavefunction_json.h>
#include <occ/io/xyz.h>
#include <occ/main/cli_validators.h>
#include <occ/main/occ_scf.h>
#include <occ/main/properties.h>
#include <occ/main/version.h>
#include <xc.h>

namespace occ::main {

namespace fs = std::filesystem;
using occ::io::OccInput;
using occ::qm::SpinorbitalKind;
using occ::qm::Wavefunction;

void read_input_file(const std::string &filename, OccInput &config) {
  occ::timing::stop(occ::timing::category::io);
  auto path = fs::path(filename);
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  occ::log::debug("Attempting to read input from {}, file extension = {}",
                  filename, ext);
  if (!fs::exists(path))
    throw std::runtime_error("Input file does not exist.");
  if (ext == ".gjf" || ext == ".com") {
    occ::log::debug("Detected Gaussian input file");
    occ::io::GaussianInputFile g(filename);
    g.update_occ_input(config);
  } else if (ext == ".json") {
    occ::log::debug("Detected JSON input");
    occ::io::QCSchemaReader qcs(filename);
    qcs.update_occ_input(config);
  } else if (ext == ".xyz") {
    occ::log::debug("Detected xyz input");
    occ::io::XyzFileReader xyz(filename);
    xyz.update_occ_input(config);
  } else if (ext == ".cif") {
    throw std::runtime_error(
        "occ scf takes a molecule, not a crystal: for a CIF use occ elat, "
        "occ cg or occ tb");
  } else {
    throw std::runtime_error("unknown file type");
  }
}

void write_output_files(const OccInput &config, Wavefunction &wfn) {
  for (const auto &format : config.output.formats) {
    fs::path path = config.filename;
    if (!config.solvent.solvent_name.empty()) {
      path.replace_extension(fmt::format(".solvated.owf.{}", format));
    } else {
      path.replace_extension(fmt::format(".owf.{}", format));
    }
    wfn.save(path.string());
  }
}

CLI::App *add_scf_subcommand(CLI::App &app) {
  auto config = std::make_shared<occ::io::OccInput>();

  CLI::App *scf =
      app.add_subcommand("scf", "Perform an SCF on a molecular geometry");
  scf->fallthrough();

  // Advanced / rarely-needed tuning flags are assigned to this group, which is
  // hidden from `occ scf --help` (an empty CLI11 group name suppresses an option
  // from help). They are still parsed, so existing scripts keep working, and
  // `occ scf --help-expert` reveals them.
  const std::string kHidden = "";

  // Named groups so `--help` reads as labelled sections rather than one flat
  // list. (Options left in the default group appear under "Options".)
  const std::string gDF = "Density fitting / acceleration";
  const std::string gMP2 = "MP2";
  const std::string gCC = "Coupled cluster";
  const std::string gSolv = "Solvation & dispersion";
  const std::string gOpt = "Geometry optimization & frequencies";

  // Reveal the hidden tuning options (move them into a visible group) and print
  // the full help. trigger_on_parse() runs the callback during parsing, so it
  // works without the otherwise-required input file.
  scf->add_flag_function(
         "--help-expert",
         [scf](std::int64_t) {
           for (const auto *opt : scf->get_options()) {
             if (opt->get_group().empty())
               const_cast<CLI::Option *>(opt)->group("Expert (advanced tuning)");
           }
           throw CLI::CallForHelp();
         },
         "show advanced / expert tuning options and exit")
      ->trigger_on_parse();

  CLI::Option *input_option =
      scf->add_option("input,--geometry-filename,--geometry_filename",
                      config->filename, "input file");
  input_option->check(CLI::ExistingFile);
  input_option->required();

  auto *method_option = scf->add_option("method_name,--method",
                                        config->method.name, "method name");
  auto *basis_option = scf->add_option("basis_name,--basis", config->basis.name,
                                       "basis set name");
  // electronic
  auto *charge_option = scf->add_option("-c,--charge", config->electronic.charge,
                                        "system net charge");

  scf->add_option("-o,--output", config->output.formats, "output formats");

  auto *multiplicity_option = scf->add_option(
      "--multiplicity", config->electronic.multiplicity, "system multiplicity");
  multiplicity_option->check(occ::main::validator::Multiplicity);

  scf->add_flag_function(
      "-u,--unrestricted",
      [config](int count) {
        config->electronic.spinorbital_kind = SpinorbitalKind::Unrestricted;
      },
      "use unrestricted SCF");

  auto *driver_opt = scf->add_option(
      "--driver", config->driver.driver,
      "calculation: energy (default), opt (geometry optimization), ts "
      "(transition state: first-order saddle point, then frequencies), neb "
      "(nudged elastic band to --product) or grad (energy and nuclear "
      "gradient); overrides the input file");

  scf->add_option("--basis-set-directory,--basis_set_directory",
                  config->basis.basis_set_directory,
                  "override basis set directory");

  scf->add_option("--integral-precision,--integral_precision",
                  config->method.integral_precision,
                  "cutoff for integral screening")
      ->group(kHidden);

  scf->add_option("--scf-maxiter,--scf_maxiter,--maxiter",
                  config->method.scf_maxiter,
                  "maximum number of SCF iterations")
      ->check(CLI::PositiveNumber);

  scf->add_option("--guess", config->method.guess,
                  "SCF initial guess: auto (default; SOAD where the minimal "
                  "basis covers every element, converged atomic densities "
                  "otherwise) | core (bare core Hamiltonian) | soad | sap "
                  "(superposition of atomic potentials; no ECP support) | "
                  "atomic (one small SCF per element)")
      ->transform(CLI::CheckedTransformer(
          std::map<std::string, occ::qm::GuessKind>{
              occ::qm::guess_kind_names().begin(),
              occ::qm::guess_kind_names().end()},
          CLI::ignore_case))
      ->option_text("auto|core|soad|sap|atomic");

  // SCF acceleration policy (density fitting / COSX selection)
  scf->add_option("--ri", config->method.ri_policy,
                  "SCF acceleration: auto (default; DF-J everywhere, DF-K below "
                  "and COSX above an nbf crossover for exact exchange) | none "
                  "(conventional) | jk (force DF) | cosx (force DF-J + COSX-K)")
      ->transform(CLI::CheckedTransformer(
          std::map<std::string, occ::io::RIPolicy>{
              {"auto", occ::io::RIPolicy::Auto},
              {"none", occ::io::RIPolicy::None},
              {"off", occ::io::RIPolicy::None},
              {"conventional", occ::io::RIPolicy::None},
              {"jk", occ::io::RIPolicy::JK},
              {"j", occ::io::RIPolicy::JK},
              {"ri", occ::io::RIPolicy::JK},
              {"cosx", occ::io::RIPolicy::COSX},
              {"rijcosx", occ::io::RIPolicy::COSX},
          },
          CLI::ignore_case))
      ->option_text("auto|none|jk|cosx")
      ->group(gDF);

  // Auxiliary basis sets. Defaults are chosen automatically from the orbital
  // basis (see share/basis/fitting_defaults.json) when these are left unset.
  scf->add_option("--aux,-d,--df-basis,--df_basis,--density_fitting_basis",
                  config->basis.df_name,
                  "SCF (J/K) auxiliary basis; 'auto' generates one. Default: "
                  "matched to the orbital basis.")
      ->group(gDF);
  scf->add_option("--corr-aux,--ri-basis", config->basis.ri_basis,
                  "correlation (RI/C) auxiliary basis for MP2/CCSD. Default: "
                  "matched to the orbital basis.")
      ->group(gDF);

  scf->add_option("--df-max-memory", config->method.df_max_memory_gb,
                  "memory in GiB for the stored 3-centre DF integrals "
                  "(default: an eighth of physical memory, 0.5-8); under "
                  "--ri auto, exact exchange switches to COSX when they do "
                  "not fit")
      ->check(CLI::NonNegativeNumber)
      ->group(gDF);

  // --- hidden tuning knobs (still parsed) ---
  scf->add_flag("--direct-df,--use-direct-df-kernels,--use_direct_df_kernels",
                config->method.use_direct_df_kernels,
                "direct density fitting: store no 3-centre integrals (J by "
                "Split-RI-J, DF exchange recomputed each iteration)")
      ->group(kHidden);
  scf->add_flag("--split-ri-j,--split_ri_j", config->method.use_split_ri_j,
                "use Split-RI-J for Coulomb matrix (Neese 2003)")
      ->group(kHidden);
  scf->add_flag("--cosx", config->method.use_cosx,
                "force COSX seminumerical exchange (see --ri cosx)")
      ->group(kHidden);
  scf->add_option("--cosx-grid", config->method.cosx_grid_level,
                  "COSX on a single fixed grid: 1=Grid1 (fast), 2=Grid2, 3=Grid3 "
                  "(accurate); default is ORCA's schedule (1 -> 2, final energy on 3)")
      ->transform(CLI::CheckedTransformer(
          std::map<std::string, occ::numint::COSXGridLevel>{
              {"1", occ::numint::COSXGridLevel::Grid1},
              {"2", occ::numint::COSXGridLevel::Grid2},
              {"3", occ::numint::COSXGridLevel::Grid3},
              {"grid1", occ::numint::COSXGridLevel::Grid1},
              {"grid2", occ::numint::COSXGridLevel::Grid2},
              {"grid3", occ::numint::COSXGridLevel::Grid3},
          },
          CLI::ignore_case))
      ->each([config](const std::string &) {
        config->method.cosx_fixed_grid = true;
      })
      ->group(kHidden);
  scf->add_option("--cosx-screen-threshold", config->method.cosx.screen_threshold,
                  "COSX shell screening threshold (default 1e-4)")
      ->group(kHidden);
  scf->add_option("--cosx-margin", config->method.cosx.margin,
                  "COSX geometric margin in Bohr (default 1.0)")
      ->group(kHidden);
  scf->add_option("--cosx-f-threshold", config->method.cosx.f_threshold,
                  "COSX shell-pair screening cutoff (default 1e-7)")
      ->group(kHidden);
  scf->add_option("--df-auto-threshold", config->basis.df_auto_threshold,
                  "Cholesky threshold for the 'auto' auxiliary basis (default: 1e-4)")
      ->group(kHidden);

  // dft grid (hidden)
  scf->add_option("--xc-screen-threshold,--xc_screen_threshold",
                  config->method.dft_xc_screening_threshold,
                  "DFT XC per-batch shell screening tolerance (default 1e-10, "
                  "larger = more screening/faster, <=0 disables)")
      ->group(kHidden);
  scf->add_option("--dft-grid-max-angular,--dft_grid_max_angular",
                  config->method.dft_grid.max_angular_points,
                  "maximum angular grid points for DFT integration")
      ->group(kHidden);
  scf->add_option("--dft-grid-min-angular,--dft_grid_min_angular",
                  config->method.dft_grid.min_angular_points,
                  "minimum angular grid points for DFT integration")
      ->group(kHidden);
  scf->add_option("--dft-grid-radial-precision,--dft_grid_radial_precision",
                  config->method.dft_grid.radial_precision,
                  "radial precision for DFT integration")
      ->group(kHidden);
  scf->add_option(
         "--dft-grid-reduce-light-elements,--dft_grid_reduce_light_elements",
         config->method.dft_grid.reduced_first_row_element_grid,
         "use a reduced radial grid for first-row elements")
      ->group(kHidden);
  scf->add_option("--mp2-backend", config->method.mp2_backend,
                  "MP2 integral backend: auto (RI if --ri-basis else "
                  "conventional) | ri/df (RI-MP2) | thc (LS-THC-MP2). The method "
                  "name may also request it, e.g. ri-mp2 / thc-mp2. RI/THC use "
                  "--ri-basis, else a matched correlation aux is chosen.")
      ->group(gMP2);
  scf->add_option("--mp2-spin-scaling", config->method.mp2_spin_scaling,
                  "MP2 spin-component scaling: none | scs | sos")
      ->group(gMP2);
  scf->add_option("--mp2-max-memory", config->method.mp2_max_memory_gb,
                  "MP2 memory budget in GiB (controls occupied blocking and "
                  "whether the 3-center store is used; default: 1.0)")
      ->group(gMP2);
  scf->add_option("--mp2-thc-c", config->method.mp2_thc_c_isdf,
                  "THC interpolation rank = c * nbf for --mp2-backend thc "
                  "(default: 6)")
      ->group(kHidden);
  scf->add_option("--mp2-thc-method", config->method.mp2_thc_method,
                  "MP2 THC ISDF point selector: cholesky | qr (default: cholesky)")
      ->group(kHidden);
  scf->add_option("--mp2-laplace-points", config->method.mp2_laplace_points,
                  "Laplace quadrature points for the THC-MP2 denominator "
                  "(default: 14)")
      ->group(kHidden);
  scf->add_option("--ccsd-backend", config->method.ccsd_backend,
                  "CCSD(T) integral backend: exact | df (= ri) | thc. The method "
                  "name may also request it, e.g. ri-ccsd(t) / thc-ccsd(t). "
                  "df/thc use --ri-basis, else a matched correlation aux is "
                  "chosen.")
      ->group(gCC);
  scf->add_option("--frozen-core,--ccsd-frozen-core",
                  config->method.ccsd_frozen_core,
                  "MP2 and CCSD(T) frozen core orbitals: -1 auto (chemical "
                  "core less any ECP, default), 0 all-electron, N freeze N "
                  "lowest")
      ->group(gCC);
  scf->add_flag("--density", config->method.correlated_density,
                "mp2 / ccsd / ccsd(t): compute the correlated one-particle "
                "density (relaxed for MP2, unrelaxed Lambda density for CC) "
                "and use its natural orbitals for the written wavefunction "
                "and the printed properties. Closed-shell RHF only.");
  scf->add_flag("--density-local", config->method.correlated_density_local,
                "ccsd / ccsd(t) with --density: the cluster-in-molecule "
                "(local) density instead of the canonical one")
      ->group(gCC);
  scf->add_option("--ccsd-max-memory", config->method.ccsd_max_memory_gb,
                  "CCSD(T) integral-build memory budget in GiB (default: 1.0)")
      ->group(gCC);
  scf->add_option("--ccsd-thc-c", config->method.ccsd_thc_c_isdf,
                  "THC interpolation rank = c * nbf for --ccsd-backend thc "
                  "(default: 6 = sub-mHa sweet spot; cost ~ c^2)")
      ->group(kHidden);
  scf->add_option("--ccsd-thc-method", config->method.ccsd_thc_method,
                  "THC ISDF point selector: cholesky | qr (default: cholesky)")
      ->group(kHidden);
  scf->add_option("--ccsd-thc-grid-angular", config->method.ccsd_thc_grid_angular,
                  "THC candidate-grid max angular points (default: 110; raise "
                  "for a finer ISDF grid)")
      ->group(kHidden);
  scf->add_option("--ccsd-thc-grid-radial", config->method.ccsd_thc_grid_radial,
                  "THC candidate-grid radial precision (default: 1e-7; lower = "
                  "more radial points)")
      ->group(kHidden);
  scf->add_flag("--spherical", config->basis.spherical,
                "use spherical basis sets");

  scf->add_option("--orbital-smearing-sigma,--orbital_smearing_sigma",
                  config->method.orbital_smearing_sigma,
                  "Orbital smearing sigma")
      ->group(kHidden);
  // point charges
  CLI::Option *pc_option = scf->add_option(
      "--point-charges,--point_charge_file",
      config->geometry.point_charge_filename, "file listing point charges");
  pc_option->check(CLI::ExistingFile);

  // Solvation
  scf->add_option("-s,--solvent,--solvent_name", config->solvent.solvent_name,
                  "Solvent name")
      ->group(gSolv);
  scf->add_option("-f,--solvent-file,--solvent_file",
                  config->solvent.output_surface_filename,
                  "file to write solvent surface")
      ->group(gSolv);
  scf->add_flag("--solvent-radii-scaling,--solvent_radii_scaling,--draco",
                config->solvent.radii_scaling, "use DRACO for radii scaling")
      ->group(gSolv);
  // XDM
  scf->add_flag("--xdm", config->dispersion.evaluate_correction,
                "use XDM dispersion correction")
      ->group(gSolv);
  scf->add_option("--xdm-a1,--xdm_a1", config->dispersion.xdm_a1,
                  "a1 parameter for XDM")
      ->group(kHidden);
  scf->add_option("--xdm-a2,--xdm_a2", config->dispersion.xdm_a2,
                  "a2 parameter for XDM")
      ->group(kHidden);

  scf->add_option("--chelpg,", config->chelpg_filename,
                  "Filename for CHELPG charges");

  // Optimization convergence criteria
  scf->add_option("--opt-gradient-max,--opt_gradient_max",
                  config->optimization.gradient_max,
                  "Convergence: largest per-atom Cartesian gradient norm "
                  "(Ha/Bohr)")
      ->group(gOpt);
  scf->add_option("--opt-gradient-rms,--opt_gradient_rms",
                  config->optimization.gradient_rms,
                  "Convergence: RMS of the per-atom Cartesian gradient norms "
                  "(Ha/Bohr)")
      ->group(gOpt);
  scf->add_option("--opt-step-max,--opt_step_max",
                  config->optimization.step_max,
                  "Convergence: largest per-atom Cartesian step (Bohr)")
      ->group(gOpt);
  scf->add_option("--opt-step-rms,--opt_step_rms",
                  config->optimization.step_rms,
                  "Convergence: RMS of the per-atom Cartesian steps (Bohr)")
      ->group(gOpt);
  scf->add_option("--opt-energy-change,--opt_energy_change",
                  config->optimization.energy_change,
                  "Energy change threshold for convergence (Hartree), with "
                  "--opt-use-energy")
      ->group(gOpt);
  scf->add_flag("--opt-use-energy,--opt_use_energy",
                config->optimization.use_energy_criterion,
                "Use energy change as convergence criterion")
      ->group(gOpt);
  scf->add_option("--optimizer", config->optimization.optimizer,
                  "Geometry optimizer: tric (trust-region Newton in TRIC "
                  "coordinates, default), cartesian (the same in Cartesians) "
                  "or lbfgs")
      ->check(CLI::IsMember({"tric", "cartesian", "lbfgs"}))
      ->group(gOpt);
  scf->add_option("--lbfgs-memory,--lbfgs_memory",
                  config->optimization.lbfgs_memory,
                  "L-BFGS correction pairs kept")
      ->group(gOpt);
  scf->add_option("--lbfgs-max-step,--lbfgs_max_step",
                  config->optimization.lbfgs_max_step,
                  "L-BFGS largest atomic displacement per step (Bohr)")
      ->group(gOpt);
  scf->add_flag("!--lbfgs-no-precondition,!--lbfgs_no_precondition",
                config->optimization.lbfgs_precondition,
                "L-BFGS: use (s.y/y.y) I rather than the model Hessian as H0")
      ->group(gOpt);
  scf->add_option("--opt-max-iterations,--opt_max_iterations",
                  config->optimization.max_iterations,
                  "Maximum number of optimization steps")
      ->group(gOpt);
  scf->add_option("--opt-gradient-precision,--opt_gradient_precision",
                  config->optimization.gradient_integral_precision,
                  "Gradient integral precision near convergence")
      ->group(kHidden);
  scf->add_option("--opt-early-gradient-precision,--opt_early_gradient_precision",
                  config->optimization.early_gradient_integral_precision,
                  "Looser gradient integral precision for early steps")
      ->group(kHidden);
  scf->add_option("--opt-tight-threshold,--opt_tight_threshold",
                  config->optimization.tight_gradient_threshold,
                  "Energy change threshold to switch to tight gradient precision (Hartree)")
      ->group(kHidden);
  scf->add_flag("--opt-write-wavefunctions,--opt_write_wavefunctions",
                config->optimization.write_wavefunction_steps,
                "Write wavefunction at each optimization step")
      ->group(gOpt);
  scf->add_flag("--opt-step-log,--opt_step_log",
                config->optimization.write_step_log,
                "Write per-step geometry and gradient to occ_step_log.txt")
      ->group(gOpt);
  scf->add_option("--ts-mode,--ts_mode", config->optimization.ts_mode,
                  "Transition state search: the mode to maximise along at "
                  "the start, counting internal modes from the lowest (0)")
      ->group(gOpt);
  auto *gNeb = "Nudged elastic band (--driver neb)";
  scf->add_option("--product", config->optimization.neb_product,
                  "Product geometry (xyz, the same atoms in the same order "
                  "as the input)")
      ->group(gNeb);
  scf->add_option("--neb-images,--neb_images", config->optimization.neb_images,
                  "Images between the endpoints")
      ->group(gNeb);
  scf->add_option("--neb-spring,--neb_spring", config->optimization.neb_spring,
                  "Spring constant (Hartree/Bohr^2)")
      ->group(gNeb);
  scf->add_option("--neb-force-max,--neb_force_max",
                  config->optimization.neb_force_max,
                  "Converged when no atom of an image other than the climbing "
                  "one feels a NEB force above this (Hartree/Bohr)")
      ->group(gNeb);
  scf->add_option("--neb-climbing-force-max,--neb_climbing_force_max",
                  config->optimization.neb_climbing_force_max,
                  "Converged when no atom of the climbing image feels a "
                  "force above this (Hartree/Bohr)")
      ->group(gNeb);
  scf->add_option("--neb-max-iterations,--neb_max_iterations",
                  config->optimization.neb_max_iterations,
                  "Largest number of band iterations")
      ->group(gNeb);
  scf->add_flag("!--neb-no-climbing,!--neb_no_climbing",
                config->optimization.neb_climbing_image,
                "No climbing image")
      ->group(gNeb);
  scf->add_flag("--neb-ts,--neb_ts", config->optimization.neb_ts,
                "Refine the highest image to the transition state (from a "
                "computed Hessian, along the band), then frequencies")
      ->group(gNeb);
  scf->add_flag("--frequencies,--freq",
                config->optimization.compute_frequencies,
                "Compute vibrational frequencies (after optimisation with --driver opt, otherwise at the input geometry)")
      ->group(gOpt);
  scf->add_option("--hessian-method,--hessian_method",
                  config->optimization.hessian_method,
                  "Hessian for frequencies: auto (analytic where supported, "
                  "else finite differences), analytic, or fd")
      ->check(CLI::IsMember({"auto", "analytic", "fd"}))
      ->group(gOpt);
  scf->add_flag("--project-tr-rot,--project_tr_rot,!--no-project-tr-rot",
                config->optimization.project_tr_rot,
                "Project translations and rotations out of the Hessian "
                "(default on; always on with a solvent)")
      ->group(gOpt);

  scf->callback([=]() {
    ScfCommandLine given;
    given.driver = driver_opt->count() > 0;
    given.method = method_option->count() > 0;
    given.basis = basis_option->count() > 0;
    given.charge = charge_option->count() > 0;
    given.multiplicity = multiplicity_option->count() > 0;
    run_scf_subcommand(*config, given);
  });
  return scf;
}

// --freq without --driver opt: frequencies where the structure is, which is
// only meaningful if it is already a stationary point.
void frequencies_at_input_geometry(const OccInput &config,
                                   const Wavefunction &wfn) {
  if (!config.optimization.compute_frequencies)
    return;
  occ::log::warn("Frequencies at the input geometry, which was not "
                 "optimised: use --driver opt for a minimum");
  driver::vibrational_analysis(config, wfn, driver::vibrational_config(config));
}

void run_scf_subcommand(occ::io::OccInput config, ScfCommandLine given) {

  occ::main::print_header();

  occ::timing::start(occ::timing::category::io);

  config.name = config.filename;
  // What was given on the command line beats what the input file names
  const occ::io::OccInput cli = config;
  read_input_file(config.filename, config);
  if (given.driver)
    config.driver.driver = cli.driver.driver;
  if (given.method)
    config.method.name = cli.method.name;
  if (given.basis)
    config.basis.name = cli.basis.name;
  if (given.charge)
    config.electronic.charge = cli.electronic.charge;
  if (given.multiplicity)
    config.electronic.multiplicity = cli.electronic.multiplicity;
  if (config.filename.empty()) {
    config.filename = config.name;
  }
  occ::timing::stop(occ::timing::category::io);

  if (!config.geometry.point_charge_filename.empty()) {
    occ::io::PointChargeFileReader pc(config.geometry.point_charge_filename);
    pc.update_occ_input(config);
  }

  occ::log::info("Driver: {}", config.driver.driver);
  if (config.driver.driver == "neb") {
    auto result = driver::nudged_elastic_band(config);
    if (result.transition_state)
      write_output_files(config, *result.transition_state);
  } else if (config.driver.driver == "ts" || config.driver.driver == "opt") {
    config.optimization.transition_state = config.driver.driver == "ts";
    const bool freq = config.optimization.transition_state ||
                      config.optimization.compute_frequencies;
    bool converged = false;
    auto [wfn, vib_modes] = driver::geometry_optimization_with_frequencies(
        config, freq, {}, &converged);
    write_output_files(config, wfn);
    if (converged && !config.solvent.solvent_name.empty()) {
      // the solvation free energy at the optimised geometry: one more SCF,
      // in the gas phase
      OccInput gas = config;
      gas.solvent.solvent_name.clear();
      gas.geometry.set_molecule(occ::core::Molecule(wfn.atoms));
      const double esolv =
          wfn.energy.total - occ::driver::single_point(gas).energy.total;
      occ::log::info("{:-<72s}", "Solvation free energy at the optimised "
                                 "geometry (SMD)  ");
      occ::log::info("dG(solv)    = {:20.12f} Hartree", esolv);
      occ::log::info("            = {:20.12f} kJ/mol",
                     esolv * occ::units::AU_TO_KJ_PER_MOL);
    }
    // the last geometry and wavefunction are written, but it is a failure
    if (!converged)
      throw std::runtime_error("The optimisation did not converge; the last "
                               "geometry and wavefunction were written");
  } else if (config.driver.driver == "grad" ||
             config.driver.driver == "gradient") {
    auto [wfn, gradient] = driver::energy_and_gradient(config);
    write_output_files(config, wfn);
    frequencies_at_input_geometry(config, wfn);
  } else {
    // store solvent name so we can do an unsolvated calculation first
    std::string stored_solvent_name = config.solvent.solvent_name;
    config.solvent.solvent_name = "";

    Wavefunction wfn = occ::driver::single_point(config);
    write_output_files(config, wfn);
    if (wfn.method != "GFN2-xTB") {
      // GFN2 already prints its own native summary inside the driver; the
      // standard wavefunction properties printer (multipoles via HF integrals,
      // Mulliken via orbital partition) is misleading for a tight-binding
      // method, so skip it.
      occ::main::calculate_dispersion(config, wfn);
      occ::main::calculate_properties(config, wfn);
    }

    config.solvent.solvent_name = stored_solvent_name;

    if (!config.solvent.solvent_name.empty()) {
      Wavefunction wfn2 = occ::driver::single_point(config, wfn);
      double esolv = wfn2.energy.total - wfn.energy.total;

      occ::log::info("{:-<72s}", "Solvation free energy (SMD)  ");
      occ::log::info("dG(solv)    = {:20.12f} Hartree", esolv);
      occ::log::info("            = {:20.12f} kJ/mol",
                     esolv * occ::units::AU_TO_KJ_PER_MOL);
      occ::log::info("            = {:20.12f} kcal/mol",
                     esolv * occ::units::AU_TO_KCAL_PER_MOL);
      write_output_files(config, wfn2);
      frequencies_at_input_geometry(config, wfn2);
    } else {
      frequencies_at_input_geometry(config, wfn);
    }
  }
}

Wavefunction run_scf_external(occ::io::OccInput config, bool write_wfn) {
  occ::main::print_header();

  occ::timing::start(occ::timing::category::io);

  config.name = config.filename;
  // read input file first so we can override with command line settings
  read_input_file(config.filename, config);
  if (config.filename.empty()) {
    config.filename = config.name;
  }
  occ::timing::stop(occ::timing::category::io);

  if (!config.geometry.point_charge_filename.empty()) {
    occ::io::PointChargeFileReader pc(config.geometry.point_charge_filename);
    pc.update_occ_input(config);
  }

  Wavefunction wfn = occ::driver::single_point(config);
  occ::log::info("Driver: {}", config.driver.driver);
  if (write_wfn)
      write_output_files(config, wfn);
  return wfn;
}

} // namespace occ::main
