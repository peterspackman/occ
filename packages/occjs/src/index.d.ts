/**
 * TypeScript definitions for OCC JavaScript/WebAssembly bindings
 */

export interface Vec3 {
  x(): number;
  y(): number;
  z(): number;
  setX(val: number): void;
  setY(val: number): void;
  setZ(val: number): void;
}

export interface IVec3 {
  0: number;
  1: number;
  2: number;
}

export interface Mat3 {
  rows(): number;
  cols(): number;
  get(row: number, col: number): number;
  set(row: number, col: number, val: number): void;
}

export interface Mat3Constructor {
  new(): Mat3;
  create(rows: number, cols: number): Mat3;
}

export interface Mat3N {
  set(row: number, col: number, val: number): void;
  get(row: number, col: number): number;
  rows(): number;
  cols(): number;
}

export interface IVec {
  size(): number;
  get(i: number): number;
  set(i: number, val: number): void;
}

export interface Vec {
  size(): number;
  get(i: number): number;
  set(i: number, val: number): void;
}

export interface Mat {
  rows(): number;
  cols(): number;
  get(row: number, col: number): number;
  set(row: number, col: number, val: number): void;
}

export interface Element {
  symbol: string;
  mass: number;
  name: string;
  vanDerWaalsRadius: number;
  covalentRadius: number;
  atomicNumber: number;
  toString(): string;
}

export interface Atom {
  atomicNumber: number;
  x: number;
  y: number;
  z: number;
  getPosition(): Vec3;
  setPosition(pos: Vec3): void;
  toString(): string;
}

export interface PointCharge {
  charge: number;
  getPosition(): Vec3;
  setCharge(charge: number): void;
  setPosition(pos: Vec3): void;
  toString(): string;
}

export enum Origin {
  CARTESIAN = 0,
  CENTROID = 1,
  CENTEROFMASS = 2
}

export interface Molecule {
  size(): number;
  elements(): IVec;
  positions(): Mat3N;
  name(): string;
  setName(name: string): void;
  partialCharges(): Vec;
  setPartialCharges(charges: Vec): void;
  espPartialCharges(): Vec;
  atomicMasses(): Vec;
  atomicNumbers(): IVec;
  vdwRadii(): Vec;
  molarMass(): number;
  atoms(): Atom[];
  centerOfMass(): Vec3;
  centroid(): Vec3;
  rotate(rotationMatrix: Mat3, origin: Origin): void;
  translate(translation: Vec3): void;
  rotated(rotationMatrix: Mat3, origin: Origin): Molecule;
  translated(translation: Vec3): Molecule;
  centered(origin: Origin): Molecule;
  translationalFreeEnergy(temperature: number, pressure: number): number;
  rotationalFreeEnergy(temperature: number): number;
  toString(): string;
}

export interface Dimer {
  a: Molecule;
  b: Molecule;
  nearestDistance: number;
  centerOfMassDistance: number;
  centroidDistance: number;
  symmetryRelation(): string;
  name: string;
  setName(name: string): void;
}

export enum PointGroup {
  C1 = 0,
  Ci = 1,
  Cs = 2,
  C2 = 3,
  C3 = 4,
  C4 = 5,
  C5 = 6,
  C6 = 7,
  C2v = 8,
  C3v = 9,
  C4v = 10,
  C5v = 11,
  C6v = 12,
  D2 = 13,
  D3 = 14,
  D4 = 15,
  D5 = 16,
  D6 = 17,
  D2h = 18,
  D3h = 19,
  D4h = 20,
  D5h = 21,
  D6h = 22,
  Td = 23,
  Oh = 24
}

export interface MolecularPointGroup {
  getDescription(): string;
  getPointGroupString(): string;
  pointGroup: PointGroup;
  symmetryNumber: number;
  toString(): string;
}

export enum LogLevel {
  TRACE = 0,
  DEBUG = 1,
  INFO = 2,
  WARN = 3,
  ERROR = 4,
  CRITICAL = 5,
  OFF = 6
}

export enum SpinorbitalKind {
  Restricted = 0,
  Unrestricted = 1,
  General = 2
}

export type LogCallback = (level: LogLevel, message: string) => void;

export interface LogEntry {
  level: number;
  message: string;
}

// Quantum mechanics types
export interface AOBasis {
  nbf(): number;
  nao(): number;
  nsh(): number;
  atomOffsets(): IVec;
  shellOffsets(): IVec;
  firstBasisFunctionOfShell(shell: number): number;
}

export interface MolecularOrbitals {
  C: Mat;
  Cocc: Mat;
  Cvirt: Mat;
  energies: Vec;
  energiesOcc: Vec;
  energiesVirt: Vec;
  nAlpha: number;
  nBeta: number;
  nElectrons: number;
  nAOs: number;
  nMOs: number;
}

export interface HartreeFock {
  overlap(): Mat;
  kinetic(): Mat;
  nuclear(): Mat;
  coulomb(D: Mat): Mat;
  exchange(D: Mat): Mat;
  fock(D: Mat): Mat;
}

export interface SCFConvergenceSettings {
  energyThreshold: number;
  densityThreshold: number;
  maxIterations: number;
  diisMaxVectors: number;
  diisStartIteration: number;
}

export interface PointChargePotential {
  charges: VectorPointCharge;
  computePotentialMatrix(hf: HartreeFock): Mat;
  nuclearInteractionEnergy(hf: HartreeFock): number;
  label(): string;
  toString(): string;
}

export interface WolfPointChargePotential {
  charges: VectorPointCharge;
  molecularCharges: VectorDouble;
  alpha: number;
  cutoff: number;
  computePotentialMatrix(hf: HartreeFock): Mat;
  nuclearInteractionEnergy(hf: HartreeFock): number;
  label(): string;
  toString(): string;
}

export interface VectorPointCharge {
  size(): number;
  get(index: number): PointCharge;
  set(index: number, value: PointCharge): void;
  push_back(value: PointCharge): void;
  delete(): void;
}

export interface VectorDouble {
  size(): number;
  get(index: number): number;
  set(index: number, value: number): void;
  push_back(value: number): void;
  delete(): void;
}

export interface HartreeFockSCF {
  setConvergenceSettings(settings: SCFConvergenceSettings): void;
  /// Generic external-potential setter — caller supplies V_ext (nbf×nbf),
  /// nuclear-external interaction energy, and a label keying the
  /// `nuclear.<label>` / `electronic.<label>` energy report.
  setExternalPotential(V_ext: Mat, nuclearEnergy: number, label: string): void;
  setExternalPotentialFromPointCharges(pot: PointChargePotential): void;
  setExternalPotentialFromWolf(pot: WolfPointChargePotential): void;
  run(): void;
  energy(): number;
  converged(): boolean;
  iterations(): number;
  mo(): MolecularOrbitals;
}

// Cube file interface
export interface Cube {
  name: string;
  description: string;
  getOrigin(): Vec3;
  setOrigin(x: number, y: number, z: number): void;
  getBasis(): Mat3;
  setBasis(basis: Mat3): void;
  getSteps(): IVec3;
  setSteps(nx: number, ny: number, nz: number): void;
  centerMolecule(): void;
  fillElectronDensity(mol: Molecule, wfn: Wavefunction): void;
  fillPromoleculeDensity(mol: Molecule): void;
  fillElectricPotential(mol: Molecule, wfn: Wavefunction): void;
  getData(): Float32Array;
  setData(data: Float32Array): void;
  saveToString(): string;
}

// Isosurface enums
export enum SurfaceKind {
  ElectronDensity = 0,
  PromoleculeDensity = 1,
  Orbital = 2,
  ElectricPotential = 3,
  DeformationDensity = 4,
  SpinDensity = 5
}

export enum PropertyKind {
  ElectronDensity = 0,
  ElectricPotential = 1,
  Orbital = 2,
  DeformationDensity = 3,
  SpinDensity = 4
}

// Isosurface types
export interface OrbitalIndex {
  offset: number;
  reference: OrbitalReference;
}

export enum OrbitalReference {
  Absolute = 0,
  HOMO = 1,
  LUMO = 2
}

export interface IsosurfaceParameters {
  isovalue: number;
  separation: number;
  surfaceKind: SurfaceKind;
  flipNormals: boolean;
  properties: PropertyKind[];
}

export interface MeshData {
  vertices: Float32Array;
  faces: Uint32Array;
  normals: Float32Array;
  numVertices: number;
  numFaces: number;
  volume: number;
  surfaceArea: number;
}

export interface Isosurface {
  isovalue: number;
  separation: number;
  kind: string;
  description: string;
  volume(): number;
  surfaceArea(): number;
  getVertices(): Float32Array;
  getFaces(): Uint32Array;
  getNormals(): Float32Array;
  getMeshData(): MeshData;
}

export interface IsosurfaceCalculator {
  setMolecule(mol: Molecule): void;
  setWavefunction(wfn: Wavefunction): void;
  setParameters(params: IsosurfaceParameters): void;
  validate(): boolean;
  compute(): void;
  getIsosurface(): Isosurface;
}

// Wavefunction interface
export interface Wavefunction {
  molecularOrbitals: MolecularOrbitals;
  atoms: Atom[];
  basis: AOBasis;
  numAlphaElectrons: number;
  numBetaElectrons: number;
  energy: number;
  translate(translation: Vec3): void;
  transform(matrix: Mat3): void;
  charge(): number;
  save(filename: string): void;
}

// Main module interface
// ---------------------------------------------------------------------------
// Crystal growth (occ cg) and COSMO-RS solvation
// ---------------------------------------------------------------------------

export interface VectorString {
  size(): number;
  get(index: number): string;
  delete(): void;
}

/** Reference method/basis implied by a DMA model name. */
export interface DMAReferenceLevel {
  model: string;
  method: string;
  basis: string;
}

/**
 * Inputs to a crystal-growth calculation. This is a native (embind) object:
 * call `delete()` when finished, or use `calculateCrystalGrowth` which owns
 * the lifetime for you.
 */
export interface CrystalGrowthConfig {
  /** Path to the input CIF, inside the module filesystem. */
  crystalFilename: string;
  /** Pair-interaction energy model, e.g. "ce-b3lyp", "ce-1p", "gfn2". */
  modelName: string;
  /** Neighbour cutoff for the lattice sum, Angstrom. */
  maxRadius: number;
  /** Solvent name, or a mixture as "name:fraction,name:fraction". */
  solvent: string;
  /** "smd" (default), "cosmo-rs", or "none". Mixtures need "cosmo-rs". */
  solvationModel: string;
  /** Temperature in K for the solvation model. */
  temperature: number;
  chargeString: string;
  dmaReference: DMAReferenceLevel;
  /** Nearest-neighbour cutoff written to the CG file, Angstrom. */
  cgRadius: number;
  computeMorphology: boolean;
  /**
   * Number of faces to compute surface energies for. Deprecated: a count can
   * split a Friedel pair — two distinct forms that always share a d-spacing
   * in a non-centrosymmetric group — which skews the Wulff construction.
   * Prefer `minInterplanarSpacing`.
   */
  numSurfaceEnergies: number;
  /**
   * Compute surface energies for every face with interplanar spacing at least
   * this (Angstrom). Takes precedence over `numSurfaceEnergies`.
   */
  minInterplanarSpacing: number;
  delete(): void;
}

export interface CrystalGrowthConfigConstructor {
  new(): CrystalGrowthConfig;
}

/** Per symmetry-unique molecule. Energies in kJ/mol. */
export interface CrystalGrowthMoleculeResult {
  totalEnergy: number;
  crystalEnergy: number;
  interactionEnergy: number;
  solutionTerm: number;
}

/** Miller indices, as [h, k, l]. */
export type HKL = [number, number, number];

export interface MorphologyFacet {
  hkl: HKL;
  /** Surface energy, J/m^2. */
  gamma: number;
  /** Facet area as a fraction of the total. */
  area: number;
}

export interface MorphologyEdge {
  hklA: HKL;
  hklB: HKL;
  length: number;
  lineTension: number;
}

export interface MorphologyCorner {
  hkls: HKL[];
  count: number;
  epsilon: number;
}

/** One point on the particle size sweep. */
export interface MorphologySample {
  sizeScale: number;
  nMolecules: number;
  eExcess: number;
  eSurface: number;
  eEdge: number;
  eCorner: number;
  eSurfaceAnalytic: number;
  area: number;
  edgeLength: number;
  nCorners: number;
}

export interface Morphology {
  shape: string;
  muBulk: number;
  molecularVolume: number;
  facets: MorphologyFacet[];
  edges: MorphologyEdge[];
  corners: MorphologyCorner[];
  samples: MorphologySample[];
}

export interface CrystalGrowthResult {
  moleculeResults: CrystalGrowthMoleculeResult[];
  /** Present only when `computeMorphology` was set. */
  morphology?: Morphology;
}

/**
 * Settings for an openCOSMO-RS solvation free energy. Native object; call
 * `delete()` when finished.
 */
export interface CosmoRSSettings {
  method: string;
  basis: string;
  pureSpherical: boolean;
  /** Solvent probe radius used to build the cavity, Angstrom. */
  probeRadius: number;
  /** Lebedev order per atom for the cavity. */
  angularPoints: number;
  constrainCharge: boolean;
  temperature: number;
  /**
   * Liquid-phase volume per solute molecule, Angstrom^3, for the
   * reference-state term. Non-positive drops that term, which takes the
   * total off any absolute scale.
   */
  liquidVolume: number;
  /** Rings in the solute; negative counts them from the bond graph. */
  numRings: number;
  delete(): void;
}

export interface CosmoRSSettingsConstructor {
  new(): CosmoRSSettings;
}

/** The openCOSMO-RS terms, each in kJ/mol. */
export interface CosmoRSEnergy {
  /** Gas to ideal conductor. */
  dielectric: number;
  /** RT ln(gamma_res). */
  residual: number;
  /** RT ln(gamma_comb). */
  combinatorial: number;
  /** van der Waals surface term, -sum_a tau_a A_a. */
  vdw: number;
  /** -omega_ring n_ring. */
  ring: number;
  /** -RT ln(v_gas/v_liquid). */
  referenceState: number;
  /** Fitted intercept. */
  eta: number;
  total: number;
}

export interface CosmoRSSolvationResult {
  energy: CosmoRSEnergy;
  /** Angstrom^2. */
  cavityArea: number;
  /** Angstrom^3. */
  cavityVolume: number;
  /** Rings used, whether given or counted. */
  numRings: number;
  /** The solvation free energy, kJ/mol. */
  total: number;
}

export interface OCCModule {
  // Math types
  Vec3: typeof Vec3;
  Mat3N: typeof Mat3N;
  IVec: typeof IVec;
  Vec: typeof Vec;
  Mat: typeof Mat;
  
  // Core types
  Element: typeof Element;
  Atom: typeof Atom;
  PointCharge: typeof PointCharge;
  Molecule: typeof Molecule;
  Dimer: typeof Dimer;
  MolecularPointGroup: typeof MolecularPointGroup;
  
  // Enums
  Origin: typeof Origin;
  PointGroup: typeof PointGroup;
  LogLevel: typeof LogLevel;
  
  // QM types
  AOBasis: typeof AOBasis;
  MolecularOrbitals: typeof MolecularOrbitals;
  HartreeFock: typeof HartreeFock;
  SCFConvergenceSettings: typeof SCFConvergenceSettings;
  HartreeFockSCF: typeof HartreeFockSCF;
  PointChargePotential: typeof PointChargePotential;
  WolfPointChargePotential: typeof WolfPointChargePotential;
  VectorPointCharge: typeof VectorPointCharge;
  VectorDouble: typeof VectorDouble;
  
  // Utility functions
  eemPartialCharges(atomicNumbers: IVec, positions: Mat3N, charge?: number): Vec;
  eeqPartialCharges(atomicNumbers: IVec, positions: Mat3N, charge?: number): Vec;
  eeqCoordinationNumbers(atomicNumbers: IVec, positions: Mat3N): Vec;
  
  // Data directory functions
  setDataDirectory(path: string): void;
  getDataDirectory(): string;
  
  // Logging functions
  setLogLevel(level: number): void;
  setLogLevelString(level: string): void;
  registerLogCallback(callback: LogCallback): void;
  clearLogCallbacks(): void;
  getBufferedLogs(): LogEntry[];
  clearLogBuffer(): void;
  setLogBuffering(enable: boolean): void;
  setLogFile(filename: string): void;
  
  // Direct logging
  logTrace(message: string): void;
  logDebug(message: string): void;
  logInfo(message: string): void;
  logWarn(message: string): void;
  logError(message: string): void;
  logCritical(message: string): void;
  
  // Other utilities
  setNumThreads(n: number): void;
  version: string;
  
  // Isosurface types
  Cube: typeof Cube;
  SurfaceKind: typeof SurfaceKind;
  PropertyKind: typeof PropertyKind;
  OrbitalIndex: typeof OrbitalIndex;
  IsosurfaceParameters: typeof IsosurfaceParameters;
  Isosurface: typeof Isosurface;
  IsosurfaceCalculator: typeof IsosurfaceCalculator;
  
  // Isosurface helper functions
  generateElectronDensityIsosurface(
    wfn: Wavefunction,
    isovalue: number,
    separation: number
  ): MeshData;
  
  generatePromoleculeDensityIsosurface(
    mol: Molecule,
    isovalue: number,
    separation: number
  ): MeshData;
  
  // JSON export
  isosurfaceToJSON(surf: Isosurface): string;

  // Crystal growth
  CrystalGrowthConfig: CrystalGrowthConfigConstructor;
  calculateCrystalGrowthEnergies(config: CrystalGrowthConfig): CrystalGrowthResult;

  // COSMO-RS solvation
  CosmoRSSettings: CosmoRSSettingsConstructor;
  cosmoRsSolvationFreeEnergy(
    solute: Molecule,
    solvent: string,
    settings: CosmoRSSettings
  ): CosmoRSSolvationResult;
  cosmoRsSolvationFreeEnergyInSolventGeometry(
    solute: Molecule,
    solvent: Molecule,
    settings: CosmoRSSettings
  ): CosmoRSSolvationResult;
  /** Solvent names with a cached segment ensemble, sorted. */
  availableCosmoRsSolvents(): VectorString;
}

export interface LoadOptions {
  wasmPath?: string;
  env?: Record<string, unknown>;
}

export declare function loadOCC(options?: LoadOptions): Promise<OCCModule>;
export declare function moleculeFromXYZ(xyzString: string): Promise<Molecule>;
export declare function createMolecule(atomicNumbers: number[], positions: number[][]): Promise<Molecule>;

export declare const Elements: Record<string, number>;
export declare const BasisSets: Record<string, string>;
export declare const Module: OCCModule;

// DMA functionality exports
export {
  Mult,
  DMASettings,
  DMAResult as NativeDMAResult,
  DMASites,
  DMACalculator,
  DMAOptions,
  MultipoleComponents,
  DMAConfig,
  DMAResult,
  calculateDMA,
  generatePunchFile
} from './dma.d.ts';

// ============================================================================
// Crystal energy (mults module)
// ============================================================================

export interface SiteMultipoles {
  charge: number;
  maxRank(): number;
  toFlat(): number[];
}

export interface MoleculeSite {
  label: string;
  element: string;
  type: string;
  position(): number[];
  multipoles: SiteMultipoles;
}

export interface MoleculeType {
  name: string;
  sites: MoleculeSite[];
}

export interface BuckinghamPair {
  A: number;
  rho: number;
  C6: number;
}

export interface Potentials {
  cutoff: number;
}

export interface Settings {
  ewaldAccuracy: number;
  useEwald: boolean;
  pressureGpa: number;
}

export interface IndependentMolecule {
  type: string;
  parity: number;
  translation(): number[];
  orientation(): number[];
}

export interface Basis {
  potentials: Potentials;
  settings: Settings;
}

export interface CrystalData {
  a: number;
  b: number;
  c: number;
  alpha: number;
  beta: number;
  gamma: number;
  spaceGroup: string;
}

export interface ReferenceEnergies {
  total: number;
}

export interface StructureInput {
  title: string;
  basis: Basis;
  crystal: CrystalData;
  reference: ReferenceEnergies;
  hasCrystal(): boolean;
}

export interface MoleculeState {
  parity: number;
  position(): number[];
  angleAxis(): number[];
}

export interface CrystalEnergyResult {
  totalEnergy: number;
  electrostaticEnergy: number;
  repulsionDispersion: number;
}

export interface CrystalEnergySetup {
  cutoffRadius: number;
  useEwald: boolean;
  ewaldAccuracy: number;
  maxInteractionOrder: number;
}

export interface CrystalEnergy {
  compute(states: MoleculeState[]): CrystalEnergyResult;
  computeEnergy(states: MoleculeState[]): number;
  initialStates(): MoleculeState[];
  numMolecules(): number;
  numSites(): number;
}

export interface CrystalOptimizerSettings {
  method: number;
  gradientTolerance: number;
  energyTolerance: number;
  maxIterations: number;
  forceField: number;
  optimizeCell: boolean;
  useEwald: boolean;
  externalPressureGpa: number;
  /** false: P1, every molecule free */
  useSymmetry: boolean;
  /** Angstrom over which pair interactions switch off below the cutoff (0: hard cutoffs) */
  switchWidth: number;
  /** Angstrom the neighbour list reaches beyond the cutoff */
  neighborSkin: number;
}

export interface CrystalOptimizerResult {
  finalEnergy: number;
  electrostaticEnergy: number;
  repulsionDispersionEnergy: number;
  initialEnergy: number;
  iterations: number;
  converged: boolean;
  terminationReason: string;
  finalStates: MoleculeState[];
}

export interface CrystalOptimizer {
  optimize(): CrystalOptimizerResult;
  numParameters(): number;
  states(): MoleculeState[];
  initialStates(): MoleculeState[];
  settings(): CrystalOptimizerSettings;
  energyCalculator(): CrystalEnergy;
}

// Body-frame rigid molecule (multipole sites + atoms + placement)
export interface RigidMoleculeSite {
  position(): number[];
  multipole: import('./dma.d.ts').Mult;
  atomIndex: number;
  shortRangeType: number;
}

export interface RigidMoleculeAtom {
  atomicNumber: number;
  position(): number[];
}

export interface RigidMolecule {
  parity: number;
  com(): number[];
  angleAxis(): number[];
  sites(): RigidMoleculeSite[];
  atoms(): RigidMoleculeAtom[];
}

// Options for multipole computation from a Crystal (runs SCF + DMA).
export interface MultipoleConfig {
  method: string;
  basisSet: string;
  basename: string;
  maxRank: number;
}

// Module-level functions
export function readStructureJson(path: string): StructureInput;
export function writeStructureJson(path: string, input: StructureInput): void;
// Write molecule types + multipoles + pair potentials + settings to JSON (no
// crystal block). Name is chosen to avoid confusion with GTO basis sets.
export function writeForceFieldJson(path: string, basis: Basis, title?: string): void;
export function isStructureFormat(path: string): boolean;
export function fromStructureInput(si: StructureInput): CrystalEnergySetup;
export function toStructureInput(setup: CrystalEnergySetup, title?: string): StructureInput;
// Opaque handle for the native Crystal class. The Crystal bindings live in a
// separate module and are not typed here yet — treat this as a nominal alias.
export type Crystal = unknown;

// Full pipeline: Crystal -> SCF -> DMA -> CrystalEnergySetup.
export function fromCrystal(crystal: Crystal, config?: MultipoleConfig): CrystalEnergySetup;

// Crystal growth and COSMO-RS solvation. These own the native config handle,
// so the caller never has to delete() one.
export declare function calculateCrystalGrowth(
  options: Partial<Omit<CrystalGrowthConfig, 'delete' | 'dmaReference'>> & {
    /** CIF text, staged into the module filesystem for the run. */
    cif?: string;
  }
): Promise<CrystalGrowthResult>;
export declare function cosmoRsSolvation(
  solute: Molecule,
  solvent: string | Molecule,
  options?: Partial<Omit<CosmoRSSettings, 'delete'>>
): Promise<CosmoRSSolvationResult>;
export declare function availableCosmoRsSolvents(): Promise<string[]>;
export function computeCrystalEnergy(jsonPath: string): CrystalEnergyResult;