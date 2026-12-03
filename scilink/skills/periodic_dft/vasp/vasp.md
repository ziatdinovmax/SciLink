---
description: VASP DFT input generation — INCAR parameter selection (functional, smearing, spin polarization, parallelization) and KPOINTS conventions for metals, semiconductors, slabs, molecules, and NEB calculations.
outputs:
  dft_output: [vasprun.xml, outcar]
# Engine-native coordinate file: VASP reads the structure from a separate POSCAR.
# The agent writes it deterministically (via ASE, format below) from the generated
# coordinates, so the LLM never transcribes positions and the file is guaranteed.
structure_file: POSCAR
structure_format: vasp
# Multi-step runs: a relaxation writes its final geometry to CONTCAR. Declaring it
# lets the agent split a calculation into phases (relax -> frequencies / elastic
# constants); the pipeline copies CONTCAR into the next phase's POSCAR. A phase's
# main outputs are kept per phase (phase_logs/), since phases share a run folder.
final_structure_file: CONTCAR
phase_outputs: [OUTCAR, OSZICAR, vasprun.xml, INCAR, KPOINTS, POSCAR, CONTCAR]
# Pseudopotentials are an agent choice grounded in the local library (#786): the
# agent picks a variant per element (Materials Project default unless it states a
# reason), and prepare_pseudopotentials.sh assembles POTCAR from $VASP_PP_PATH on
# the execution host before VASP runs. Hooks: vasp_pseudopotentials.py.
pseudopotentials:
  library_env: VASP_PP_PATH
  spec_file: POTCAR.spec
  prep_script: prepare_pseudopotentials.sh
  assembled_file: POTCAR
detect:
  binaries: [vasp_std, vasp_gam, vasp_ncl, vasp]
  env_vars: [VASP_HOME, VASP_DIR]
  python_modules: []
  guidance: |
    VASP ships several binaries flavored by k-point sampling:
    vasp_std (general k-points), vasp_gam (gamma-only, fastest for
    large cells), vasp_ncl (noncollinear / spin-orbit). Some sites
    install them under $VASP_HOME/<flavor> or $VASP_DIR/bin/. On
    HPC clusters with Lmod or similar, the binary may only be on
    $PATH after `module load vasp/<version>`. Detection should
    consider any of the above as a positive hit.
# Numerical parameters whose value must be converged before a result is
# trustworthy. The engine-neutral convergence sweep reads this block, runs each
# ladder (least->most accurate order) as a fan-out via the skill hooks
# set_convergence_param / read_convergence_observable, and adopts the cheapest
# setting past which the observable stops changing within tolerance.
convergence:
  - parameter: ENCUT
    ladder: [300, 400, 500, 600, 700]     # eV
    direction: ascending                   # higher ENCUT = more accurate; floor the
                                           # ladder at (>=) the base deck's ENCUT so the
                                           # sweep never adopts below the validated
                                           # 1.3x-ENMAX minimum (see Quality checks below)
    skip_without_floor: true               # if the deck leaves ENCUT unset there is no
                                           # safe floor (the 300 eV rung may be < ENMAX),
                                           # so skip the sweep rather than run it blind
    observable: energy_per_atom           # eV/atom
    tolerance: 0.001
  - parameter: k-points
    ladder: [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1]  # KSPACING Å^-1, descending = denser
    direction: descending                  # smaller KSPACING = more accurate; floor the
                                           # ladder at (<=) the base deck's KSPACING
    observable: energy_per_atom           # eV/atom
    tolerance: 0.005                       # judge at the meaningful energy scale (~few
                                           # meV); a metal's k-sampling wobbles sub-5-meV
                                           # even at dense meshes, and the properties the
                                           # benchmark scores need far less than 1 meV
---
# VASP Input Generation Skill

## overview

Density Functional Theory (DFT) calculations using the Vienna Ab initio
Simulation Package (VASP). This skill covers INCAR parameter selection
and KPOINTS generation for metallic systems, surfaces, molecules,
and transition state calculations. The goal is to produce input files
that are physically correct, computationally efficient, and consistent
with standard practices in the computational materials science literature.

## planning

**Functional selection:** The GGA tag in the INCAR controls which
pseudopotential directory ASE uses. This is critical:
- GGA = PE means PBE functional, ASE looks in potpaw_PBE/
- GGA = 91 means PW91 functional, ASE looks in potpaw_GGA/
- No GGA tag means LDA, ASE looks in potpaw/
ALWAYS include the GGA tag explicitly. Omitting it when PBE potentials
are intended causes a fatal "No pseudopotential" error because ASE
searches the wrong directory.

**Pseudopotentials (POTCAR):** You are given the recommended variant for each
element (Materials Project set) and, when the library is readable, the variants
installed with their valence (ZVAL) and ENMAX. Keep the recommended variant unless
the physics calls for another, and say why when you deviate: semicore `_pv`/`_sv`
for high pressure, short bonds, magnetism in early transition metals, or GW;
`_h` (hard) variants for very short bonds; `_GW` sets only for GW. Set ENCUT
from the ENMAX of the variants actually used (>= 1.3 x the largest). Do not
emit POTCAR or POTCAR.spec yourself — they are written from your choice.

**System identification:** Before choosing parameters, identify the system:
1. Is it a metal, semiconductor, insulator, or molecule?
2. Is it bulk, a surface slab, or an isolated molecule/cluster?
3. Does it contain magnetic elements (Ni, Fe, Co, Mn, Cr)?
4. Does it contain hydrogen (requires adequate ENCUT)?
5. Is it a relaxation, single-point, NEB, or MD calculation?

<!-- phases -->
**Multi-step calculations (phases):** One VASP run has one IBRION, so it
cannot relax a structure and then compute a property that needs the relaxed
geometry. When the request needs that, return `phases` instead of a single
deck: first a relaxation, then the property run on its result. Typical cases:
- Vibrational frequencies (e.g. an adsorbate stretch): relax (IBRION = 2),
  then finite differences (IBRION = 5, NFREE = 2, POTIM = 0.015). IBRION = 5
  displaces only atoms free to move: the structure's selective-dynamics flags
  (e.g. frozen bottom layers) carry through CONTCAR, so the cost scales with
  the number of free atoms. Leave NCORE and NPAR out of this run (see
  Parallelization).
- Elastic constants / bulk modulus: relax the cell (ISIF = 3), then the strain
  run (IBRION = 6, ISIF = 3) on the relaxed cell; residual stress biases the
  elastic tensor. Leave NCORE and NPAR out of the strain run (see
  Parallelization).
Chains longer than two are fine when each step needs the one before, e.g.
relax -> self-consistent run (LCHARG = .TRUE.) -> band structure (ICHARG = 11
reads that charge density; phases share one folder, so CHGCAR and WAVECAR stay
available to later phases). VASP reads a WAVECAR it finds: set ISTART = 0 in a
phase whose k-mesh or ENCUT differs from the run that wrote it (the band
structure phase), or LWAVE = .FALSE. in the run before it. Every phase after the first starts from the
previous phase's final geometry automatically (CONTCAR -> POSCAR): do not write
a POSCAR for any of them. Each phase is otherwise a
complete deck (INCAR, KPOINTS) with settings consistent with the first (same
functional, ENCUT, smearing, spin). Use a single deck whenever one run can
answer the request (a lattice constant from ISIF = 3, a relaxed geometry, a
static band gap, a work function from a relaxation that writes LVHAR).
<!-- /phases -->

**Smearing:** The choice of ISMEAR is dictated primarily by the
system type, NOT by whether the calculation is static or a
relaxation. The system type rule comes first; the
"tetrahedron-for-accurate-energies" exception applies only to
insulators.

- Metals and metallic surfaces: ISMEAR = 1 or 2 (Methfessel-Paxton),
  SIGMA = 0.1-0.2 eV. This is the right choice for metals in BOTH
  static SCF and relaxation calculations. Check that the entropy
  term T*S is less than 1 meV/atom in the OUTCAR. Do NOT default to
  ISMEAR = -5 for metals just because the calculation is static --
  tetrahedron is brittle for metals (sensitive to k-mesh symmetry,
  problems at Gamma) and is only worth the cost when you are
  specifically computing tetrahedron-method DOS or band-structure
  data on a fully-converged k-mesh.
- Semiconductors and insulators (relaxations): ISMEAR = 0 (Gaussian),
  SIGMA = 0.05 eV.
- Semiconductors and insulators (static, NSW = 0): ISMEAR = -5
  (tetrahedron with Blochl corrections) is preferred for accurate
  total energies and DOS. ISMEAR = 0 is also acceptable.
- Molecules in a box: ISMEAR = 0 (Gaussian), SIGMA = 0.01-0.05 eV.

NEVER use ISMEAR = -5 for an ionic relaxation or MD run regardless
of system type -- it produces erratic forces and typically fails
to converge.

**Spin polarization:** Systems containing Ni, Fe, Co, Mn, or Cr MUST
use ISPIN = 2 with appropriate MAGMOM initial values. Common initial
MAGMOM values:
- Ni: 2.0 muB per atom
- Fe: 5.0 muB per atom
- Co: 3.0 muB per atom
- Mn: 5.0 muB per atom
- Cr: 3.0 muB per atom
- Non-magnetic elements: 0.0 muB per atom
Omitting ISPIN = 2 for magnetic systems will give incorrect energies,
wrong magnetic ground states, and unreliable forces.

## implementation

**CRITICAL: INCAR generation rules.** Always follow these:

1. ALWAYS include GGA tag explicitly (usually GGA = PE for PBE).
2. Set ENCUT >= 400 eV for systems containing hydrogen. The H POTCAR
   has a low default ENCUT, but accurate H binding energies require
   at least 400 eV. 450 eV is standard practice.
3. Use EDIFF = 1E-6 for production calculations. 1E-4 is acceptable
   only for initial rough relaxations.
4. Set EDIFFG = -0.01 to -0.03 eV/Ang for force-based convergence
   in relaxations. Negative values specify force convergence (preferred),
   positive values specify energy convergence.

**Surface slab calculations:**
- Use ISIF = 2 (relax ions, fix cell shape and volume). ISIF = 3 will
  relax the vacuum, collapsing the slab.
- K-points should be 1 in the direction perpendicular to the slab
  (the vacuum direction, usually z).
- Consider dipole corrections for asymmetric slabs: IDIPOL = 3,
  LDIPOL = .TRUE. Leave DIPOL out of a generated deck: it is filled in from the
  structure. Set it only for a deliberate centre, in FRACTIONAL coordinates.
  Turning the correction on in a later fix needs it too (0.5 0.5 z, z the slab's
  centre): without DIPOL the SCF of a non-orthorhombic slab can diverge. If the
  SCF is slow with the correction on: AMIN = 0.01, higher NELM.
- Use selective dynamics to fix bottom layers of the slab. At least
  half the slab layers should be fixed to represent bulk.

**Bulk calculations:**
- For equation of state or cell optimization: ISIF = 3 (relax everything)
  or ISIF = 7 (relax volume only).
- K-point density should give convergence to less than 1 meV/atom. Typical
  minimum: approximately 0.03 inverse Angstrom spacing in reciprocal space.

**Charge analysis (Bader):**
- Set LCHARG = .TRUE. and LAECHG = .TRUE. to write all-electron charge
  density files (AECCAR0, AECCAR2) needed for Bader analysis.
- NGXF, NGYF, NGZF can be increased for finer charge density grids
  (typically 2x the default FFT grid).

**NEB calculations:**
- IBRION = 3 (damped MD, required for VTST NEB)
- POTIM = 0 (for VTST tools) or a small value
- IMAGES = N (number of intermediate images, typically 4-8)
- LCLIMB = .TRUE. (climbing image NEB for accurate barrier)
- SPRING = -5 (negative value for nudged elastic band)
- NSW should be large enough for convergence (200-500)

**Parallelization:**
- NCORE = number of cores per orbital band (typically 4-8)
- KPAR = number of k-point groups (divide total cores by NCORE to
  estimate; must evenly divide the number of k-points)
- Do not set both NCORE and NPAR (they are reciprocals)
- Finite differences (IBRION = 5 or 6): leave out NCORE and NPAR; KPAR is fine. The
  displacements and strains can lower the symmetry, VASP then changes the
  k-points mid-run, and with NCORE or NPAR set it can stop, with symmetry on
  (ISYM > 0): "requested a change of the k-point set". The message names NPAR, but NCORE sets it: remove NCORE.
- For large systems (more than 200 atoms): consider LREAL = Auto
- For small systems (fewer than 20 atoms): LREAL = .FALSE. is safer

**K-points rules:**
- Bulk metals: Gamma-centered Monkhorst-Pack grid, density approximately 0.03 inverse Angstrom
- Surface slabs: Same in-plane density, 1 in vacuum direction
- Molecules in a box: Gamma point only (1 1 1)
- Hexagonal systems: Always use Gamma-centered grids (not standard MP)
- NEB: Usually reduce k-points vs single-point for computational cost

**INCAR template for metal surface relaxation:**

  GGA = PE
  ENCUT = 450
  PREC = Accurate
  EDIFF = 1E-6
  ISMEAR = 1
  SIGMA = 0.1
  LREAL = Auto
  ALGO = Normal
  IBRION = 2
  ISIF = 2
  NSW = 200
  EDIFFG = -0.01
  LORBIT = 11
  LCHARG = .TRUE.
  LWAVE = .FALSE.
  NCORE = 4
  KPAR = 2

**INCAR template for bulk equation of state:**

  GGA = PE
  ENCUT = 450
  PREC = Accurate
  EDIFF = 1E-6
  ISMEAR = 1
  SIGMA = 0.1
  ALGO = Normal
  IBRION = 2
  ISIF = 3
  NSW = 200
  EDIFFG = -0.01
  LORBIT = 11
  LWAVE = .FALSE.
  NCORE = 4
  KPAR = 2

**INCAR template for molecule in vacuum:**

  GGA = PE
  ENCUT = 450
  PREC = Accurate
  EDIFF = 1E-6
  ISMEAR = 0
  SIGMA = 0.01
  LREAL = .FALSE.
  ALGO = Normal
  IBRION = 2
  ISIF = 2
  NSW = 100
  EDIFFG = -0.01
  LWAVE = .FALSE.
  NCORE = 1
  KPAR = 1

## interpretation

Read a finished run against the calculation's intent, not just its exit
status — a run can exit cleanly and still be physically wrong.

**Convergence has two levels.** Electronic convergence (SCF reaches EDIFF)
must hold for any result; ionic convergence (forces below EDIFFG) must
also hold for a relaxation. Electronic non-convergence is disqualifying —
the energy is meaningless. Ionic non-convergence means the geometry is
still moving, so the energy is an upper bound, not the minimum.

**Distinguish "stopped" from "converged."** The most common false success
is a run that hit a ceiling and reported its last value: if the final
ionic step's SCF count sits at NELM, the SCF was truncated; if the ionic
step count equals NSW with forces still above |EDIFFG|, the relaxation ran
out of budget. Check forces against the intended threshold, not zero —
energy plateaus well before forces do, so a small energy change does not
imply a stationary point.

**Sanity-check the physics, not only the numerics.** The hardest failure
to catch is a converged run with the wrong setup: spin disabled on a
magnetic system, smearing wrong for the system class (metallic smearing
broadens an insulator's gap; tetrahedron smearing gives wrong relaxation
forces), or a final magnetic moment far from chemical expectation. When
the result contradicts what the system should physically do, distrust the
inputs before trusting the number.

**Error-pattern triage.** When a run fails, the log usually names the mode.
Map the symptom to the smallest input change and resubmit one change at a
time so the next failure stays diagnostic:

- *No pseudopotential / wrong POTCAR directory* — `GGA` tag missing or
  inconsistent with the potentials. Set `GGA = PE` (or the intended functional's tag).
- *`ZBRENT: fatal error`* — ionic step too large. Reduce `POTIM` (~0.1),
  switch to `IBRION = 1`, restart from CONTCAR.
- *`Sub-Space-Matrix is not hermitian`* — minimization instability. Use `ALGO = Normal`.
- *`BRMIX: very serious problems`* — charge mixing diverging. Reduce mixing
  (`AMIX = 0.1`, `BMIX = 0.01`) and raise `NELM`.
- *`ERROR RSPHER`* — real-space projection unstable. Set `LREAL = .FALSE.`.
- *`EDDDAV did not converge` / `EDDRMM`* — Davidson struggling. Use `ALGO = All`, raise `NELM`.
- *Highest band occupied / no empty bands* — too few bands. Increase `NBANDS` (~+50%).
- *SCF not achieved within NELM* — raise `NELM`, switch to `ALGO = All`; if it
  recurs, revisit smearing and mixing.

Escalate (looser mixing, more bands, different algorithm) only when the
first targeted fix does not resolve the named failure.

## validation

**Pre-submit syntax check (engine-native, no LLM):**

VASP accepts unknown INCAR keys silently — a one-letter typo such as
`ISPN = 2` instead of `ISPIN = 2` disables spin polarisation and
produces a physics-wrong result that converges by every other metric.
Before submission, `PeriodicDFTAgent` runs the generated INCAR through
`scilink.agents.sim_agents.vasp_input_validator.check_incar_syntax`
(pymatgen's `Incar.check_params()`). High-confidence typos are
auto-renamed to the closest valid tag; low-confidence matches are
returned for downstream LLM review. The fix payload is recorded under
`result["syntax_check"]` so the caller can log what was changed.

This is the VASP instance of an engine-neutral contract:
`<engine>_input_validator.check_syntax(content) -> List[issue]`. Don't
add tag-spelling guidance to LLM prompts — the pymatgen check is the
canonical authority, and the LLM should reason about physics, not
syntax.

**Quality checks for generated INCAR files:**

- GGA tag MUST be present and match the intended functional. Its absence
  is the single most common cause of POTCAR lookup failures.
- ENCUT must be at least 1.3x the maximum ENMAX in any POTCAR used. For
  systems with H, this means at least 400 eV minimum.
- ISMEAR must match the system type. Metals: 1 or 2 (MP) for both
  static and relaxation calcs -- do not switch to -5 just because
  NSW = 0. Molecules and semiconductor relaxations: 0 (Gaussian).
  Static (NSW = 0) insulators: -5 (tetrahedron) preferred for
  accurate energies, 0 also acceptable.
- ISIF must match the calculation type: 2 for slabs, 3 for bulk
  cell optimization, 0 for fixed-cell single points.
- ISPIN = 2 must be present for any system containing Ni, Fe, Co, Mn, Cr.
  MAGMOM must also be set with chemically reasonable initial values.
- For slabs: k-points must be 1 in the vacuum direction.
- For molecules: k-points must be 1 1 1 (Gamma only).
- NSW must be greater than 0 for relaxations, NSW = 0 for single-point calculations.
- LCHARG and LAECHG must be .TRUE. if Bader analysis is requested.
- NCORE and KPAR should be set for efficient parallelization, except with
  IBRION = 5 or 6 (leave out NCORE and NPAR; KPAR is fine).
- Check for contradictory settings: for example ISMEAR = -5 with NSW > 0,
  or ISIF = 3 with a slab geometry.

Post-run error diagnosis and the corresponding INCAR fixes live in the
`interpretation` section — those apply after a run has failed, whereas
the checks here apply to inputs before submission.
