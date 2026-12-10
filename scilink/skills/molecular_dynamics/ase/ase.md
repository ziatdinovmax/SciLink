---
description: ASE MD / relaxation runner for a deployed MLIP potential — executes a generated Python driver script (run_md.py / run_relax.py) for systems (e.g. metals) that have no classical force field. The universal MLIP execution path, not a general-purpose classical MD engine.
outputs:
  trajectory: [traj]
  thermo_log: [thermo.log]
inputs:
  deck: ["run_md.py", "run_relax.py"]
# ase is the universal MLIP *execution* path — a Python driver injected for the
# MLIP-only audience and re-pointed to when potential selection picks an MLIP
# after routing (issue #429) — NOT a routable, user-selectable MD engine. So it
# carries no `detect:` block: it is not an installed engine for AvailableSoftware
# to discover (a `detect: python_modules:[ase]` would make an MLIP-only machine
# report a classical force field could run, overriding the model's MLIP pick),
# and `routable: false` keeps it out of the router's candidate set. Discovery and
# routing both key off these, so there is one place — here — that marks ase
# special. Everyday molecular systems still route to lammps / gromacs.
routable: false
health:
  # Gross physical-sanity band for a finished ASE MD run — a tripwire for a
  # non-physical result (e.g. a thermostat that ran away), NOT an accuracy
  # check. The ASE MD driver logs temperature, energies, volume and pressure
  # (see _ase_runner.py); only `temperature` has a band that holds for any
  # system, so only it is declared here. Keep the bounds loose: only a genuinely
  # broken run should trip them. Accuracy is judged downstream against a
  # reference, never here. Read by the `read_health_observable` hook.
  - observable: temperature
    units: K                  # the units the band (and the reader) are in
    min: 1.0                  # a dead / frozen run; a real MD setpoint is >> 1 K
    max: 50000.0              # a thermostat blow-up; far above any physical setpoint
---

## Overview

ASE (the Atomic Simulation Environment) is used here as a backend-agnostic
driver for a *deployed MLIP potential*. SciLink's ASE runner
(`scilink/agents/sim_agents/_ase_runner.py`) emits a single, self-contained
Python script that reads a structure, attaches the potential's ASE calculator,
and runs either molecular dynamics or a geometry + cell relaxation. One template
covers every MLIP backend (MACE, CHGNet, NequIP, …); the only backend-specific
parts are data on the deployed potential's calculator spec.

Key characteristics:
- Input: a generated Python script (`run_md.py` for MD, `run_relax.py` for
  relaxation). There is no separate engine input deck.
- Launched as `<python> <script>` — no external engine binary. The run uses the
  same Python environment SciLink runs in, so the MLIP backend the script
  imports is the one that is installed.
- MD removes the outputs of an earlier run, relaxes the positions at fixed cell
  (one `minimization:` line on stdout), then
  equilibrates (`thermo_equil.log`, no trajectory) when asked, then runs
  production.
- MD output: an ASE trajectory (`traj.traj`) plus a thermo log (`thermo.log`),
  both production only, with a
  `# step time(ps) PE(eV) KE(eV) T(K) V(A3) P(bar)` header. `P` is nan when the
  potential gives no stress. Stdout has about 40 of these rows, labelled `equil`
  or `prod`, and at the end one `summary` line per stage (mean and standard
  deviation over its second half).
- Relaxation output: a relaxed structure (`relaxed.xyz`) plus `relax_result.json`
  carrying `lattice_constant_A`, `final_energy_eV`, and `converged`.

## When this engine is used

This is the execution surface for the MLIP path. The router does not pick "ase"
for an ordinary system — it picks a scale (`molecular_dynamics`) and a classical
engine (lammps / gromacs) where one is available. The potential-selection step,
which runs *after* routing once the structure and species are known, decides
whether the interatomic potential is a classical force field or an MLIP. When it
chooses an MLIP, input generation runs the ASE path and the pipeline re-points
execution (the health gate, the RunCritic grounding, and the launch command) at
this bundle. The router only injects "ase" directly for an MLIP-only audience
(e.g. a `mace-torch` install with no classical MD engine on the machine).

## Health gate

The `health:` block above declares a single, loose temperature band. It is a
gross physical-sanity tripwire — a run whose temperature settled near zero (a
dead/frozen system) or exploded to tens of thousands of kelvin (a thermostat
instability) is non-physical regardless of the research goal. It is NOT an
accuracy check: whether a 300 K setpoint equilibrated to 298 vs 305 K is a
question answered downstream against a reference, never here. The reader serves
only temperature and the energies; a request for any other observable returns
`None` so the gate skips it rather than fabricating a verdict.

## Validation

Review the script as the run it will do, against the request:
- Conditions: the script's `temperature_K`, pressure (`pressure_au`) and the total
  time (`dyn.run(steps)` x time step, equilibration plus production) must match
  the request. 300 K / 1 ps for another request is an error.
- Task: a relaxation, lattice-constant or minimum-energy request needs
  `run_relax.py`, not MD. `RELAX_CELL` must be True for a lattice constant.
- Ensemble: a density or volume at a pressure needs NPT (`IsotropicMTKNPT`, or
  `MTKNPT` for a non-cubic crystal). A slab with vacuum, a molecule in an empty
  box, or frozen atoms must keep the cell (Langevin NVT).
- Time step: at most 0.5 fs with hydrogen, 1-2 fs for light elements without
  hydrogen, up to about 5 fs for heavy metals.
- Length: 1 ps gives no diffusion coefficient, density or coordination number.
  Diffusion needs the mean-square displacement to become linear (typically
  100 ps or more in a liquid); density and structure need tens of ps after
  equilibration.
- The minimization before MD moves positions only; it must not change the cell.
- The potential's reference functional limits accuracy; that is not a script
  error.

## Interpretation

Judge the run from stdout (the `minimization:` line, the `equil` / `prod` rows and
the `summary` lines) or, in full, `thermo.log` (production) and
`thermo_equil.log` (if any):
- Temperature: the production mean must sit at the setpoint (within about 5 %
  for a few hundred atoms). Temperature still falling or rising through
  production means equilibration was too short. Several hundred K above the
  setpoint at the start means the structure was not relaxed.
- Energy: potential energy must be flat in production. A large drop during
  minimization is normal for a packed box; "step limit reached" is a warning,
  not a failure, if the temperature then behaves.
- NPT: volume must be stationary. Instantaneous pressure fluctuates by thousands
  of bar in a small box; compare its average with the target, not single rows.
  With a fixed cell the pressure need not match any target.
- Length: a run shorter than the request, or too short for the requested
  quantity, is `needs_fixes` even when it finished cleanly. Fix it by changing
  the steps in the script, keeping the rest.
- Relaxation: `relax_result.json` must say `converged: true`. `cell_relaxed` says
  which cell directions moved; `lattice_constant_A` is the length of the first
  cell vector of the cell given, which is the lattice constant only for a
  conventional cell.
- The script removes its outputs when it starts, so every file is from this run.
  `thermo_equil.log` without `thermo.log` means the run stopped during
  equilibration; neither, during loading or minimization; `thermo.log` but no
  `summary production` line on stdout, during production. A relaxation without
  `relax_result.json` did not finish.
