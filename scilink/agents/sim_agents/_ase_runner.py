"""
ASE runner — emits runnable Python scripts that drive any
``DeployedPotential`` through ASE, for either molecular dynamics
(``task="md"``) or geometry + cell relaxation (``task="relax"``).

This is MD-orchestration code owned by MDSimulationAgent, not an
MLIP concern — which is why it lives next to the agent and the
``DeployedPotential`` contract rather than under ``skills/_shared/``.

One template covers every MLIP backend. The only backend-specific
parts of an ASE script are the calculator import line, the
calculator-construction expression, and the device env var — all
three are data on ``potential.ase_calculator`` (an
``ASECalculatorSpec``). Adding a backend is declaring that spec in
the backend's deploy function; it never means writing a new script
generator here.
"""

import inspect
import logging
import math
import os
from typing import Any, Dict, Optional

from ._mlip_run_plan import cell_limits, read_atoms
from ._potential import DeployedPotential
from ...skills._shared.lammps_types import DEFAULT_ISOTOPE_WINDOW, DEFAULT_MASS_TOLERANCE

logger = logging.getLogger(__name__)

# The positions-only minimization before MD: enough to remove packing energy,
# capped so a large box does not spend its run time here.
MIN_FMAX = 0.1     # eV/A
MIN_STEPS = 200
# Langevin friction. Equilibration couples strongly (100 fs): the relaxed start
# has no thermal potential energy, so half the kinetic energy must be supplied
# again. Production keeps the weak coupling.
EQUIL_FRICTION = "0.01 / units.fs"
FRICTION = "0.01"
STDOUT_ROWS = 40   # thermo rows printed over the whole run (thermo.log has all)


def generate_ase_script(
    potential: DeployedPotential,
    working_dir: str,
    structure_file: str = "system.data",
    task: str = "md",
    timestep: float = 1.0,
    temperature: float = 300.0,
    pressure: Optional[float] = None,
    n_steps: int = 1000,
    output_interval: int = 50,
    device: Optional[str] = None,
    fmax: float = 0.02,
    equil_steps: int = 0,
    barostat: str = "isotropic",
    relax_cell: bool = True,
    type_elements: Optional[Dict[Any, str]] = None,
    atom_style: Optional[str] = None,
    mass_tolerance: float = DEFAULT_MASS_TOLERANCE,
    isotope_window: float = DEFAULT_ISOTOPE_WINDOW,
) -> str:
    """
    Write a runnable ASE driver script (``run_md.py`` for MD,
    ``run_relax.py`` for relaxation) into ``working_dir`` and return
    its path.

    Parameters
    ----------
    potential:
        The deployed potential to drive. Its ``ase_calculator`` spec
        supplies the import + construction; the rest of the script is
        backend-agnostic.
    structure_file:
        Path the generated script reads at run time. Accepts any
        ASE-readable format (CIF, XYZ, EXTXYZ, POSCAR, PDB, …) as
        well as LAMMPS data files (.data/.lammps/.lmp).
    task:
        ``"md"`` — a positions-only minimization (so a packed start does
        not overheat), MaxwellBoltzmann init, ``equil_steps`` of
        equilibration (strongly coupled when NVT; logged to
        ``thermo_equil.log``, no trajectory), then
        ``n_steps`` of Langevin (NVT) or MTK (NPT, when ``pressure`` is given)
        dynamics, writing a trajectory + thermo log. A structure with vacuum,
        a non-periodic direction or frozen atoms keeps its cell (NVT).
        ``"relax"`` — BFGS geometry optimization, with the cell
        (FrechetCellFilter) when ``relax_cell``; a vacuum axis is never
        relaxed. ``pressure`` / ``n_steps`` (as a step cap) still apply where
        meaningful; ``fmax`` is the force convergence threshold.
    device:
        ``None`` picks cuda when the run machine has it, else cpu. The
        backend's device environment variable always wins.
    type_elements:
        For a LAMMPS data file, ``{type: element}`` for atom types its
        masses cannot tell (a deuterated "HW", a coarse-grained bead);
        applied on top of the file's readings, checked against the file,
        and written into the script. See ``_shared/lammps_types``.
    atom_style, mass_tolerance, isotope_window:
        Passed to the data-file reader (``inspect_lammps_data``);
        ``atom_style`` is also what the script passes ASE.
    """
    if task not in ("md", "relax"):
        raise ValueError(f"task must be 'md' or 'relax', got {task!r}")

    spec = potential.ase_calculator
    el_repr = ", ".join(repr(e) for e in potential.elements)
    # The generated script reads the structure by basename (the file is staged
    # into the run dir next to the script); the caller may pass any path.
    struct_basename = os.path.basename(structure_file)
    # For LAMMPS data, resolve each atom type's element now, from the data
    # file's Masses section (a label is used only if its element's mass
    # agrees), and write the map into the script. ASE's own nearest-mass
    # guess can mislabel (a labelled "59.0 # Ni" reads as Co) and has no
    # answer without masses. Also pass ASE an atom style when the file has no
    # "# <style>" header and ASE cannot guess it.
    from ...skills._shared.structure_io import is_lammps_data, inspect_lammps_data
    if is_lammps_data(structure_file) and os.path.isfile(structure_file):
        info = inspect_lammps_data(structure_file, type_elements=type_elements,
                                   atom_style=atom_style,
                                   mass_tolerance=mass_tolerance,
                                   isotope_window=isotope_window)
        if info["type_elements"] is None and not (
                info["n_types"] == 1 and len(potential.elements) == 1):
            raise ValueError(
                f"Cannot tell which element each atom type is "
                f"({info['problem']}).")
        if info["atoms_error"]:
            # The script would die inside ASE with a generic error; say why now.
            raise ValueError(f"Cannot read the atoms ({info['problem']}).")
        type_elements, atom_style = info["type_elements"], info["atom_style"]
    elif is_lammps_data(structure_file):
        # Not readable now: only the caller's type_elements (written in as
        # given) can map types; without it the script refuses a multi-type file.
        from ...skills._shared.lammps_types import check_type_elements
        type_elements = check_type_elements(type_elements) or None
        if not type_elements:
            logger.warning(
                f"{structure_file} is not readable now, so its atom types "
                f"cannot be mapped to elements; the script will refuse a "
                f"multi-type file. Pass type_elements to map them.")
    else:
        type_elements = atom_style = None

    if device is None:
        device_block = (
            "\n\ndef _default_device():\n"
            "    try:\n"
            "        import torch\n"
            "        return 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "    except ImportError:\n"
            "        return 'cpu'\n\n\n"
            f"DEVICE = os.environ.get({spec.device_env_var!r}) or _default_device()\n")
    else:
        device_block = f"DEVICE = os.environ.get({spec.device_env_var!r}, {device!r})"

    if task == "md" and pressure is not None:
        limits_atoms = read_atoms(structure_file) if os.path.isfile(structure_file) else None
        mode, why = cell_limits(limits_atoms) if limits_atoms is not None else ("full", "")
        if mode != "full":
            logger.warning(f"NPT requested, but {why}: the cell is kept fixed (NVT)")
            pressure = None

    # The barostat import is at the top of the script, so an ASE without it stops
    # the run before the model is loaded.
    npt_class = "MTKNPT" if barostat == "flexible" else "IsotropicMTKNPT"
    npt_import = ("" if task != "md" or pressure is None else f"""
try:
    from ase.md.nose_hoover_chain import {npt_class}
except ImportError as exc:
    import ase
    raise SystemExit(f"This NPT run needs ase.md.nose_hoover_chain.{npt_class}, which ASE "
                     f"{{ase.__version__}} does not have: install a newer ASE ({{exc}})")
""")
    outputs = (("thermo.log", "thermo_equil.log", "traj.traj", "minimize.log") if task == "md"
               else ("relax_result.json", "relaxed.xyz", "relax.log"))
    outputs = tuple(n for n in outputs if n != struct_basename)
    start_block = f"""    # A run that stops early must not leave a previous run's results behind.
    for name in {outputs!r}:
        pathlib.Path(name).unlink(missing_ok=True)
    sys.stdout.reconfigure(line_buffering=True)   # keep the output of a killed run
"""

    # ── shared scaffold: imports, device, structure read, calc attach ──
    header = f'''"""
ASE+{potential.backend} {task.upper()} script -- generated by SciLink.

Potential: {potential.model_name} (backend: {potential.backend})
Elements:  {potential.elements}
Task:      {task}

Run:
    python {{script}}                          # uses default device
    {spec.device_env_var}=cpu python {{script}}    # force CPU
"""
import os
import pathlib
import sys
import time

from ase import units
from ase.io import read as _ase_read
{npt_import}{spec.import_line}

ELEMENTS = [{el_repr}]
TYPE_ELEMENTS = {type_elements!r}   # LAMMPS atom type -> element, from the data file
ATOM_STYLE = {atom_style!r}   # None: from the file's "Atoms # <style>" header
{device_block}

# LAMMPS data files are not auto-detected by extension; everything else
# (CIF, XYZ, EXTXYZ, POSCAR, PDB, …) is handled by ase.io.read.
_LAMMPS_EXTS = {{".data", ".lammps", ".lmp"}}


def _load_structure():
    # The structure is staged into the run dir under its basename alongside this
    # script (see _generate_mlip_inputs), and the script runs with cwd=run_dir.
    # Reference it by basename so it resolves regardless of cwd and whether the
    # executor is local or remote — an absolute/relative path would break on a
    # compute node where the caller's local path does not exist.
    _path = {struct_basename!r}
    if pathlib.Path(_path).suffix.lower() in _LAMMPS_EXTS:
        from ase.io.lammpsdata import read_lammps_data
        atoms = read_lammps_data(_path, sort_by_id=True, atom_style=ATOM_STYLE)
        if TYPE_ELEMENTS:
            atoms.set_chemical_symbols(
                [TYPE_ELEMENTS[int(t)] for t in atoms.arrays["type"]])
        elif len(set(atoms.arrays["type"])) == 1 and len(ELEMENTS) == 1:
            # One type, one element: unambiguous.
            atoms.set_chemical_symbols(ELEMENTS * len(atoms))
        else:
            # Never fall back to ASE's nearest-mass guess: it ignores mass
            # labels (a "59.0 # Ni" reads as Co) and numbers types without
            # masses as H, He, ...
            raise SystemExit(
                f"{{_path}}: the element of each atom type was not resolved "
                f"when this script was generated (the data file was not "
                f"readable then). Regenerate it with the file in place.")
        # The potential may cover more elements than this file (e.g. a
        # model fine-tuned on a larger system); every atom must be covered.
        uncovered = sorted(set(atoms.get_chemical_symbols()) - set(ELEMENTS))
        if ELEMENTS and uncovered:
            raise SystemExit(
                f"{{_path}} contains {{uncovered}}, which the potential "
                f"(deployed for {{sorted(set(ELEMENTS))}}) does not cover.")
    else:
        atoms = _ase_read(_path)
    return atoms
'''

    if task == "md":
        if pressure is not None:
            # MTK barostat: its time constants are times, so no bulk modulus has
            # to be guessed, and it takes a cell in any orientation.
            dynamics_block = (
                "    def make_dynamics(equil=False):\n"
                f"        return {npt_class}(\n"
                "            atoms,\n"
                f"            timestep={timestep} * units.fs,\n"
                f"            temperature_K={temperature},\n"
                f"            pressure_au={pressure} * units.bar,\n"
                "            tdamp=100.0 * units.fs,\n"
                "            pdamp=1000.0 * units.fs,\n"
                "        )"
            )
        else:
            dynamics_block = (
                "    from ase.md.langevin import Langevin\n\n"
                "    def make_dynamics(equil=False):\n"
                "        return Langevin(\n"
                "            atoms,\n"
                f"            timestep={timestep} * units.fs,\n"
                f"            temperature_K={temperature},\n"
                f"            friction={EQUIL_FRICTION} if equil else {FRICTION},\n"
                "        )"
            )
        equil_block = ("" if not equil_steps else f"""
    print("equilibrating: {int(equil_steps)} steps (thermo_equil.log)")
    dyn = make_dynamics(equil=True)
    equil_log = start_log("thermo_equil.log", dyn, "equil")
    dyn.run({int(equil_steps)})
    equil_log.close()
""")
        n_rows = (int(equil_steps) + n_steps) / output_interval
        print_every = output_interval * max(1, math.ceil(n_rows / STDOUT_ROWS))
        body = f'''

def main():
    from ase.io.trajectory import Trajectory
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.optimize import LBFGS
    import numpy as np

{start_block}
    atoms = _load_structure()
    print(f"system:  {{len(atoms)}} atoms "
          f"({{sorted(set(atoms.get_chemical_symbols()))}})")
    print(f"device:  {{DEVICE}}")
    atoms.calc = {spec.construct_expr}
    if atoms.constraints:
        print(f"constraints: {{atoms.constraints}}")

    # Relax the positions (cell fixed) before giving velocities: a packed or
    # bulk-cut start stores energy that would otherwise heat the run.
    e0 = atoms.get_potential_energy()
    opt = LBFGS(atoms, logfile="minimize.log")
    relaxed = opt.run(fmax={MIN_FMAX}, steps={MIN_STEPS})
    print(f"minimization: {{opt.nsteps}} steps, {{e0:.3f}} -> "
          f"{{atoms.get_potential_energy():.3f}} eV, "
          f"max force {{np.linalg.norm(atoms.get_forces(), axis=1).max():.3f}} eV/A, "
          f"{{'converged' if relaxed else 'step limit reached'}} (fmax {MIN_FMAX} eV/A)")

    MaxwellBoltzmannDistribution(atoms, temperature_K={temperature})
    # no net momentum: the thermostat would otherwise scale the drift up with
    # every velocity, and the drift is not temperature
    Stationary(atoms)

{dynamics_block}

    def volume_and_pressure():
        # nan where the structure or the potential gives none
        try:
            stress = atoms.get_stress(voigt=False, include_ideal_gas=True)
            return atoms.get_volume(), -stress.trace() / 3 / units.bar
        except Exception:
            return float("nan"), float("nan")

    columns = "step time(ps) PE(eV) KE(eV) T(K) V(A3) P(bar)"
    print(f"# stage {{columns}}   (about {STDOUT_ROWS} rows; thermo.log has all)")
    rows = {{"equil": [], "prod": []}}

    def start_log(name, dyn, stage):
        log_file = open(name, "w")
        log_file.write(f"# {{columns}}\\n")
        log_file.flush()

        def log_step():
            epot = atoms.get_potential_energy()
            ekin = atoms.get_kinetic_energy()
            temp = atoms.get_temperature()
            step = dyn.nsteps
            time_ps = step * {timestep} / 1000.0
            vol, press = volume_and_pressure()
            line = (f"{{step}} {{time_ps:.4f}} {{epot:.6f}} "
                    f"{{ekin:.6f}} {{temp:.2f}} {{vol:.3f}} {{press:.1f}}")
            rows[stage].append((temp, epot, vol, press))
            if step % {print_every} == 0:
                print(stage, line)
            log_file.write(line + "\\n")
            log_file.flush()

        dyn.attach(log_step, interval={output_interval})
        return log_file
{equil_block}
    dyn = make_dynamics()
    traj = Trajectory("traj.traj", "w", atoms)
    dyn.attach(traj.write, interval={output_interval})
    log_file = start_log("thermo.log", dyn, "prod")

    t0 = time.time()
    print(f"running {n_steps} steps...")
    dyn.run({n_steps})
    log_file.close()
    elapsed = time.time() - t0
    print(f"done -- {{elapsed:.1f}}s "
          f"({{1000 * elapsed / max({n_steps}, 1):.2f}} ms/step)")
    for stage, label in (("equil", "equilibration"), ("prod", "production")):
        half = np.array(rows[stage][len(rows[stage]) // 2:])
        if len(half):
            m, sd = half.mean(axis=0), half.std(axis=0)
            print(f"summary {{label}} (second half, {{len(half)}} rows, mean +/- std): "
                  f"T {{m[0]:.1f}} +/- {{sd[0]:.1f}} K, PE {{m[1]:.4f}} +/- {{sd[1]:.4f}} eV, "
                  f"V {{m[2]:.2f}} +/- {{sd[2]:.2f}} A3, P {{m[3]:.0f}} +/- {{sd[3]:.0f}} bar")


if __name__ == "__main__":
    main()
'''
        script_name = "run_md.py"

    else:  # task == "relax"
        body = f'''

RELAX_CELL = {bool(relax_cell)}


{inspect.getsource(cell_limits)}

def main():
    import json
    import numpy as np
    from ase.optimize import BFGS
    from ase.filters import FrechetCellFilter
    from ase.io import write

{start_block}
    atoms = _load_structure()
    print(f"system:  {{len(atoms)}} atoms "
          f"({{sorted(set(atoms.get_chemical_symbols()))}})")
    print(f"device:  {{DEVICE}}")
    atoms.calc = {spec.construct_expr}

    cell0 = atoms.cell.cellpar()
    print(f"initial cellpar: {{np.round(cell0, 4)}}")

    # FrechetCellFilter relaxes atomic positions AND the cell, so the
    # equilibrium lattice constant falls out of the optimization. A vacuum
    # axis, an empty box and frozen atoms keep their cell.
    mode, why = cell_limits(atoms) if RELAX_CELL else ("none", "positions only")
    print(f"cell relaxation: {{mode}}{{' (' + why + ')' if why else ''}}")
    if mode == "none":
        target = atoms
    else:
        mask = [1, 1, 0, 0, 0, 1] if mode == "in_plane" else None
        target = FrechetCellFilter(atoms, mask=mask, scalar_pressure={pressure or 0.0} * units.bar)
    opt = BFGS(target, logfile="relax.log")
    t0 = time.time()
    converged = opt.run(fmax={fmax}, steps={n_steps})
    elapsed = time.time() - t0

    cell1 = atoms.cell.cellpar()
    write("relaxed.xyz", atoms)

    result = {{
        "converged": bool(converged),
        "steps": int(opt.nsteps),
        "fmax_threshold": {fmax},
        "final_energy_eV": float(atoms.get_potential_energy()),
        "initial_cellpar": [float(x) for x in cell0],
        "final_cellpar": [float(x) for x in cell1],
        "lattice_constant_A": float(cell1[0]),
        "cell_relaxed": mode,
        "elapsed_s": round(elapsed, 2),
    }}
    with open("relax_result.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"final cellpar:   {{np.round(cell1, 4)}}")
    print(f"lattice constant: {{cell1[0]:.4f}} A")
    print(f"converged: {{converged}}  ({{opt.nsteps}} steps, {{elapsed:.1f}}s)")


if __name__ == "__main__":
    main()
'''
        script_name = "run_relax.py"

    content = (header + body).replace("{script}", script_name)
    os.makedirs(working_dir, exist_ok=True)
    path = os.path.join(working_dir, script_name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
