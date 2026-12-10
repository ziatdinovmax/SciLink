"""Run settings for an MLIP simulation, planned from the request.

``plan_run`` makes one model call that turns the research request into run
settings (task, ensemble, temperature, pressure, time step, lengths), checks
the reply against ``SETTINGS`` and returns them as ``simulation_params`` for
``MLIPAgent.deploy_pretrained``. A reply that cannot be used is asked for once
more; after that the task's defaults are used and the returned warnings say so.

``cell_limits`` says which cell changes a structure allows (a slab's vacuum axis
and a molecule's empty box must not be relaxed or coupled to a barostat).
"""

import json
import logging
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

TASKS = ("md", "relax", "cell_relax")
ENSEMBLES = ("nvt", "npt")
BAROSTATS = ("isotropic", "flexible")
# key: allowed range
SETTINGS = {
    "temperature_K": (1.0, 10000.0),
    "pressure_bar": (-1.0e7, 1.0e7),
    "timestep_fs": (0.05, 5.0),
    "equilibration_ps": (0.0, 10000.0),
    "production_ps": (0.01, 100000.0),
    "fmax_eV_per_A": (1.0e-4, 0.5),
}
RELAX_STEPS = 500
MAX_FRAMES = 2000
# Cost estimate for planning only: seconds per atom per MD step, and the least a
# step takes however small the system. Conservative (a large model in double
# precision); smaller models and newer GPUs are faster.
SECONDS_PER_ATOM_STEP = {"cuda": 2.5e-4, "cpu": 1.0e-2}
SECONDS_PER_STEP = {"cuda": 0.02, "cpu": 0.05}
# Used when no plan is usable (these do not come from the request).
DEFAULT_MD = {"task": "md", "temperature": 300.0, "timestep": 1.0, "equil_steps": 1000, "n_steps": 1000}
MAX_TIMESTEP_FS_WITH_H = 0.5
# A run that starts from a minimised (cold) structure needs several thermostat
# coupling times (100 fs) to reach its temperature: shorter plans are raised.
MIN_EQUILIBRATION_PS = 0.5
DEFAULT_FMAX = 0.02
# Optional ceiling on equilibration + production, in ps (unset: no limit).
MAX_PS_ENV = "SCILINK_MLIP_MAX_PS"


def cell_limits(atoms, vacuum=6.0):
    """``(mode, reason)``: mode "full" (any cell change is fine), "in_plane" (only
    x/y: the z axis is vacuum or not periodic) or "none" (keep the cell fixed).

    ``vacuum``: an empty gap wider than this along an axis is vacuum. Packed
    liquid boxes leave up to ~4 A at the cell edges (packmol padding); a slab
    given ~7 A of vacuum must still count as a slab, or NPT would close the gap."""
    import numpy as np
    if len(atoms.constraints):
        return "none", "some atoms are frozen"
    cell = np.array(atoms.cell)
    volume = abs(np.linalg.det(cell))
    if volume < 1e-6:
        return "none", "the structure has no three-dimensional cell"
    free = []
    for ax in range(3):
        if not atoms.pbc[ax]:
            free.append(ax)
            continue
        height = volume / np.linalg.norm(np.cross(cell[ax - 2], cell[ax - 1]))
        f = np.sort(np.linalg.solve(cell.T, atoms.positions.T).T[:, ax] % 1.0)
        gaps = np.append(np.diff(f), f[0] + 1.0 - f[-1])
        if gaps.max() * height > vacuum:
            free.append(ax)
    if not free:
        return "full", ""
    flat = abs(cell[0, 2]) + abs(cell[1, 2]) + abs(cell[2, 0]) + abs(cell[2, 1]) < 1e-3
    if free == [2] and flat:
        return "in_plane", "the z axis is vacuum or not periodic"
    return "none", "the cell has vacuum or a non-periodic direction"


def read_atoms(structure_file: str):
    """ASE atoms for geometry questions only (elements of a LAMMPS data file may be
    wrong), or None when the file cannot be read."""
    try:
        from ...skills._shared.structure_io import is_lammps_data
        if is_lammps_data(structure_file):
            from ase.io.lammpsdata import read_lammps_data
            atoms = read_lammps_data(structure_file, sort_by_id=True)
            # without a Masses section ASE takes each type number as the element
            with open(structure_file, errors="replace") as fh:
                has_masses = any(ln.split("#", 1)[0].strip() == "Masses" for ln in fh)
            atoms.info["elements_uncertain"] = not has_masses
            return atoms
        from ase.io import read
        return read(structure_file)
    except Exception as e:
        logger.warning(f"{structure_file} could not be read for run planning ({e})")
        return None


def describe_structure(atoms) -> str:
    if atoms is None:
        return "(structure not readable)"
    mode, why = cell_limits(atoms)
    frozen = len({int(i) for c in atoms.constraints for i in getattr(c, "index", [])})
    lines = [f"{len(atoms)} atoms, {atoms.get_chemical_formula()}",
             f"cell lengths/angles: {[round(float(x), 2) for x in atoms.cell.cellpar()]}, "
             f"periodic: {[bool(p) for p in atoms.pbc]}"]
    if frozen:
        lines.append(f"{frozen} atoms are frozen in the structure file and stay frozen")
    if mode != "full":
        lines.append(f"cell changes possible: {mode} ({why})")
    return "\n".join(lines)


def _hms(text: Any, lsf: Optional[bool] = False) -> Optional[float]:
    """Seconds in a scheduler's time limit, or None. Slurm: ``MM``, ``MM:SS``,
    ``HH:MM:SS``, ``D-HH``, ``D-HH:MM``, ``D-HH:MM:SS``; LSF (``lsf``): ``HH:MM``
    or minutes. ``lsf=None`` (scheduler not known yet): a one- or two-field
    limit, which the two read differently, is unknown."""
    t = str(text).strip()
    d, has_day = 0, False
    if re.fullmatch(r"\d+-[\d:]+", t):
        day, t = t.split("-", 1)
        d, has_day = int(day), True
    parts = t.split(":")
    if not t or not all(p.isdigit() for p in parts) or len(parts) > 3:
        return None
    n = [int(p) for p in parts]
    if has_day or len(parts) == 3:        # with days: HH[:MM[:SS]]; else HH:MM:SS
        h, mi, s = (n + [0, 0])[:3]
    elif lsf is None:
        return None
    elif lsf:                              # LSF: HH:MM, or minutes
        h, mi, s = (n[0], n[1], 0) if len(n) == 2 else (0, n[0], 0)
    else:                                  # Slurm: MM:SS, or minutes
        h, mi, s = (0, n[0], n[1]) if len(n) == 2 else (0, n[0], 0)
    return float(d * 86400 + h * 3600 + mi * 60 + s) or None


def run_limits(executor) -> Tuple[Optional[float], Optional[str]]:
    """``(seconds one run may take, device)`` for an executor; None where unknown.
    A batch job with no GPU in its resources counts as cpu."""
    if executor is None:
        return None, None
    timeout = getattr(executor, "timeout", None)
    limits = [float(timeout)] if timeout else []
    resources = getattr(executor, "resources", None)
    if isinstance(resources, dict):                      # batch job
        sched = getattr(executor, "_scheduler", None)
        # before the first job the scheduler may not be known: an ambiguous limit is unknown
        lsf = None if sched is None else "lsf" in type(sched).__name__.lower()
        walltime = _hms(resources.get("time", "01:00:00"), lsf=lsf)     # the schedulers' default
        limits += [walltime] if walltime else []
        device = "cuda" if re.search("gpu|cuda", str(resources), re.I) else "cpu"
    else:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    return (min(limits) if limits else None), device


def seconds_per_step(n_atoms: int, device: Optional[str]) -> float:
    device = device if device in SECONDS_PER_STEP else "cpu"
    return max(SECONDS_PER_STEP[device], SECONDS_PER_ATOM_STEP[device] * n_atoms)


def _cost_text(atoms, time_limit, device) -> str:
    lines = [f"Device: {device or 'unknown'}."]
    if atoms is not None:
        costs = ", ".join(f"{seconds_per_step(len(atoms), d):.2g} s per step on {d}"
                          for d in ([device] if device else ["cuda", "cpu"]))
        lines.append(f"{len(atoms)} atoms: roughly {costs} (conservative).")
    if time_limit:
        steps = (f", about {int(time_limit / seconds_per_step(len(atoms), device))} steps"
                 if atoms is not None else "")
        lines.append(f"One run is stopped after {time_limit:g} s{steps}, minimization, equilibration "
                     "and production together.")
    return "\n".join(lines)


def build_prompt(request: str, structure: str, cost: str = "") -> str:
    return f"""Choose the run settings for an atomistic simulation with a machine-learning
interatomic potential, driven through ASE.

REQUEST: {request}

STRUCTURE:
{structure}

RUN COST:
{cost}

Use the conditions the request states. Where it states none, choose what the
requested quantity needs (a 1 atm density needs npt; a structure at fixed cell
needs nvt). Choose the shortest lengths that give a usable result: this potential
is expensive. Use a time step of at most 0.5 fs when hydrogen is present, and at
least 0.5 ps of equilibration (the run starts from a minimised structure).
One run has one temperature, one pressure and one task.

Return ONE JSON object:
{{
  "task": "md" (dynamics) | "relax" (atom positions only) | "cell_relax" (positions and cell),
  "ensemble": "nvt" | "npt" (md only, else null),
  "temperature_K": number (md only, else null),
  "pressure_bar": number (npt, or a cell_relax under pressure; else null),
  "barostat": "isotropic" (liquids, cubic crystals) | "flexible" (other crystals) (npt only, else null),
  "timestep_fs": number (md only, else null),
  "equilibration_ps": number (md only, else null),
  "production_ps": number (md only, else null),
  "fmax_eV_per_A": number (relax/cell_relax only, else null),
  "not_covered": [parts of the request this single run does not do (further temperatures, a quench,
                  a ramp); optional],
  "reason": "one sentence"
}}"""


def _word(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def read_task(reply: Any) -> Optional[str]:
    task = _word(reply.get("task")) if isinstance(reply, dict) else None
    return task if isinstance(task, str) and task in TASKS else None


def read_not_covered(reply: Any) -> List[str]:
    parts = reply.get("not_covered") if isinstance(reply, dict) else None
    parts = [parts] if isinstance(parts, str) else parts if isinstance(parts, list) else []
    return [p.strip() for p in parts
            if isinstance(p, str) and p.strip() and _word(p) not in ("none", "null", "n/a")]


def read_plan(reply: Any) -> Tuple[Dict[str, Any], List[str]]:
    """``(plan, problems)``: the fields the planned task uses, with numbers and words
    normalized, and what makes the reply unusable ([] when it can be used)."""
    if not isinstance(reply, dict):
        return {}, ["the reply is not a JSON object"]
    task, bad = read_task(reply), []
    if task is None:
        return {}, [f"task {reply.get('task')!r} is not one of {list(TASKS)}"]
    plan: Dict[str, Any] = {"task": task}
    optional: List[str] = []
    if task == "md":
        need = ["temperature_K", "timestep_fs", "equilibration_ps", "production_ps"]
        plan["ensemble"] = _word(reply.get("ensemble"))
        if plan["ensemble"] not in ENSEMBLES:
            bad.append(f"ensemble {reply.get('ensemble')!r} is not one of {list(ENSEMBLES)}")
        if plan["ensemble"] == "npt":
            need.append("pressure_bar")
            barostat = _word(reply.get("barostat"))
            plan["barostat"] = "isotropic" if barostat in (None, "", "null", "none") else barostat
            if plan["barostat"] not in BAROSTATS:
                bad.append(f"barostat {barostat!r} is not one of {list(BAROSTATS)}")
    else:
        need = ["fmax_eV_per_A"]
        optional = ["pressure_bar"] if task == "cell_relax" else []
    for key in need + optional:
        v = reply.get(key)
        if _word(v) in (None, "", "null", "none"):
            if key in need:
                bad.append(f"{key} is missing")
            continue
        try:
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                raise ValueError
            number = float(v)
        except (ValueError, OverflowError):
            bad.append(f"{key} = {v!r} is not one number")
            continue
        lo, hi = SETTINGS[key]
        if not lo <= number <= hi:
            bad.append(f"{key} = {v} is outside {lo:g} to {hi:g}")
        plan[key] = number
    return plan, bad


def _length_limit() -> Optional[float]:
    raw = os.environ.get(MAX_PS_ENV)
    try:
        return float(raw) if raw and float(raw) > 0 else None
    except ValueError:
        logger.warning(f"{MAX_PS_ENV}={raw!r} is not a number; no length limit applied")
        return None


def to_simulation_params(plan: Dict[str, Any], atoms=None) -> Tuple[Dict[str, Any], List[str]]:
    """``simulation_params`` for a checked plan, and warnings about changes made."""
    warnings: List[str] = []
    mode, why = cell_limits(atoms) if atoms is not None else ("full", "")
    if plan["task"] != "md":
        params = {"task": "relax", "relax_cell": plan["task"] == "cell_relax",
                  "fmax": plan["fmax_eV_per_A"], "n_steps": RELAX_STEPS}
        if params["relax_cell"]:
            if plan.get("pressure_bar") is not None:
                params["pressure"] = plan["pressure_bar"]
            if mode != "full":
                kept = "only the in-plane cell is relaxed" if mode == "in_plane" else "the cell is kept fixed"
                warnings.append(f"MLIP run: a cell relaxation was planned, but {why}; {kept}.")
                if mode == "none":
                    params["relax_cell"] = False
                    params.pop("pressure", None)
        return params, warnings

    dt = plan["timestep_fs"]
    equil, prod = plan["equilibration_ps"], plan["production_ps"]
    if dt > MAX_TIMESTEP_FS_WITH_H and _has_hydrogen(atoms):
        warnings.append(f"MLIP run: the planned {dt:g} fs time step was reduced to "
                        f"{MAX_TIMESTEP_FS_WITH_H:g} fs (hydrogen in the structure).")
        dt = MAX_TIMESTEP_FS_WITH_H
    if equil < MIN_EQUILIBRATION_PS:
        warnings.append(f"MLIP run: the planned {equil:g} ps equilibration was raised to "
                        f"{MIN_EQUILIBRATION_PS:g} ps (the run starts from a minimised structure).")
        equil = MIN_EQUILIBRATION_PS
    limit = _length_limit()
    if limit is not None and equil + prod > limit:
        new_equil = min(equil, max(MIN_EQUILIBRATION_PS, limit / 2))
        new_prod = max(limit - new_equil, SETTINGS["production_ps"][0])
        warnings.append(
            f"MLIP run: the planned {equil + prod:g} ps ({equil:g} equilibration + {prod:g} production) "
            f"was shortened to {new_equil + new_prod:g} ps ({new_equil:g} + {new_prod:g}) by {MAX_PS_ENV}"
            f"={limit:g}" + (" (the equilibration floor keeps it above the cap)"
                              if new_equil + new_prod > limit + 1e-9 else "") + ".")
        equil, prod = new_equil, new_prod
    n_steps = max(1, round(prod * 1000.0 / dt))
    params = {"task": "md", "temperature": plan["temperature_K"], "timestep": dt,
              "equil_steps": round(equil * 1000.0 / dt), "n_steps": n_steps,
              "output_interval": max(1, min(50, n_steps // 20), math.ceil(n_steps / MAX_FRAMES))}
    if plan["ensemble"] == "npt":
        if mode == "full":
            params["pressure"] = plan["pressure_bar"]
            params["barostat"] = plan["barostat"]
        else:
            warnings.append(f"MLIP run: npt was planned, but {why}; the run keeps the cell fixed (nvt).")
    return params, warnings


def time_warning(params: Dict[str, Any], atoms, time_limit, device) -> List[str]:
    """A warning when the MD steps are estimated to take longer than one run may."""
    if params["task"] != "md" or atoms is None or not time_limit:
        return []
    steps = params["equil_steps"] + params["n_steps"]
    per_step = seconds_per_step(len(atoms), device)
    if steps * per_step <= time_limit:
        return []
    return [f"MLIP run: {steps} MD steps ({steps * params['timestep'] / 1000:g} ps) of {len(atoms)} atoms are "
            f"estimated to take {steps * per_step:.0f} s on {device or 'cpu'} ({per_step:.2g} s per step, a "
            f"conservative estimate), but one run is limited to {time_limit:g} s (about "
            f"{int(time_limit / per_step)} steps). The length was not changed; the run may be stopped."]


def _has_hydrogen(atoms) -> bool:
    """Hydrogen in a structure whose elements are known: a LAMMPS data file's types
    are not elements (read_atoms marks it), so it gives no answer."""
    return (atoms is not None and not atoms.info.get("elements_uncertain")
            and "H" in set(atoms.get_chemical_symbols()))


def plan_run(generate_json: Optional[Callable[[str], Any]], request: str, structure_file: str,
             time_limit: Optional[float] = None, device: Optional[str] = None) -> Dict[str, Any]:
    """One planning call (and one more if the reply is unusable). Returns ``{"source":
    "planned" | "default", "plan", "params", "not_covered", "warnings"}``; ``plan`` is the
    reply as given. The default keeps a readable task."""
    atoms = read_atoms(structure_file)
    prompt = build_prompt(request, describe_structure(atoms), _cost_text(atoms, time_limit, device))
    reply: Any = None
    plan: Dict[str, Any] = {}
    task, not_covered = None, []
    ask = prompt
    for _ in range(2):
        plan = {}
        try:
            if generate_json is None:
                raise RuntimeError("no model is available")
            reply = generate_json(ask)
            plan, problems = read_plan(reply)
        except ValueError as e:                        # the reply is not JSON
            problems = [f"the reply could not be read ({e})"]
        except Exception as e:
            problems = [f"the planning call failed ({e})"]
            break
        task = read_task(reply) or task
        not_covered = read_not_covered(reply) or not_covered
        if not problems:
            break
        ask = (prompt + "\n\nYour previous reply could not be used: " + "; ".join(problems)
               + ". Return the complete JSON object again.")
    if problems:
        if task in (None, "md"):
            params, warnings = dict(DEFAULT_MD), []
            if _has_hydrogen(atoms):
                params["timestep"] = MAX_TIMESTEP_FS_WITH_H
            what = (f"300 K, NVT, {params['timestep']:g} fs, 1000 equilibration + 1000 production "
                    "steps")
        else:
            params, warnings = to_simulation_params({"task": task, "fmax_eV_per_A": DEFAULT_FMAX}, atoms)
            what = f"{task}, {DEFAULT_FMAX} eV/A, no pressure"
        warnings.insert(0, "MLIP run settings could not be planned (" + "; ".join(problems) + "). The run uses "
                           f"the defaults ({what}), which do NOT come from the request.")
        logger.warning(warnings[0])
    else:
        params, warnings = to_simulation_params(plan, atoms)
    warnings += time_warning(params, atoms, time_limit, device)
    if not_covered:
        warnings.append("MLIP run: this single run does not cover: " + "; ".join(not_covered))
    logger.info("MLIP run settings: %s", json.dumps(params))
    return {"source": "default" if problems else "planned", "plan": reply, "params": params,
            "not_covered": not_covered, "warnings": warnings}
