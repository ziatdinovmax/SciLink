"""An MLIP run follows the request: planned settings, relaxed start, right barostat.

The dynamics run for real, with ASE's EMT / Lennard-Jones calculators in place of
an MLIP and a scripted planning reply in place of the model.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

try:
    from ase.md.nose_hoover_chain import IsotropicMTKNPT  # noqa: F401
    HAS_MTK = True
except ImportError:
    HAS_MTK = False
needs_mtk = pytest.mark.skipif(not HAS_MTK, reason="this ASE has no MTK barostat")
from ase.build import bulk, fcc111, molecule  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import read, write  # noqa: E402

from scilink.agents.sim_agents import _mlip_run_plan as mp  # noqa: E402
from scilink.agents.sim_agents import mlip_agent, simulation_pipeline as sp  # noqa: E402
from scilink.agents.sim_agents._ase_runner import generate_ase_script  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def pot(expr="EMT()", imp="from ase.calculators.emt import EMT", els=("Cu",)):
    return SimpleNamespace(
        ase_calculator=SimpleNamespace(device_env_var="MACE_DEVICE", import_line=imp, construct_expr=expr),
        elements=list(els), backend="mace", model_name="m", model_file=None, notes=[])


LJ = dict(expr="LennardJones(sigma=3.4, epsilon=0.0104, rc=8.0, smooth=True)",
          imp="from ase.calculators.lj import LennardJones", els=("Ar",))

MD = {"task": "md", "ensemble": "nvt", "temperature_K": 500.0, "pressure_bar": None, "barostat": None,
      "timestep_fs": 0.5, "equilibration_ps": 1.0, "production_ps": 4.0, "fmax_eV_per_A": None, "reason": "x"}


def run(tmp_path, atoms, potential, name="s.extxyz", **kw):
    write(str(tmp_path / name), atoms)
    script = generate_ase_script(potential, str(tmp_path), structure_file=str(tmp_path / name), **kw)
    seeded = f"import runpy, numpy; numpy.random.seed(1); runpy.run_path({Path(script).name!r}, run_name='__main__')"
    r = subprocess.run([sys.executable, "-c", seeded], cwd=tmp_path, capture_output=True, text=True,
                       timeout=240)
    assert r.returncode == 0, r.stderr[-1500:]
    return Path(script).read_text(), r.stdout


def thermo(path):
    lines = Path(path).read_text().splitlines()
    return lines[0].lstrip("# ").split(), np.array([[float(x) for x in l.split()] for l in lines[1:]])


def to_params(reply, atoms=None):
    plan, problems = mp.read_plan(reply)
    assert problems == []
    return mp.to_simulation_params(plan, atoms)


def test_plan_becomes_simulation_params():
    params, warn = to_params(MD, bulk("Cu", cubic=True) * (3, 3, 3))
    assert warn == [] and params["temperature"] == 500.0 and params["timestep"] == 0.5
    assert params["equil_steps"] == 2000 and params["n_steps"] == 8000 and "pressure" not in params
    p, _ = to_params(dict(MD, ensemble="npt", pressure_bar=10.0, barostat="flexible"),
                                   bulk("Cu", cubic=True) * (3, 3, 3))
    assert p["pressure"] == 10.0 and p["barostat"] == "flexible"
    p, _ = to_params({"task": "relax", "fmax_eV_per_A": 0.01}, None)
    assert p["task"] == "relax" and p["relax_cell"] is False and p["fmax"] == 0.01
    p, _ = to_params({"task": "cell_relax", "fmax_eV_per_A": 0.01}, bulk("Cu", cubic=True))
    assert p["relax_cell"] is True


@pytest.mark.parametrize("bad", [
    None, [], {}, {"task": "melt"}, dict(MD, ensemble="nph"), dict(MD, temperature_K="500 K"),
    dict(MD, temperature_K="nan"), dict(MD, temperature_K=[300, 600]), dict(MD, temperature_K=10**400),
    dict(MD, temperature_K=True), dict(MD, temperature_K=float("nan")), dict(MD, timestep_fs=50),
    dict(MD, production_ps=None), dict(MD, production_ps=-1),
    dict(MD, ensemble="npt", pressure_bar=1.0, barostat="wobbly"), dict(MD, ensemble="npt", barostat="isotropic"),
    {"task": "relax"}])
def test_unusable_plan_falls_back_with_a_warning(tmp_path, bad):
    write(str(tmp_path / "s.extxyz"), bulk("Cu", cubic=True))
    asked = []
    out = mp.plan_run(lambda prompt: asked.append(prompt) or bad, "melt it", str(tmp_path / "s.extxyz"))
    assert out["source"] == "default" and out["plan"] is bad
    assert len(asked) == 2 and "could not be used" in asked[1] and "melt it" in asked[1]
    assert out["params"]["task"] == ("relax" if bad == {"task": "relax"} else "md")
    assert out["params"].get("equil_steps") == (None if bad == {"task": "relax"} else 1000)
    assert "do NOT come from the request" in out["warnings"][0]


def test_a_failed_planning_call_falls_back(tmp_path):
    def boom(prompt):
        raise RuntimeError("503")
    out = mp.plan_run(boom, "r", str(tmp_path / "missing.extxyz"))
    assert out["source"] == "default" and "503" in out["warnings"][0]


def test_prompt_carries_request_and_structure(tmp_path):
    a = fcc111("Pt", (2, 2, 4), vacuum=10.0)
    a.pbc = True
    a.set_constraint(FixAtoms([0, 1, 2, 3]))
    write(str(tmp_path / "s.extxyz"), a)
    seen = []
    mp.plan_run(lambda p: seen.append(p) or MD, "Run at 777 K", str(tmp_path / "s.extxyz"))
    assert len(seen) == 1 and "777 K" in seen[0] and "4 atoms are frozen" in seen[0]


def test_length_limit_warns_with_both_numbers(monkeypatch):
    monkeypatch.setenv(mp.MAX_PS_ENV, "2")
    params, warn = to_params(MD, None)
    assert (params["equil_steps"] + params["n_steps"]) * 0.5 == 2000
    assert "5 ps" in warn[0] and "2 ps" in warn[0]
    monkeypatch.delenv(mp.MAX_PS_ENV)
    assert to_params(dict(MD, production_ps=900), None)[1] == []


def test_the_workflow_passes_the_plan(tmp_path, monkeypatch):
    write(str(tmp_path / "Cu.extxyz"), bulk("Cu", cubic=True) * (2, 2, 2))
    got = {}

    class Agent:
        def __init__(self, working_dir, **kw):
            self.wd = working_dir

        def plan_run_settings(self, request, structure_file, executor=None):
            got["executor"] = executor
            return mp.plan_run(lambda p: dict(MD, temperature_K=1600.0, not_covered=["the quench to 300 K"]),
                               request, structure_file)

        def deploy_pretrained(self, **kw):
            got.update(kw)
            Path(self.wd, "run_md.py").write_text("x")
            return {"run_path": str(Path(self.wd, "run_md.py")), "runner": "ase", "warnings": ["w0"]}

    monkeypatch.setattr(mlip_agent, "MLIPAgent", Agent)
    kw = dict(backend=None, structure_file=str(tmp_path / "Cu.extxyz"), request="Melt Cu at 1600 K",
              output_dir=str(tmp_path), api_key=None, base_url=None, model_name="m", executor="X")
    res = sp._generate_mlip_inputs(**kw)
    assert got["simulation_params"]["temperature"] == 1600.0
    assert res["run_settings"]["source"] == "planned" and res["warnings"][0] == "w0"
    assert got["executor"] == "X" and res["not_covered"] == ["the quench to 300 K"]
    assert "the quench to 300 K" in res["warnings"][1]
    monkeypatch.setattr(Agent, "plan_run_settings", lambda s, r, f, executor=None: mp.plan_run(lambda p: {}, r, f))
    res = sp._generate_mlip_inputs(**kw)
    assert res["run_settings"]["source"] == "default" and any("do NOT come" in w for w in res["warnings"])
    assert got["simulation_params"] == mp.DEFAULT_MD and "not_covered" not in res


def test_settings_reach_the_script(tmp_path, monkeypatch):
    """deploy_pretrained -> MD agent -> script, with the model deployment stubbed."""
    write(str(tmp_path / "Cu.extxyz"), bulk("Cu", cubic=True) * (2, 2, 2))
    agent = mlip_agent.MLIPAgent(working_dir=str(tmp_path), api_key="sk-not-real", model_name="gpt-4o")
    monkeypatch.setattr(mlip_agent.mlip_tools, "deploy", lambda **k: pot())
    monkeypatch.setattr(agent, "_load_backend_skill", lambda b: None)
    monkeypatch.setattr(agent, "_generate_json",
                        lambda p: dict(MD, ensemble="npt", pressure_bar=20.0, barostat="isotropic"))
    plan = agent.plan_run_settings("NPT of Cu", str(tmp_path / "Cu.extxyz"))
    agent.deploy_pretrained(system_info={"elements": {"Cu": None}, "n_atoms": 32}, research_goal="g",
                            structure_file=str(tmp_path / "Cu.extxyz"), backend="mace", model_name="nope",
                            runner="ase", simulation_params=plan["params"])
    s = (tmp_path / "run_md.py").read_text()
    for token in ("temperature_K=500.0", "timestep=0.5 * units.fs", "pressure_au=20.0 * units.bar",
                  "IsotropicMTKNPT", "dyn.run(2000)", "dyn.run(8000)"):
        assert token in s, token


def test_barostat_relax_cell_and_device_reach_the_script(tmp_path):
    from scilink.agents.sim_agents.md_simulation_agent import MDSimulationAgent
    write(str(tmp_path / "Cu.extxyz"), bulk("Cu", cubic=True) * (2, 2, 2))
    md = MDSimulationAgent(working_dir=str(tmp_path), api_key="sk-not-real", model_name="gpt-4o")
    kw = dict(structure_file=str(tmp_path / "Cu.extxyz"), research_goal="g", potential=pot(), runner="ase")
    md.generate_simulation(task="md", temperature=300.0, pressure=1.0, barostat="flexible", **kw)
    s = (tmp_path / "run_md.py").read_text()
    assert " MTKNPT(" in s and "_default_device()" in s and "'cuda')" not in s
    md.generate_simulation(task="relax", relax_cell=False, device="cpu", **kw)
    s = (tmp_path / "run_relax.py").read_text()
    assert "RELAX_CELL = False" in s and "'MACE_DEVICE', 'cpu')" in s


def test_packed_start_is_relaxed_before_velocities(tmp_path):
    """Two atoms pushed together in an LJ solid: without the relaxation the start is thousands of K."""
    a = bulk("Ar", "fcc", a=5.3, cubic=True) * (3, 3, 3)
    a.positions[1] += 0.45 * (a.positions[0] - a.positions[1])
    script, out = run(tmp_path, a, pot(**LJ), task="md", temperature=40.0, timestep=2.0, n_steps=100,
                      output_interval=10)
    head, rows = thermo(tmp_path / "thermo.log")
    assert rows[:, head.index("T(K)")].max() < 100
    assert re.search(r"minimization: \d+ steps, -?[\d.]+ -> -?[\d.]+ eV, max force [\d.]+ eV/A, converged", out)
    assert "LBFGS" in (tmp_path / "minimize.log").read_text()        # the minimisation's own log
    assert not (tmp_path / "thermo_equil.log").exists()


def test_frozen_atoms_do_not_move_in_minimization_or_md(tmp_path):
    a = bulk("Cu", cubic=True) * (3, 3, 3)
    a.rattle(0.1, seed=1)
    a.set_constraint(FixAtoms(range(8)))
    run(tmp_path, a, pot(), task="md", temperature=600.0, n_steps=20, output_interval=5)
    frames = read(str(tmp_path / "traj.traj"), ":")
    assert np.allclose(frames[-1].positions[:8], a.positions[:8], atol=1e-6)
    assert not np.allclose(frames[-1].positions[8:], a.positions[8:], atol=1e-3)
    assert np.allclose(frames[-1].cell, a.cell)


def test_thermo_columns_are_appended_and_rows_match_frames(tmp_path):
    a = bulk("Cu", cubic=True) * (3, 3, 3)
    run(tmp_path, a, pot(), task="md", temperature=300.0, timestep=2.0, n_steps=100, equil_steps=50,
        output_interval=10)
    head, rows = thermo(tmp_path / "thermo.log")
    assert head == ["step", "time(ps)", "PE(eV)", "KE(eV)", "T(K)", "V(A3)", "P(bar)"]
    assert len(rows) == len(read(str(tmp_path / "traj.traj"), ":")) == 11
    assert rows[0, 0] == 0 and rows[-1, 0] == 100 and rows[-1, 1] == pytest.approx(0.2)
    assert np.allclose(rows[:, 5], a.get_volume(), atol=1e-2) and np.isfinite(rows[:, 6]).all()
    assert thermo(tmp_path / "thermo_equil.log")[1][-1, 0] == 50
    from scilink.skills.molecular_dynamics.ase.ase import read_health_observable
    assert read_health_observable(str(tmp_path), "temperature") == pytest.approx(rows[5:, 4].mean(), abs=1e-6)


def test_potential_without_stress_logs_nan_and_stays_readable(tmp_path):
    m = molecule("H2O")                                  # no cell: no volume, no stress
    run(tmp_path, m, pot(els=("O", "H")), task="md", temperature=300.0, timestep=0.5, n_steps=10,
        output_interval=5, name="m.xyz")
    from scilink.skills.molecular_dynamics.ase.ase import read_health_observable
    _, rows = thermo(tmp_path / "thermo.log")
    assert np.isnan(rows[:, 5:]).all() and read_health_observable(str(tmp_path), "temperature") is not None


@needs_mtk
def test_npt_relaxes_a_compressed_crystal_in_any_orientation(tmp_path):
    """Primitive fcc cell (not upper triangular), 2 % compressed: the old NPT raised on it."""
    a = bulk("Cu", a=3.52) * (4, 4, 4)
    run(tmp_path, a, pot(), task="md", temperature=300.0, pressure=1.0, timestep=2.0, n_steps=1500,
        equil_steps=1500, output_interval=10)
    _, rows = thermo(tmp_path / "thermo.log")
    p = rows[:, 6]
    assert rows[:, 5].mean() > a.get_volume() * 1.02 and abs(p.mean()) < 6000     # started near +200 kbar
    frames = read(str(tmp_path / "traj.traj"), ":")
    assert np.allclose(frames[-1].cell.angles(), a.cell.angles(), atol=1e-6)


@needs_mtk
def test_flexible_barostat_is_selectable(tmp_path):
    script, _ = run(tmp_path, bulk("Cu", cubic=True) * (3, 3, 3), pot(), task="md", temperature=300.0,
                    pressure=1.0, barostat="flexible", n_steps=5, output_interval=5)
    assert re.search(r"\bMTKNPT\(", script)


def test_logged_pressure_is_the_stress_of_the_frame(tmp_path):
    from ase import units
    from ase.calculators.emt import EMT
    run(tmp_path, bulk("Cu", a=3.4, cubic=True) * (3, 3, 3), pot(), task="md", temperature=300.0, n_steps=10,
        output_interval=5)
    frame = read(str(tmp_path / "traj.traj"), -1)
    frame.calc = EMT()
    want = -frame.get_stress(voigt=False, include_ideal_gas=True).trace() / 3 / units.bar
    assert want > 1e5                                                    # compressed: positive pressure
    assert thermo(tmp_path / "thermo.log")[1][-1, 6] == pytest.approx(want, rel=1e-3)


def slab(vacuum=10.0, frozen=False):
    a = fcc111("Cu", (3, 3, 4), vacuum=vacuum)
    a.pbc = True
    if frozen:
        a.set_constraint(FixAtoms([i for i, t in enumerate(a.get_tags()) if t == 4]))
    return a


@pytest.mark.parametrize("atoms", [slab(), slab(frozen=True)])
def test_no_barostat_on_a_slab(tmp_path, atoms):
    script, _ = run(tmp_path, atoms, pot(), task="md", temperature=300.0, pressure=1.0, n_steps=5,
                    output_interval=5)
    assert "MTKNPT" not in script and "Langevin(" in script
    params, warn = to_params(dict(MD, ensemble="npt", pressure_bar=1.0, barostat="isotropic"), atoms)
    assert "pressure" not in params and "keeps the cell fixed" in warn[0]


def test_cell_limits():
    assert mp.cell_limits(bulk("Cu", cubic=True) * (3, 3, 3)) == ("full", "")
    assert mp.cell_limits(bulk("Cu"))[0] == "full"                         # one atom, skewed cell
    assert mp.cell_limits(slab())[0] == "in_plane"
    s = slab()
    s.pbc = [True, True, False]
    assert mp.cell_limits(s)[0] == "in_plane"
    s = slab()
    s.positions[:, 2] += 15.0                                             # slab wraps the z boundary
    s.wrap()
    assert mp.cell_limits(s)[0] == "in_plane"
    assert mp.cell_limits(slab(frozen=True))[0] == "none"
    s = bulk("Cu", cubic=True) * (3, 3, 3)
    s.pbc = [True, True, False]                                           # no vacuum, but not periodic
    assert mp.cell_limits(s)[0] == "in_plane"
    m = molecule("H2O")
    assert mp.cell_limits(m)[0] == "none"
    m.center(vacuum=8.0)
    m.pbc = True
    assert mp.cell_limits(m)[0] == "none"
    s = slab()
    s.rotate(90, "x", rotate_cell=True)                                   # vacuum along y
    assert mp.cell_limits(s)[0] == "none"


def test_relax_positions_only_keeps_the_cell(tmp_path):
    a = bulk("Cu", a=3.7, cubic=True) * (2, 2, 2)
    a.rattle(0.1, seed=2)
    run(tmp_path, a, pot(), task="relax", relax_cell=False, n_steps=200, fmax=0.02)
    res = json.loads((tmp_path / "relax_result.json").read_text())
    assert res["cell_relaxed"] == "none" and res["final_cellpar"] == pytest.approx(res["initial_cellpar"])


def test_relax_cell_finds_the_lattice_constant(tmp_path):
    run(tmp_path, bulk("Cu", a=3.7, cubic=True), pot(), task="relax", n_steps=200, fmax=0.005)
    res = json.loads((tmp_path / "relax_result.json").read_text())
    assert res["cell_relaxed"] == "full" and res["lattice_constant_A"] == pytest.approx(3.59, abs=0.02)


def test_relax_never_touches_vacuum_frozen_atoms_or_an_empty_box(tmp_path):
    for k, (a, mode) in enumerate([(slab(), "in_plane"), (slab(frozen=True), "none")]):
        d = tmp_path / str(k)
        d.mkdir()
        run(d, a, pot(), task="relax", n_steps=60, fmax=0.02)
        res = json.loads((d / "relax_result.json").read_text())
        assert res["cell_relaxed"] == mode
        assert res["final_cellpar"][2] == pytest.approx(res["initial_cellpar"][2], abs=1e-6)
        if mode == "none":
            assert res["final_cellpar"] == pytest.approx(res["initial_cellpar"])
    d = tmp_path / "mol"
    d.mkdir()
    run(d, molecule("H2O"), pot(els=("O", "H")), task="relax", n_steps=100, fmax=0.05, name="m.xyz")
    assert json.loads((d / "relax_result.json").read_text())["cell_relaxed"] == "none"


def test_device_defaults_to_what_the_machine_has(tmp_path):
    write(str(tmp_path / "s.extxyz"), bulk("Cu", cubic=True))
    for kw, env, want in (({}, None, None), ({}, "cpu", "cpu"), ({"device": "xpu"}, None, "xpu"),
                          ({"device": "xpu"}, "cpu", "cpu")):
        p = generate_ase_script(pot(), str(tmp_path), structure_file=str(tmp_path / "s.extxyz"), n_steps=1, **kw)
        e = {k: v for k, v in os.environ.items() if k != "MACE_DEVICE"}
        if env:
            e["MACE_DEVICE"] = env
        out = subprocess.run([sys.executable, Path(p).name], cwd=tmp_path, env=e, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-800:]
        got = re.search(r"^device:\s+(\S+)", out.stdout, re.M).group(1)
        if want is None:
            try:
                import torch
                want = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                want = "cpu"
        assert got == want


def test_validator_critic_and_bounds_load_ase_guidance():
    from scilink.agents.sim_agents.critics import InputValidator, RunCritic
    from scilink.agents.sim_agents.health_bounds import HealthBoundsDeriver
    for cls, word in ((InputValidator, "dyn.run"), (RunCritic, "thermo_equil.log"), (HealthBoundsDeriver, "dyn.run")):
        c = cls.__new__(cls)
        import logging
        c.logger = logging.getLogger("t")
        assert word in c._load_skill_section("ase", "molecular_dynamics")


# ---- stale results, stdout, time limit, plan reading, cold start ----

def started_then_failed(tmp_path, task, stale):
    """The script with a calculator that fails, in a directory holding an earlier run's results."""
    for n in stale:
        (tmp_path / n).write_text("old")
    write(str(tmp_path / "s.extxyz"), bulk("Cu", cubic=True))
    p = generate_ase_script(pot(expr="1/0", imp="x = 1"), str(tmp_path), structure_file=str(tmp_path / "s.extxyz"),
                            task=task)
    r = subprocess.run([sys.executable, Path(p).name], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode and "ZeroDivisionError" in r.stderr
    return [n for n in stale if (tmp_path / n).exists()]


def test_a_failed_run_leaves_no_stale_results(tmp_path):
    (tmp_path / "md").mkdir()
    (tmp_path / "relax").mkdir()
    assert started_then_failed(tmp_path / "md", "md",
                               ["thermo.log", "thermo_equil.log", "traj.traj", "minimize.log"]) == []
    assert started_then_failed(tmp_path / "relax", "relax", ["relax_result.json", "relaxed.xyz", "relax.log"]) == []


def test_the_input_structure_is_never_removed(tmp_path):
    run(tmp_path, bulk("Cu", cubic=True), pot(), name="relaxed.xyz", task="relax", relax_cell=False, n_steps=5)
    assert (tmp_path / "relax_result.json").is_file()


def test_stdout_has_labelled_rows_and_summaries(tmp_path):
    _, out = run(tmp_path, bulk("Cu", cubic=True) * (2, 2, 2), pot(), task="md", temperature=300.0, timestep=1.0,
                 n_steps=600, equil_steps=200, output_interval=2)
    assert re.search(r"^# stage step time\(ps\) PE\(eV\) KE\(eV\) T\(K\) V\(A3\) P\(bar\)", out, re.M)
    printed = [l.split() for l in out.splitlines() if l.startswith(("equil ", "prod "))]
    assert 30 <= len(printed) <= 45 and len(out) < 8000
    steps = {s: [int(l[1]) for l in printed if l[0] == s] for s in ("equil", "prod")}
    assert steps["equil"] == list(range(0, 201, 20)) and steps["prod"] == list(range(0, 601, 20))
    _, rows = thermo(tmp_path / "thermo.log")
    assert len(rows) == 301                                              # the file keeps every interval
    half = rows[len(rows) // 2:]
    last = out.strip().splitlines()[-2:]
    assert last[0].startswith("summary equilibration") and last[1].startswith("summary production")
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*(?= \+/-| K| eV| A3| bar)", last[1])]
    want = [f(half[:, c]) for c in (4, 2, 5, 6) for f in (np.mean, np.std)]
    assert nums == pytest.approx(want, abs=1.0)


def test_no_summary_for_a_stage_that_did_not_run(tmp_path):
    _, out = run(tmp_path, bulk("Cu", cubic=True), pot(), task="md", n_steps=5, output_interval=5)
    assert "summary production" in out and "equilibration" not in out


def half_frozen():
    a = fcc111("Cu", (10, 10, 6), vacuum=10.0)
    a.pbc = True
    a.set_constraint(FixAtoms([i for i, t in enumerate(a.get_tags()) if t > 3]))
    return a


@pytest.mark.parametrize("atoms", [bulk("Cu", cubic=True) * (5, 5, 5), half_frozen()], ids=["bulk", "half-frozen"])
def test_a_relaxed_start_reaches_the_temperature_in_equilibration(tmp_path, atoms):
    run(tmp_path, atoms, pot(), task="md", temperature=500.0, timestep=2.0, n_steps=10, equil_steps=500,
        output_interval=5)
    t = thermo(tmp_path / "thermo_equil.log")[1][:, 4]
    assert t[len(t) // 2:].mean() == pytest.approx(500.0, rel=0.05) and t.max() < 1100.0


def test_production_friction_is_unchanged(tmp_path):
    write(str(tmp_path / "s.extxyz"), bulk("Cu", cubic=True))
    s = Path(generate_ase_script(pot(), str(tmp_path), structure_file=str(tmp_path / "s.extxyz"))).read_text()
    assert "friction=0.01 / units.fs if equil else 0.01," in s


class Batch:
    def __init__(self, timeout=86400, **resources):
        self.timeout, self.resources = timeout, resources


def test_run_limits():
    from scilink.agents.sim_agents.refinement import LocalExecutor
    assert mp.run_limits(None) == (None, None)
    assert mp.run_limits(LocalExecutor(timeout=120))[0] == 120 and mp.run_limits(LocalExecutor())[1] in ("cpu", "cuda")
    assert mp.run_limits(Batch(time="02:00:00", gres="gpu:1")) == (7200, "cuda")
    assert mp.run_limits(Batch(time="1-00:00:10", timeout=10**6)) == (86410, "cpu")
    assert mp.run_limits(Batch(time="04:00:00", timeout=600))[0] == 600
    assert mp.run_limits(Batch())[0] == 3600 and mp.run_limits(Batch(time="soon"))[0] == 86400


def test_planner_knows_the_limit_and_an_overlong_plan_warns_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv(mp.MAX_PS_ENV, raising=False)
    write(str(tmp_path / "s.extxyz"), bulk("Cu", cubic=True) * (2, 2, 2))
    agent = mlip_agent.MLIPAgent(working_dir=str(tmp_path), api_key="sk-not-real", model_name="gpt-4o")
    seen = []
    monkeypatch.setattr(agent, "_generate_json", lambda p: seen.append(p) or MD)      # 10000 steps, 32 atoms
    out = agent.plan_run_settings("r", str(tmp_path / "s.extxyz"), executor=Batch(time="00:10:00"))
    assert "32 atoms" in seen[0] and "600 s" in seen[0] and "Device: cpu" in seen[0]
    assert out["params"]["n_steps"] == 8000 and out["params"]["equil_steps"] == 2000
    w = out["warnings"][0]
    assert "10000 MD steps (5 ps)" in w and "3200 s on cpu" in w and "limited to 600 s" in w
    for ex in (Batch(time="01:00:00"), Batch(time="00:10:00", gres="gpu:1"), None):
        assert agent.plan_run_settings("r", str(tmp_path / "s.extxyz"), executor=ex)["warnings"] == []
    monkeypatch.setattr(agent, "_generate_json", lambda p: {})
    out = agent.plan_run_settings("r", str(tmp_path / "s.extxyz"), executor=Batch(time="00:00:30"))
    assert "limited to 30 s" in out["warnings"][1]                       # the default run is checked too


def test_the_executor_reaches_mlip_planning(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(sp, "_generate_mlip_inputs", lambda **kw: got.append(kw["executor"]) or {})
    kw = dict(method="llm", structure_file="s", request="r", output_dir=str(tmp_path), api_key=None, base_url=None,
              model_name="m", executor="X")
    sp._generate_inputs(scale="molecular_dynamics", software="lammps", potential_selection={"family": "mlip"}, **kw)
    sp._generate_inputs(scale="machine_learning_potentials", software="mace", **kw)
    assert got == ["X", "X"]
    seen = {}
    monkeypatch.setattr(sp, "_generate_inputs", lambda **k: seen.update(k) or {"status": "error"})
    sp._run_workflow_once("r", scale="molecular_dynamics", software="lammps", structure_file=str(tmp_path / "s"),
                          force_field_files={"n": "x"}, output_dir=str(tmp_path), validate=False, executor="X",
                          run_command="x {script}", run_command_source="user")
    assert seen["executor"] == "X"


def test_lenient_reading_of_the_fields_a_task_uses():
    p, bad = mp.read_plan(dict(MD, task="MD", ensemble="NPT", temperature_K="500", pressure_bar="1.0", barostat=None,
                               surprise=1, fmax_eV_per_A=99))
    assert bad == [] and p["temperature_K"] == 500.0 and p["barostat"] == "isotropic" and "surprise" not in p
    for extra in ({"pressure_bar": "ambient"}, {"pressure_bar": [1, 2]}, {"fmax_eV_per_A": 0}, {"barostat": "x"}):
        assert mp.read_plan(dict(MD, **extra))[1] == []                  # nvt uses none of these
    assert mp.read_plan({"task": "Relax", "fmax_eV_per_A": 0.02, "temperature_K": 0, "pressure_bar": "x"})[1] == []
    for v in (float("nan"), 1e9, [1, 2], True):
        assert mp.read_plan({"task": "cell_relax", "fmax_eV_per_A": 0.02, "pressure_bar": v})[1]


def test_one_re_ask_repairs_a_bad_reply(tmp_path):
    for first in (ValueError("Expecting value"), dict(MD, timestep_fs=50)):
        prompts, replies = [], [first, MD]

        def ask(p):
            prompts.append(p)
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        out = mp.plan_run(ask, "r", str(tmp_path / "none"))
        assert out["source"] == "planned" and out["warnings"] == [] and len(prompts) == 2
        assert ("Expecting value" if isinstance(first, Exception) else "timestep_fs = 50") in prompts[1]


@pytest.mark.parametrize("task", ["relax", "cell_relax"])
def test_a_relaxation_never_falls_back_to_md(tmp_path, task):
    replies = [{"task": task.upper(), "fmax_eV_per_A": 9}, ValueError("not JSON")]

    def ask(p):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    out = mp.plan_run(ask, "r", str(tmp_path / "none"))
    assert out["source"] == "default" and out["params"]["task"] == "relax"
    assert out["params"]["relax_cell"] is (task == "cell_relax") and out["params"]["fmax"] == 0.02


def test_not_covered_is_read_leniently():
    assert "not_covered" in mp.build_prompt("r", "s")
    for v, want in ((None, []), ([], []), ("none", []), ("the quench", ["the quench"]), ([" 600 K ", 3, ""], ["600 K"]),
                    (7, [])):
        assert mp.read_not_covered(dict(MD, not_covered=v)) == want


@pytest.mark.parametrize("barostat", ["isotropic", "flexible"])
def test_old_ase_fails_before_the_model_is_loaded(tmp_path, barostat):
    write(str(tmp_path / "s.extxyz"), bulk("Cu", cubic=True) * (3, 3, 3))
    p = generate_ase_script(pot(imp="print('model loaded')"), str(tmp_path), structure_file=str(tmp_path / "s.extxyz"),
                            pressure=1.0, barostat=barostat)
    code = ("import sys, runpy; sys.modules['ase.md.nose_hoover_chain'] = None; "
            f"runpy.run_path({Path(p).name!r}, run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 1 and "install a newer ASE" in r.stderr and "Traceback" not in r.stderr
    assert "model loaded" not in r.stdout


def test_barostat_reaches_the_script_through_deploy_pretrained(tmp_path, monkeypatch):
    write(str(tmp_path / "Cu.extxyz"), bulk("Cu", cubic=True) * (2, 2, 2))
    agent = mlip_agent.MLIPAgent(working_dir=str(tmp_path), api_key="sk-not-real", model_name="gpt-4o")
    monkeypatch.setattr(mlip_agent.mlip_tools, "deploy", lambda **k: pot())
    monkeypatch.setattr(agent, "_load_backend_skill", lambda b: None)
    agent.deploy_pretrained(system_info={"elements": {"Cu": None}, "n_atoms": 32}, research_goal="g",
                            structure_file=str(tmp_path / "Cu.extxyz"), backend="mace", model_name="nope",
                            runner="ase", simulation_params={"pressure": 1.0, "barostat": "flexible"})
    s = (tmp_path / "run_md.py").read_text()
    assert re.search(r"return MTKNPT\(", s)


def test_cell_relax_pressure_is_carried_and_applied(tmp_path):
    params, _ = to_params({"task": "cell_relax", "fmax_eV_per_A": 0.005, "pressure_bar": 2.0e5},
                          bulk("Cu", cubic=True))
    assert params["pressure"] == 2.0e5
    run(tmp_path, bulk("Cu", a=3.59, cubic=True), pot(), **params)
    a = json.loads((tmp_path / "relax_result.json").read_text())["lattice_constant_A"]
    from ase import units
    from ase.calculators.emt import EMT
    frame = read(str(tmp_path / "relaxed.xyz"))
    frame.calc = EMT()
    assert a < 3.55 and -frame.get_stress(voigt=False).trace() / 3 / units.bar == pytest.approx(2.0e5, rel=0.05)


def test_minimization_goes_to_convergence_in_a_rattled_box(tmp_path):
    a = bulk("Cu", cubic=True) * (3, 3, 3)
    a.rattle(0.4, seed=3)
    _, out = run(tmp_path, a, pot(), task="md", n_steps=1)
    steps, word = re.search(r"minimization: (\d+) steps.*, (converged|step limit reached)", out).groups()
    assert int(steps) > 5 and word == "converged"


def test_a_long_run_writes_a_bounded_number_of_frames():
    p, _ = to_params(dict(MD, production_ps=1000))
    assert p["n_steps"] == 2000000 and p["n_steps"] / p["output_interval"] <= 2000


def test_vacuum_threshold():
    """A packed box's edge gap (up to ~4 A) is not vacuum; 9 A is."""
    for gap, want in ((4.0, "full"), (9.0, "in_plane")):
        a = fcc111("Cu", (2, 2, 3), vacuum=gap / 2)
        a.pbc = True
        assert mp.cell_limits(a)[0] == want
