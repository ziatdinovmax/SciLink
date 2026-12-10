"""#856 review round 2: the ASE pin, no net momentum in NPT, a minimum
equilibration, the vacuum threshold, hydrogen and the time step, the
minimisation log and LSF time limits."""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_mlip_run_settings import MD, REPO, needs_mtk, pot, run  # noqa: E402

from ase import Atoms  # noqa: E402
from ase.build import bulk, fcc111, molecule  # noqa: E402
from ase.io import read, write  # noqa: E402

from scilink.agents.sim_agents import _mlip_run_plan as mp  # noqa: E402


def test_the_ase_pin_is_the_version_this_needs():
    deps = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["dependencies"]
    assert any(d.replace(" ", "").startswith("ase>=3.26") for d in deps)


@needs_mtk
def test_an_npt_run_has_no_net_momentum(tmp_path):
    """Maxim: 32 Cu at 600 K kept ~10 % of its kinetic energy in drift without Stationary."""
    a = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    script, _ = run(tmp_path, a, pot(), task="md", temperature=600.0, pressure=1.0, timestep=2.0,
                    equil_steps=20, n_steps=40, output_interval=10)
    assert "Stationary(atoms)" in script
    frames = read(str(tmp_path / "traj.traj"), index=":")
    for f in frames:
        p = f.get_momenta()
        drift_ke = (p.sum(axis=0) ** 2).sum() / (2 * f.get_masses().sum())
        assert drift_ke < 1e-6 * max(f.get_kinetic_energy(), 1e-12)


@pytest.mark.parametrize("equil,used", [(0.0, 0.5), (0.2, 0.5), (0.5, 0.5), (2.0, 2.0)])
def test_equilibration_has_a_floor_and_the_plan_is_kept(equil, used):
    plan, problems = mp.read_plan(dict(MD, equilibration_ps=equil, temperature_K=600.0))
    assert not problems
    params, warnings = mp.to_simulation_params(plan)
    assert params["equil_steps"] == round(used * 1000 / MD["timestep_fs"]) and params["temperature"] == 600.0
    assert any("raised to 0.5 ps" in w for w in warnings) is (equil < 0.5)


def test_the_prompt_states_the_floor():
    assert "at\nleast 0.5 ps of equilibration" in mp.build_prompt("r", "s")


def test_a_length_cap_keeps_the_floor(monkeypatch):
    monkeypatch.setenv(mp.MAX_PS_ENV, "0.6")
    params, _ = mp.to_simulation_params(dict(mp.read_plan(dict(MD, equilibration_ps=2.0, production_ps=4.0))[0]))
    assert params["equil_steps"] * MD["timestep_fs"] / 1000 >= 0.5 and params["n_steps"] >= 1


@pytest.mark.parametrize("gap,want", [(4.0, "full"), (7.0, "in_plane"), (9.0, "in_plane")])
def test_vacuum_threshold(gap, want):
    """Packed liquid boxes leave up to ~4 A at the cell edges (12 benchmark boxes: 0.8-4.0 A);
    a slab with ~7 A of vacuum must still count as a slab."""
    a = fcc111("Cu", (2, 2, 3), vacuum=gap / 2)
    a.pbc = True
    assert mp.cell_limits(a)[0] == want


def _water_box(tmp_path):
    w = Atoms()
    for i in range(8):
        m = molecule("H2O")
        m.translate([(i % 2) * 3.1, (i // 2 % 2) * 3.1, (i // 4) * 3.1])
        w += m
    w.set_cell([6.2] * 3)
    w.pbc = True
    write(str(tmp_path / "w.extxyz"), w)
    return str(tmp_path / "w.extxyz")


def test_hydrogen_with_a_long_timestep_is_reduced_and_the_plan_kept(tmp_path):
    """Reviewer's case: 'water density at 400 K, 1 bar, 1 fs' must keep 400 K and NPT."""
    f = _water_box(tmp_path)
    reply = dict(MD, timestep_fs=1.0, temperature_K=400.0, ensemble="npt", pressure_bar=1.0, barostat="isotropic")
    asked = []
    out = mp.plan_run(lambda p: asked.append(p) or reply, "water density at 400 K, 1 bar, 1 fs", f)
    assert out["source"] == "planned" and len(asked) == 1
    assert out["params"]["timestep"] == 0.5 and out["params"]["temperature"] == 400.0
    assert out["params"].get("pressure") == 1.0
    assert any("reduced to 0.5 fs" in w for w in out["warnings"])


def test_hydrogen_defaults_to_a_short_timestep(tmp_path):
    f = _water_box(tmp_path)
    out = mp.plan_run(lambda p: {"task": "md"}, "liquid water", f)
    assert out["source"] == "default" and out["params"]["timestep"] == 0.5


def test_a_lammps_data_file_with_masses_keeps_the_hydrogen_rule(tmp_path):
    p = tmp_path / "w.data"
    p.write_text("x\n\n3 atoms\n2 atom types\n\n0 9 xlo xhi\n0 9 ylo yhi\n0 9 zlo zhi\n\n"
                 "Masses\n\n1 15.999\n2 1.008\n\nAtoms # atomic\n\n1 1 4 4 4\n2 2 4.96 4 4\n3 2 3.76 4.93 4\n")
    out = mp.plan_run(lambda q: dict(MD, timestep_fs=2.0), "water", str(p))
    assert out["params"]["timestep"] == 0.5


def test_a_lammps_data_file_gives_no_hydrogen_answer(tmp_path):
    """A one-type Cu data file without Masses reads as H: the rule must not apply."""
    p = tmp_path / "cu.data"
    p.write_text("x\n\n4 atoms\n1 atom types\n\n0 3.6 xlo xhi\n0 3.6 ylo yhi\n0 3.6 zlo zhi\n\n"
                 "Atoms # atomic\n\n1 1 0 0 0\n2 1 1.8 1.8 0\n3 1 1.8 0 1.8\n4 1 0 1.8 1.8\n")
    out = mp.plan_run(lambda q: dict(MD, timestep_fs=2.0), "Cu at 500 K", str(p))
    assert out["params"]["timestep"] == 2.0


def test_no_hydrogen_keeps_a_longer_timestep(tmp_path):
    a = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    write(str(tmp_path / "cu.extxyz"), a)
    out = mp.plan_run(lambda p: dict(MD, timestep_fs=2.0), "Cu at 500 K", str(tmp_path / "cu.extxyz"))
    assert out["source"] == "planned" and out["params"]["timestep"] == 2.0


@pytest.mark.parametrize("text,lsf,seconds", [
    ("30:00", False, 1800.0), ("90", False, 5400.0), ("01:00:00", False, 3600.0),     # Slurm
    ("1-00:00:00", False, 86400.0), ("1-12", False, 129600.0), ("1-12:30", False, 131400.0),
    ("0-12:00", False, 43200.0), ("0-04", False, 14400.0),                                 # zero days
    ("12:30", True, 45000.0), ("90", True, 5400.0), ("soon", False, None), ("", False, None),
    ("12:30", None, None), ("90", None, None), ("01:00:00", None, 3600.0), ("1-12", None, 129600.0)])
def test_scheduler_time_limits(text, lsf, seconds):
    assert mp._hms(text, lsf=lsf) == seconds


def test_an_unknown_scheduler_leaves_an_ambiguous_limit_unknown():
    from types import SimpleNamespace
    ex = SimpleNamespace(resources={"time": "12:30"}, _scheduler=None, timeout=None)
    assert mp.run_limits(ex)[0] is None
    class LSFScheduler:
        pass
    ex._scheduler = LSFScheduler()
    assert mp.run_limits(ex)[0] == 45000.0


def test_the_cap_message_states_what_runs(monkeypatch):
    monkeypatch.setenv(mp.MAX_PS_ENV, "0.3")
    _, w = mp.to_simulation_params(mp.read_plan(dict(MD, equilibration_ps=2.0, production_ps=4.0))[0])
    msg = next(x for x in w if "shortened" in x)
    assert "shortened to 0.51 ps (0.5 + 0.01)" in msg and "floor keeps it above the cap" in msg
