"""DIPOL is filled in from the structure when a deck uses the dipole correction.

Real case: CO on a hexagonal Pt(111) slab. Without DIPOL the SCF failed in every
run; with the slab's centre of mass the same deck ran cleanly.
"""
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
from ase.build import add_adsorbate, fcc111, molecule
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).parent))
from test_dft_phases import KP, _agent

from scilink.skills.periodic_dft.vasp.vasp_dipole import complete_inputs
from scilink.skills.periodic_dft.vasp.vasp_phases import _tags

DIP = "IBRION = 2\nIDIPOL = 3\nLDIPOL = .TRUE.\n"


def _poscar(atoms):
    s = StringIO()
    write(s, atoms, format="vasp", direct=True)
    return s.getvalue()


def _slab(shift=0.0):
    a = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    add_adsorbate(a, molecule("CO"), 1.8, "ontop")
    a.positions[:, 2] += shift
    a.wrap()
    return a


def _dipol(files):
    return [float(x) for x in _tags(files["INCAR"])["DIPOL"][0].split()]


def test_centre_of_mass_is_fractional():
    a = _slab()
    files, added = complete_inputs({"INCAR": DIP, "POSCAR": _poscar(a)})
    x, y, z = _dipol(files)
    assert (x, y) == (0.5, 0.5)
    assert z == pytest.approx(a.get_center_of_mass()[2] / a.cell[2, 2], abs=1e-3) and added


@pytest.mark.parametrize("shift", [-9.0, 11.0, 15.0])
def test_a_slab_across_the_boundary_is_whole(shift):
    a, b = _slab(), _slab(shift)
    z0 = _dipol(complete_inputs({"INCAR": DIP, "POSCAR": _poscar(a)})[0])[2]
    z1 = _dipol(complete_inputs({"INCAR": DIP, "POSCAR": _poscar(b)})[0])[2]
    d = (z1 - z0 - shift / a.cell[2, 2] + 0.5) % 1.0 - 0.5
    assert abs(d) < 1e-3


@pytest.mark.parametrize("incar", [
    DIP + "DIPOL = 0.5 0.5 0.3\n", "IBRION = 2\n", "LDIPOL = .TRUE.\n", "IDIPOL = x\n",
    "IDIPOL = 7\n", "idipol = 3; dipol = 0 0 0\n", "# IDIPOL = 3\n"])
def test_nothing_is_added_or_overwritten(incar):
    d = {"INCAR": incar, "POSCAR": _poscar(_slab())}
    assert complete_inputs(d) == (d, [])


def test_idipol_alone_and_trailing_text():
    for incar in ("IDIPOL = 3\n", "IBRION = 2; IDIPOL = 3 # z\n", "idipol = 3 along z"):
        files, added = complete_inputs({"INCAR": incar, "POSCAR": _poscar(_slab())})
        assert added and len(_dipol(files)) == 3 and files["INCAR"].endswith(incar)
        assert "added by SciLink" in files["INCAR"]


def _jump_clearance(atoms, z):
    f = atoms.get_scaled_positions()[:, 2]
    d = np.abs((f - (z + 0.5) + 0.5) % 1.0 - 0.5)
    return d.min() * atoms.cell[2, 2]


@pytest.mark.parametrize("layers", [1, 2, 3, 4, 5])
def test_the_jump_never_lands_on_atoms(layers):
    a = fcc111("Pt", (3, 3, 4))
    top = a.positions[:, 2].max()
    from ase import Atoms
    for k in range(layers):
        for x, y in ((1, 1), (4, 2), (6, 5)):
            a += Atoms("OH2", [(x, y, top + 2.5 + 3 * k), (x + .8, y, top + 2.9 + 3 * k), (x - .8, y, top + 2.9 + 3 * k)])
    a.center(vacuum=5.0, axis=2)
    for shift in (0.0, 7.0):
        b = a.copy(); b.positions[:, 2] += shift; b.wrap(pbc=True)
        z = _dipol(complete_inputs({"INCAR": DIP, "POSCAR": _poscar(b)})[0])[2]
        assert _jump_clearance(b, z) > 2.0 - 0.01


def test_skewed_cell_gap_is_measured_along_the_normal():
    a = _slab()
    a.set_cell([a.cell[0], a.cell[1], a.cell[2] + 2 * a.cell[0]])      # c leans: |c| is longer than its height
    zt = _dipol(complete_inputs({"INCAR": DIP, "POSCAR": _poscar(a)})[0])[2]
    assert zt == pytest.approx(_dipol(complete_inputs({"INCAR": DIP, "POSCAR": _poscar(_slab())})[0])[2], abs=1e-3)
    thin = fcc111("Pt", (3, 3, 4)); thin.center(vacuum=1.8, axis=2)       # 3.6 A gap: no vacuum,
    thin.set_cell([thin.cell[0], thin.cell[1], thin.cell[2] + 3 * thin.cell[0]])   # though |c| makes it look wide
    d = {"INCAR": DIP, "POSCAR": _poscar(thin)}
    assert complete_inputs(d) == (d, [])


def test_a_carried_correction_brings_its_centre():
    from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
    g = {"INCAR": "IBRION = 2\n"}
    ran = {"INCAR": "IBRION = 2\nIDIPOL = 3\nLDIPOL = .TRUE.\n", "POSCAR": _poscar(_slab())}
    out = carry_phase_fixes(g, ran, {"INCAR": "IBRION = 5\n"})
    assert len(_dipol(out["input_files"])) == 3 and any("DIPOL = " in c for c in out["carried"])


def test_dropping_only_the_centre_is_not_carried():
    from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
    full = "IDIPOL = 3\nLDIPOL = .TRUE.\nDIPOL = 0.5 0.5 0.4\n"
    out = carry_phase_fixes({"INCAR": full}, {"INCAR": full.replace("DIPOL = 0.5 0.5 0.4\n", "")}, {"INCAR": full})
    assert "DIPOL = 0.5 0.5 0.4" in out["input_files"]["INCAR"]


def test_a_failing_hook_never_blocks_generation(tmp_path, monkeypatch):
    import scilink.skills._shared._registry as reg
    p = tmp_path / "s.extxyz"
    write(str(p), _slab(), format="extxyz")
    real = reg.get_tool_function
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(reg, "get_tool_function", lambda n, **k: boom if n == "complete_inputs" else real(n, **k))
    r = _agent({"input_files": {"INCAR": DIP, "KPOINTS": KP}}, monkeypatch, pseudo=True).generate_inputs(str(p), "x", software="vasp")
    assert r["status"] == "success" and "DIPOL = 0" not in r["input_files"]["INCAR"]


def test_no_vacuum_means_no_centre():
    from ase.build import bulk
    d = {"INCAR": DIP, "POSCAR": _poscar(bulk("Pt", cubic=True) * (2, 2, 4))}
    assert complete_inputs(d) == (d, [])


def test_other_axes_and_molecules():
    a = _slab()
    b = a.copy()
    b.set_cell(np.roll(a.cell.array, 1, axis=0)); b.positions = a.positions
    b.positions = a.get_scaled_positions()[:, [2, 0, 1]] @ b.cell.array
    z = _dipol(complete_inputs({"INCAR": DIP, "POSCAR": _poscar(a)})[0])[2]
    got = _dipol(complete_inputs({"INCAR": "IDIPOL = 1\n", "POSCAR": _poscar(b)})[0])
    assert got[0] == pytest.approx(z, abs=1e-3) and got[1:] == [0.5, 0.5]
    m = molecule("H2O"); m.set_cell([12, 13, 14]); m.center()
    got = _dipol(complete_inputs({"INCAR": "IDIPOL = 4\n", "POSCAR": _poscar(m)})[0])
    assert got == pytest.approx(list(m.get_center_of_mass() / np.diag(m.cell)), abs=1e-3)


def test_the_agent_fills_every_phase(tmp_path, monkeypatch):
    p = tmp_path / "s.extxyz"
    write(str(p), _slab(), format="extxyz")
    reply = {"phases": [{"name": "relax", "input_files": {"INCAR": DIP, "KPOINTS": KP}},
                        {"name": "freq", "input_files": {"INCAR": DIP.replace("2", "5", 1), "KPOINTS": KP}}]}
    r = _agent(reply, monkeypatch, pseudo=True).generate_inputs(str(p), "CO stretch", software="vasp", allow_phases=True)
    one, two = (_dipol(ph["input_files"]) for ph in r["phases"])
    assert one == two and 0.2 < one[2] < 0.8
    assert "POSCAR" not in r["phases"][1]["input_files"]
    assert sum("DIPOL" in w for w in r["warnings"]) == 2       # visible to the user
    assert len(r["syntax_check"]["completed"]) == 2 and "freq" in r["syntax_check"]["completed"][1]


def test_engines_without_the_hook_are_unchanged(tmp_path, monkeypatch):
    p = tmp_path / "s.extxyz"
    write(str(p), _slab(), format="extxyz")
    r = _agent({"input_files": {"qe.in": "&control\n/\n"}}, monkeypatch).generate_inputs(str(p), "x", software="qe")
    assert r["input_files"]["qe.in"] == "&control\n/\n" and "completed" not in (r.get("syntax_check") or {})
