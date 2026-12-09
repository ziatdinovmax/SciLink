"""Known answers for the OpenFF force-field path: what actually lands in the files.

Live tests ([ff] env: openff-toolkit, openff-interchange, openff-nagl); skipped
without it. Each pins a way a run used to look normal and be wrong: NAGL-charged
water, a rigid water with the wrong shape, atoms listed in another order than the
SMILES, ion vdW that is not the cited set, PF6- as a trigonal prism, a tilted cell
made orthogonal. The offline checks (ion table, skill text) run everywhere.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "scilink" / "skills"


# ── offline ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ion,rmin_half,eps", [     # AmberTools frcmod.ions234lm_iod_tip3p
    ("Zn2+", 1.395, 0.01491700), ("Mg2+", 1.395, 0.01491700), ("Ca2+", 1.608, 0.08337961)])
def test_divalent_ions_are_the_cited_iod_set(ion, rmin_half, eps):
    text = (ROOT / "force_field" / "openff" / "metal_ion_vdw.offxml").read_text()
    m = re.search(rf'id="ion-{re.escape(ion)}" sigma="([\d.]+) \* angstrom" epsilon="([\d.]+)', text)
    assert float(m.group(1)) == pytest.approx(2 * rmin_half / 2 ** (1 / 6), abs=1e-5)
    assert float(m.group(2)) == pytest.approx(eps, rel=1e-6)


def test_skill_text_matches_what_the_code_does():
    lammps = (ROOT / "molecular_dynamics" / "lammps" / "lammps.md").read_text()
    shake = [ln for ln in lammps.splitlines() if ln.startswith("fix SHAKE all shake")]
    assert shake and all(" a <HOH>" in ln for ln in shake)       # water angle constrained
    assert "NH4+, CH4" in lammps
    condensed = (ROOT / "structure_generation" / "condensed" / "condensed.md").read_text()
    assert "order inside each molecule must match its SMILES" in condensed
    openff = (ROOT / "force_field" / "openff" / "openff.md").read_text()
    assert "F[P-](F)(F)(F)(F)F" not in openff                    # no longer advertised
    assert 'extra_force_fields=["tip3p.offxml"]' not in openff   # never changed the charges


# ── live ─────────────────────────────────────────────────────────────────

@pytest.fixture
def ff():
    pytest.importorskip("openff.toolkit")
    pytest.importorskip("openff.interchange")
    pytest.importorskip("openff.nagl")
    try:
        from scilink.agents.sim_agents import _engine_inputs as ei
        from scilink.agents.sim_agents import _parameterized_system as ps
        from scilink.skills.force_field.openff import build_interchange as bi
    except ImportError as e:      # an [ff]-only env may lack scilink's other deps
        pytest.skip(f"scilink does not import here: {e}")
    import types
    return types.SimpleNamespace(bi=bi, ei=ei, ps=ps)


WATER = [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.9266272, 0.0]]


def _mol(smiles):
    from openff.toolkit import Molecule
    m = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    m.generate_conformers(n_conformers=1)
    return [a.symbol for a in m.atoms], m.conformers[0].m_as("angstrom")


def _box(tmp_path, blocks, cell=(30.0, 30.0, 30.0), name="s.extxyz"):
    """blocks: [(symbols, coords)], each shifted apart along x."""
    import numpy as np
    from ase import Atoms
    from ase.io import write
    sym, xyz = [], []
    for k, (s, c) in enumerate(blocks):
        sym += list(s)
        xyz.append(np.asarray(c, float) + [3.0 + 5.0 * (k % 5), 4.0 + 5.0 * (k // 5), 5.0])
    write(str(tmp_path / name), Atoms(sym, np.vstack(xyz), cell=cell, pbc=True))
    return str(tmp_path / name)


def _build(ff, tmp_path, comps, blocks, engine="lammps", **kw):
    coords = _box(tmp_path, blocks)
    res = ff.bi.build_interchange(comps, coords, working_dir=str(tmp_path), **kw)
    sys_ = ff.ps.ParameterizedSystem(
        backend="t", source_format="interchange", n_atoms=res["n_atoms"],
        total_charge=res["total_charge"], interchange_path=res["interchange_path"])
    return res, ff.ei.write_md_inputs(sys_, engine, str(tmp_path / "out"))["structure_file"]


def _data(path):
    """{section: rows} of a LAMMPS data file."""
    out, name = {}, None
    for ln in Path(path).read_text().splitlines():
        t = ln.split("#")[0].split()
        if t and re.fullmatch(r"[A-Z][A-Za-z ]+", ln.strip()):
            name = ln.strip(); out[name] = []
        elif t and name:
            out[name].append(t)
    return out


def _types_of(data, section, atoms):
    return {r[1] for r in data[section] if set(map(int, r[2:])) <= set(atoms)}


def _c(smiles, count=1, name=None):
    return {"name": name or smiles, "smiles": smiles, "count": count}


@pytest.mark.parametrize("extra,q,r,theta", [
    (None, -0.834, 0.9572, 104.52), (["spce.offxml"], -0.8476, 1.0, 109.47)])
def test_water_keeps_its_own_charges_and_shape(ff, tmp_path, extra, q, r, theta):
    res, path = _build(ff, tmp_path, [_c("O", 2)], [(["O", "H", "H"], WATER)] * 2,
                       extra_force_fields=extra)
    d = _data(path)
    assert [float(a[3]) for a in d["Atoms"]] == pytest.approx([q, -q / 2, -q / 2] * 2, abs=1e-6)
    assert [float(d["Bond Coeffs"][0][2])] == pytest.approx([r], abs=1e-3)
    assert [float(d["Angle Coeffs"][0][2])] == pytest.approx([theta], abs=2e-2)
    assert len(d["Bond Coeffs"]) == len(d["Angle Coeffs"]) == 1      # no unused generic type
    assert res["warnings"] == []


def test_mixture_charges_each_species_the_right_way(ff, tmp_path):
    etoh, tfo = _mol("CCO"), _mol("C(F)(F)(F)S(=O)(=O)[O-]")
    comps = [_c("O"), _c("CCO"), _c("[Zn+2]"), _c("C(F)(F)(F)S(=O)(=O)[O-]", 2), _c("[Na+]"), _c("[Cl-]")]
    res, path = _build(ff, tmp_path, comps,
                       [(["O", "H", "H"], WATER), etoh, (["Zn"], [[0, 0, 0]]), tfo, tfo,
                        (["Na"], [[0, 0, 0]]), (["Cl"], [[0, 0, 0]])])
    q = [float(a[3]) for a in _data(path)["Atoms"]]
    assert q[:3] == pytest.approx([-0.834, 0.417, 0.417])
    assert q[12] == pytest.approx(2.0) and q[-2:] == pytest.approx([1.0, -1.0])
    assert sum(q[3:12]) == pytest.approx(0, abs=1e-4) and max(map(abs, q[3:12])) > 0.1
    assert sum(q[13:21]) == pytest.approx(-1, abs=1e-4)


def test_water_after_a_molecule_of_another_size_is_found(ff, tmp_path):
    _, path = _build(ff, tmp_path, [_c("CCO"), _c("O", 2)],
                     [_mol("CCO")] + [(["O", "H", "H"], WATER)] * 2)
    d = _data(path)
    (wb,), (wa,) = _types_of(d, "Bonds", range(10, 16)), _types_of(d, "Angles", range(10, 16))
    assert float({r[0]: r for r in d["Bond Coeffs"]}[wb][2]) == pytest.approx(0.9572, abs=1e-4)
    assert float({r[0]: r for r in d["Angle Coeffs"]}[wa][2]) == pytest.approx(104.52, abs=2e-2)
    from scilink.skills.molecular_dynamics.lammps.lammps import format_type_info
    assert f"H-O-H angle type {wa}." in format_type_info(path)


@pytest.mark.parametrize("smiles", ["CCO", "OO", "[OH3+]"])
def test_rigid_water_types_do_not_touch_molecules_that_share_them(ff, tmp_path, smiles):
    other = _mol(smiles)
    n = len(other[0])
    _, path = _build(ff, tmp_path, [_c("O"), _c(smiles)], [(["O", "H", "H"], WATER), other])
    d = _data(path)
    w, o = range(1, 4), range(4, 4 + n)
    bond = {r[0]: r for r in d["Bond Coeffs"]}
    ang = {r[0]: r for r in d["Angle Coeffs"]}
    assert not _types_of(d, "Bonds", w) & _types_of(d, "Bonds", o)
    assert not _types_of(d, "Angles", w) & _types_of(d, "Angles", o)
    (wb,), (wa,) = _types_of(d, "Bonds", w), _types_of(d, "Angles", w)
    assert float(bond[wb][2]) == pytest.approx(0.9572, abs=1e-4)
    assert float(ang[wa][2]) == pytest.approx(104.52, abs=2e-2)
    # the other molecule alone must get exactly the same parameters
    (tmp_path / "alone").mkdir()
    _, alone = _build(ff, tmp_path / "alone", [_c(smiles)], [other])
    a = _data(alone)
    for sec, rows in (("Bonds", "Bond Coeffs"), ("Angles", "Angle Coeffs")):
        co, ca = {r[0]: r[1:] for r in d[rows]}, {r[0]: r[1:] for r in a[rows]}
        mix = sorted((tuple(int(x) - 3 for x in r[2:]), tuple(co[r[1]])) for r in d[sec] if int(r[2]) > 3)
        sol = sorted((tuple(map(int, r[2:])), tuple(ca[r[1]])) for r in a[sec])
        assert mix == sol


def test_export_leaves_the_interchange_alone_and_gromacs_keeps_settles(ff, tmp_path):
    res, _ = _build(ff, tmp_path, [_c("O")], [(["O", "H", "H"], WATER)])
    sys_ = ff.ps.ParameterizedSystem(backend="t", source_format="interchange", n_atoms=3,
                                     total_charge=0, interchange_path=res["interchange_path"])
    ic = ff.ei._load_interchange(sys_)
    before = ic.model_dump_json()
    assert ff.ei._with_rigid_geometry(ic) is not ic
    assert ic.model_dump_json() == before
    out = ff.ei.write_md_inputs(sys_, "gromacs", str(tmp_path / "gmx"))
    top = Path(out["force_field_files"]["topology"]).read_text()
    m = re.search(r"\[ settles \][^\n]*\n(?:;[^\n]*\n)*\s*\d+\s+\d+\s+([\d.]+)\s+([\d.]+)", top)
    assert float(m.group(1)) == pytest.approx(0.09572, abs=1e-5)
    assert float(m.group(2)) == pytest.approx(2 * 0.09572 * math.sin(math.radians(52.26)), abs=1e-5)


def test_nothing_rigid_returns_the_same_interchange(ff, tmp_path):
    res, _ = _build(ff, tmp_path, [_c("CCO")], [_mol("CCO")])
    sys_ = ff.ps.ParameterizedSystem(backend="t", source_format="interchange", n_atoms=9,
                                     total_charge=0, interchange_path=res["interchange_path"])
    ic = ff.ei._load_interchange(sys_)
    assert ff.ei._with_rigid_geometry(ic) is ic


def test_force_field_without_a_water_model_warns(ff, tmp_path):
    from openff.toolkit import ForceField
    f = ForceField("openff-2.2.0.offxml")
    f.deregister_parameter_handler("LibraryCharges")
    f.to_file(str(tmp_path / "nolib.offxml"))
    res, path = _build(ff, tmp_path, [_c("O")], [(["O", "H", "H"], WATER)],
                       force_field=str(tmp_path / "nolib.offxml"))
    assert len(res["warnings"]) == 1 and "extra_force_fields" in res["warnings"][0]


@pytest.mark.parametrize("smiles", ["F[P-](F)(F)(F)(F)F", "FP(F)(F)(F)F", "FS(F)(F)F", "F[P-](F)(F)F"])
def test_hypervalent_centres_are_refused(ff, tmp_path, smiles):
    coords = _box(tmp_path, [(["H"], [[0, 0, 0]])])            # geometry is irrelevant
    with pytest.raises(ValueError, match=r"'x'.*(P|S) centre.*machine-learning"):
        ff.bi.build_interchange([_c(smiles, name="x")], coords, working_dir=str(tmp_path))


@pytest.mark.parametrize("smiles", [
    "FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F", "C(F)(F)(F)S(=O)(=O)[O-]", "[O-]S(=O)(=O)[O-]",
    "COP(=O)(OC)OC", "O=S1(=O)CCCC1", "C1C=C1", "C12C3C4C1C5C2C3C45"])
def test_ordinary_chemistry_still_builds(ff, tmp_path, smiles):
    res, _ = _build(ff, tmp_path, [_c(smiles)], [_mol(smiles)])
    assert res["n_atoms"] == len(_mol(smiles)[0])


def test_element_order_mismatch_names_the_species_and_block(ff, tmp_path):
    good = _mol("CO")
    s, c = good
    bad = (["O", "C"] + s[2:], [c[1], c[0]] + list(c[2:]))
    coords = _box(tmp_path, [good, bad])
    with pytest.raises(ValueError, match=r"'methanol' molecule 2 of 2 \(atoms 7-12.*SMILES order is C O H"):
        ff.bi.build_interchange([_c("CO", 2, "methanol")], coords, working_dir=str(tmp_path))


def test_same_elements_in_the_wrong_order_are_refused(ff, tmp_path):
    s, c = _mol("CO")
    bad = c.copy(); bad[[2, 5]] = bad[[5, 2]]    # hydroxyl H listed first among the H's
    coords = _box(tmp_path, [(["O", "H", "H"], WATER), (s, c), (s, bad)])
    with pytest.raises(ValueError, match=r"'methanol' molecule 2 of 2: the SMILES bond"):
        ff.bi.build_interchange([_c("O"), _c("CO", 2, "methanol")], coords, working_dir=str(tmp_path))


def test_a_molecule_across_the_boundary_or_stretched_is_not_refused(ff, tmp_path):
    import numpy as np
    from ase import Atoms
    from ase.io import write
    s, c = _mol("CO")
    xyz = (np.asarray(c) * 1.15 + [0.1, 0.1, 0.1]) % 30.0       # wrapped, 15 % stretched
    write(str(tmp_path / "w.extxyz"), Atoms(s, xyz, cell=[30] * 3, pbc=True))
    assert ff.bi.build_interchange([_c("CO")], str(tmp_path / "w.extxyz"),
                                   working_dir=str(tmp_path))["n_atoms"] == 6


@pytest.mark.parametrize("cell", [[30, 30, 30, 90, 90, 120], [30, 30, 30, 80, 90, 90],
                                  [30, 30, 30, 90, 90, 90.1], [9, 9, 30, 90, 90, 89.9]])
def test_tilted_cells_are_refused(ff, tmp_path, cell):
    coords = _box(tmp_path, [(["O", "H", "H"], WATER)], cell=cell)
    with pytest.raises(ValueError, match="orthorhombic"):
        ff.bi.build_interchange([_c("O")], coords, working_dir=str(tmp_path))


@pytest.mark.parametrize("L", [8.0, 30.0, 600.0])
def test_rounding_noise_in_the_cell_is_not_a_tilt(ff, tmp_path, L):
    import numpy as np
    coords = _box(tmp_path, [(["O", "H", "H"], WATER)],
                  cell=np.diag([L] * 3) + 1e-4 * L * np.ones((3, 3)))
    assert ff.bi.build_interchange([_c("O")], coords, working_dir=str(tmp_path))["n_atoms"] == 3


def test_negative_edge_is_refused(ff, tmp_path):
    coords = _box(tmp_path, [(["O", "H", "H"], WATER)], cell=[[30, 0, 0], [0, -30, 0], [0, 0, 30]])
    with pytest.raises(ValueError, match="axis-aligned"):
        ff.bi.build_interchange([_c("O")], coords, working_dir=str(tmp_path))


def test_rotated_orthogonal_cell_is_refused(ff, tmp_path):
    coords = _box(tmp_path, [(["O", "H", "H"], WATER)],
                  cell=[[0, 30, 0], [-30, 0, 0], [0, 0, 30]])      # 90 degrees, not axis-aligned
    with pytest.raises(ValueError, match="axis-aligned"):
        ff.bi.build_interchange([_c("O")], coords, working_dir=str(tmp_path))


def test_net_charge_warns_and_does_not_refuse(ff, tmp_path):
    res, _ = _build(ff, tmp_path, [_c("O"), _c("[Na+]", 2)],
                    [(["O", "H", "H"], WATER), (["Na"], [[0, 0, 0]]), (["Na"], [[0, 0, 0]])])
    assert res["total_charge"] == 2 and "net charge of +2" in res["warnings"][0]


def test_warnings_survive_to_the_parameterized_system():
    try:
        from scilink.agents.sim_agents.force_field_agent import ForceFieldAgent
        from scilink.agents.sim_agents._parameterized_system import ParameterizedSystem
        p = ForceFieldAgent._wrap_parameterized_system(
            None, {"source_format": "interchange", "n_atoms": 1, "total_charge": 0.0, "warnings": ["w"]})
    except ImportError as e:      # the method imports lazily too
        pytest.skip(f"scilink does not import here: {e}")
    assert p.warnings == ["w"] and ParameterizedSystem.from_json(p.to_json()).warnings == ["w"]


def test_library_charges_must_cover_every_atom(ff, tmp_path):
    from openff.toolkit import ForceField, Molecule
    from openff.units import unit
    f = ForceField("openff-2.2.0.offxml")
    f["LibraryCharges"].add_parameter({"smirks": "[#6X4:1]-[#8X2H1:2]", "charge1": 0.1 * unit.elementary_charge,
                                       "charge2": -0.1 * unit.elementary_charge})
    assert ff.bi._has_library_charges(f, Molecule.from_smiles("O"))
    assert not ff.bi._has_library_charges(f, Molecule.from_smiles("CCO"))     # two of nine atoms


def test_two_rigid_models_get_a_type_each(ff, tmp_path):
    import copy
    from openff.interchange.models import PotentialKey
    from openff.units import unit
    res, _ = _build(ff, tmp_path, [_c("O", 2)], [(["O", "H", "H"], WATER)] * 2)
    ic = ff.ei._load_interchange(ff.ps.ParameterizedSystem(
        backend="t", source_format="interchange", n_atoms=6, total_charge=0,
        interchange_path=res["interchange_path"]))
    c = ic.collections["Constraints"]
    for tkey, pkey in list(c.key_map.items()):
        if min(tkey.atom_indices) >= 3:
            new = PotentialKey(id="other-" + pkey.id, associated_handler="Constraints")
            pot = copy.deepcopy(c.potentials[pkey])
            pot.parameters["distance"] = (1.0 if 3 in tkey.atom_indices else 1.63298) * unit.angstrom
            c.potentials[new] = pot
            c.key_map[tkey] = new
    out = ff.ei._with_rigid_geometry(ic)
    lengths = sorted(float(p.parameters["length"].m_as("angstrom")) for p in out["Bonds"].potentials.values())
    assert lengths == pytest.approx([0.9572, 1.0], abs=1e-4)


# ── what the deck writer is told (offline: hand-written data files) ──────

def _datafile(tmp_path, atoms, bonds, angles, masses, bc, ac):
    """atoms: [(type, mol)]; bonds/angles: [(type, i, j[, k])]."""
    t = ["Title", "", f"{len(atoms)} atoms", f"{len(bonds)} bonds", f"{len(angles)} angles",
         f"{len(masses)} atom types", f"{len(bc)} bond types", f"{len(ac)} angle types",
         "0.0 20.0 xlo xhi", "0.0 20.0 ylo yhi", "0.0 20.0 zlo zhi", "", "Masses", ""]
    t += [f"{i} {m}" for i, m in enumerate(masses, 1)]
    t += ["", "Bond Coeffs", ""] + [f"{i} {c}" for i, c in enumerate(bc, 1)]
    if ac:
        t += ["", "Angle Coeffs", ""] + [f"{i} {c}" for i, c in enumerate(ac, 1)]
    t += ["", "Atoms # full", ""] + [f"{i} {m} {ty} 0.0 {i * 1.0:.3f} 1.0 1.0" for i, (ty, m) in enumerate(atoms, 1)]
    t += ["", "Bonds", ""] + [f"{i} " + " ".join(map(str, b)) for i, b in enumerate(bonds, 1)]
    if angles:
        t += ["", "Angles", ""] + [f"{i} " + " ".join(map(str, a)) for i, a in enumerate(angles, 1)]
    p = tmp_path / "x.data"
    p.write_text("\n".join(t) + "\n")
    return str(p)


def _info(*a):
    from scilink.skills.molecular_dynamics.lammps.lammps import format_type_info
    return format_type_info(_datafile(*a))


def test_type_info_names_the_rigid_water_types(tmp_path):
    # methane first, so water's types are not 1
    atoms = [(1, 1)] + [(2, 1)] * 4 + [(3, 2), (2, 2), (2, 2)]
    info = _info(tmp_path, atoms, [(1, 1, k) for k in (2, 3, 4, 5)] + [(2, 6, 7), (2, 6, 8)],
                 [(1, 2, 1, 3), (2, 7, 6, 8)], [12.011, 1.008, 15.999],
                 ["340 1.09", "553 0.9572"], ["33 109.5", "75 104.52"])
    assert "RIGID WATER: 1 molecules, O-H bond type 2, H-O-H angle type 2." in info
    assert "'a 2'" in info and "'1 = # of frozen angles'" in info
    assert "angle type 2 = H-O-H theta0=104.5 [water only]" in info
    assert "bond type 1 = C-H r0=1.09" in info and "CH4 present" in info


def test_type_info_flags_a_shared_water_angle_type(tmp_path):
    # ethanol-like C-O-H on the same angle type as water
    atoms = [(3, 1), (2, 1), (2, 1), (1, 2), (3, 2), (2, 2)]
    info = _info(tmp_path, atoms, [(1, 1, 2), (1, 1, 3), (2, 4, 5), (1, 5, 6)],
                 [(1, 2, 1, 3), (1, 4, 5, 6)], [12.011, 1.008, 15.999],
                 ["553 0.97", "300 1.4"], ["100 112.9"])
    assert "shared with other molecules" in info and "[water AND other molecules]" in info


def test_type_info_amber_water_gets_no_angle_advice(tmp_path):
    info = _info(tmp_path, [(2, 1), (1, 1), (1, 1)], [(1, 1, 2), (1, 1, 3), (2, 2, 3)], [],
                 [1.008, 15.999], ["553 0.9572", "553 1.5136"], [])
    assert "RIGID WATER" not in info and "H-H bond (type 2)" in info


def test_type_info_without_water_or_bonds_says_nothing_about_shake(tmp_path):
    info = _info(tmp_path, [(1, 1), (1, 1)], [(1, 1, 2)], [], [12.011], ["300 1.5"], [])
    assert "BONDED TYPES" in info and "WATER" not in info
