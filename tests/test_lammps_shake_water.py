"""fix shake must hold rigid water by naming its H-O-H angle type, and only that.

Maxim's probe on #853: with two waters (own angle type) and a methanol on other
types, validate_script passed all of these silently:
    fix SHAKE all shake 1.0e-5 100 0 m 1.008            # angle left free
    fix SHAKE all shake 1.0e-5 100 0 m 1.008 a 2        # right
    fix SHAKE all shake 1.0e-5 100 0 m 1.008 a <HOH>    # placeholder copied
    fix SHAKE all shake 1.0e-5 100 0 m 1.008 a 1        # another molecule's angle type
"""
from pathlib import Path

import pytest

from scilink.skills.molecular_dynamics.lammps import lammps as L

DATA = """LAMMPS data: two waters + methanol

12 atoms
6 atom types
9 bonds
4 bond types
9 angles
4 angle types

0.0 20.0 xlo xhi
0.0 20.0 ylo yhi
0.0 20.0 zlo zhi

Masses

1 15.999
2 1.008
3 12.011
4 15.999
5 1.008
6 1.008

Atoms # full

1 1 1 -0.834 1.0 1.0 1.0
2 1 2 0.417 1.9 1.0 1.0
3 1 2 0.417 0.8 1.9 1.0
4 2 1 -0.834 5.0 5.0 5.0
5 2 2 0.417 5.9 5.0 5.0
6 2 2 0.417 4.8 5.9 5.0
7 3 3 0.1 10.0 10.0 10.0
8 3 4 -0.6 11.4 10.0 10.0
9 3 6 0.4 11.7 10.9 10.0
10 3 5 0.03 9.6 11.0 10.0
11 3 5 0.03 9.6 9.5 10.9
12 3 5 0.03 9.6 9.5 9.1

Bonds

1 1 1 2
2 1 1 3
3 1 4 5
4 1 4 6
5 2 7 8
6 3 8 9
7 4 7 10
8 4 7 11
9 4 7 12

Angles

1 2 2 1 3
2 2 5 4 6
3 1 7 8 9
4 3 10 7 11
5 3 10 7 12
6 3 11 7 12
7 4 10 7 8
8 4 11 7 8
9 4 12 7 8
"""

SHAKE = "fix SHAKE all shake 1.0e-5 100 0 m 1.008"


@pytest.fixture
def info(tmp_path):
    p = tmp_path / "system.data"
    p.write_text(DATA)
    return L.parse_data_file(str(p))


def _check(info, shake_line):
    errors, warnings = [], []
    L._check_shake_angles([shake_line] if shake_line else [], info, errors, warnings)
    return errors, warnings


def test_the_data_file_names_the_water_angle(info):
    w = info["rigid_water"]
    assert w["n_water"] == 2 and w["hoh"] == [2] and w["hh"] == [] and w["water_only_angles"] == [2]
    assert w["oh"] == [1] and w["atom_types"] == [1, 2] and w["h_masses"] == [1.008]


@pytest.mark.parametrize("line,ok", [
    (SHAKE, False),                 # angle left free
    (SHAKE + " a 2", True),         # right
    (SHAKE + " a <HOH>", False),    # placeholder copied
    (SHAKE + " a 1", False),        # methanol's C-O-H instead of water's: water's angle free
    (SHAKE + " a 2 3", True),       # extra H-C-H type: warned, not refused (LAMMPS froze 2 angles, the waters)
    (SHAKE + " a 2 <HOH>", False),  # a placeholder left beside the right type
    ("fix SHAKE all shake 1.0e-5 100 0 b 1 a 2", True),
    ("fix R all rattle 1.0e-5 100 0 m 1.008 a 2", True),
])
def test_fix_shake_must_name_exactly_the_water_angle(info, line, ok):
    errors, _ = _check(info, line)
    assert (not errors) is ok, errors


def test_no_shake_with_rigid_water_is_a_warning(info):
    errors, warnings = _check(info, None)
    assert not errors and any("no fix shake" in w for w in warnings)


def test_validate_script_refuses_the_flexible_water_deck(info, tmp_path):
    deck = tmp_path / "in.lammps"
    deck.write_text(f"units real\natom_style full\nread_data system.data\n{SHAKE}\nrun 100\n")
    r = L.validate_script(str(deck), info)
    assert r["valid"] is False and any("not its angle" in e for e in r["errors"])
    deck.write_text(f"units real\natom_style full\nread_data system.data\n{SHAKE} a 2\nrun 100\n")
    assert not any("water angle" in e or "fix shake 'a" in e for e in L.validate_script(str(deck), info)["errors"])


def test_amber_water_and_no_water_are_left_alone(tmp_path):
    # no water at all: an 'a' is only questioned, never refused
    info = {"rigid_water": None}
    errors, warnings = _check(info, SHAKE + " a 3")
    assert not errors and any("no water held by an angle" in w for w in warnings)
    # AMBER water (H-H bond; the angle may be in the file too): 'a' does not apply
    for amber in ({"n_water": 2, "hoh": [], "hh": [5], "water_only_angles": []},
                  {"n_water": 2, "hoh": [2], "oh": [1], "hh": [5], "water_only_angles": [2]}):
        errors, warnings = _check({"rigid_water": amber}, SHAKE)
        assert not errors and not warnings
    # a system_info without the key (another caller) is not judged at all
    assert _check({}, SHAKE + " a 7") == ([], [])


SHARED = {"n_water": 2, "hoh": [1], "oh": [1], "hh": [], "water_only_angles": [], "atom_types": [1, 2]}


@pytest.mark.parametrize("line,ok", [(SHAKE + " a 1", True), (SHAKE, False),
                                     ("fix S all shake 1.0e-5 100 0 b 1 a 1", True)])
def test_a_water_angle_type_shared_with_other_molecules_can_still_pass(line, ok):
    """Water's H-O-H type also used by methanol's C-O-H: naming it is required, not refused."""
    errors, warnings = _check({"rigid_water": SHARED}, line)
    assert (not errors) is ok, errors
    assert not any("not water's angle type" in w for w in warnings)   # naming water's own type is not "other"


@pytest.mark.parametrize("line", [
    "fix R water rigid/small molecule\nfix S solute shake 1.0e-5 100 0 b 4",   # water held by fix rigid
    "fix S solute shake 1.0e-5 100 0 b 4",                                    # flexible water on purpose
])
def test_a_deck_that_does_not_constrain_water_bonds_is_not_refused(info, line):
    errors, warnings = [], []
    L._check_shake_angles(line.split("\n"), info, errors, warnings)
    assert not errors


@pytest.mark.parametrize("line", [SHAKE + " a ${hoh}", SHAKE + " a HOH"])
def test_variables_and_type_labels_are_not_refused(info, line):
    errors, _ = _check(info, line)
    assert not errors


def test_continuation_lines_are_joined(info):
    errors, warnings = [], []
    L._check_shake_angles(["fix SHAKE all shake 1.0e-5 100 0 &", "  m 1.008 a 2"], info, errors, warnings)
    assert not errors
    L._check_shake_angles(["fix SHAKE all shake 1.0e-5 100 0 &", "  m 1.008"], info, errors, warnings)
    assert any("not its angle" in e for e in errors)


def test_a_shake_on_another_group_is_not_judged(info):
    errors, warnings = [], []
    L._check_shake_angles(["fix r wat rigid/small molecule", "fix s meo shake 1.0e-5 100 0 m 1.008"],
                          info, errors, warnings)
    assert not errors


def test_one_unreadable_fix_does_not_silence_another(info):
    errors, warnings = [], []
    L._check_shake_angles(["fix s1 all shake 1.0e-5 100 0 b 4 a ${x}", SHAKE], info, errors, warnings)
    assert any("not its angle" in e for e in errors)


@pytest.mark.parametrize("m,refused", [("1.008", True), ("1.0", True), ("1.15", False), ("2.014", False)])
def test_m_follows_lammps_tolerance_and_the_water_h_mass(info, m, refused):
    errors, _ = _check(info, f"fix S all shake 1.0e-5 100 0 m {m}")
    assert bool(errors) is refused
    heavy = {**info["rigid_water"], "h_masses": [2.014]}
    errors, _ = _check({"rigid_water": heavy}, "fix S all shake 1.0e-5 100 0 m 2.014")
    assert errors                                   # D2O: its H mass is what m must match
