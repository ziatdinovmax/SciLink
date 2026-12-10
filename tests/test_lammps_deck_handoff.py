"""A deck's own variables win over the plan; step counts need a time unit; the
skill's slab and pair-style advice agrees with LAMMPS and with itself."""
import re
from pathlib import Path

import pytest

from scilink.agents.sim_agents.md_simulation_agent import MDSimulationAgent
from scilink.skills.molecular_dynamics.lammps import lammps as L

MD = (Path(L.__file__).parent / "lammps.md").read_text()

OWN = """\
variable T equal 900
variable p equal 5000
variable dt index 0.5 1.0
variable &
   temp equal 400
fix 1 all npt temp ${T} ${T} 100 iso ${p} ${p} 1000
timestep ${dt}
velocity all create ${temp} 1
if "$(step) > 5" then "variable press equal 7"
print "P = ${press}"
"""


def test_deck_variables_are_never_overwritten():
    assert L.substitute_variables(OWN, temperature=300.0, pressure=1.0, timestep=2.0) == OWN


def test_definition_on_a_later_line_still_counts():
    s = "label a\nprint \"${t}\"\nvariable t loop 5\n"
    assert L.substitute_variables(s) == s


def test_commented_or_other_case_definition_does_not_count():
    s = "# variable T equal 5\nrun 0 # \"variable T equal 5\"\nvariable t equal 5\nrun 1 # x\nfix 1 all nvt temp ${T} ${T} 100\n"
    out = L.substitute_variables(s, temperature=350.0)
    assert "temp 350.0 350.0" in out


def test_bare_braces_stay_templates_beside_a_defined_variable():
    s = "variable temp equal 400\nvelocity all create ${temp} 1\nfix 1 all nvt temp {temp} {temp} 100\n"
    out = L.substitute_variables(s, temperature=300.0)
    assert "create ${temp} 1" in out and "temp 300.0 300.0" in out


def test_none_is_never_written_and_stays_flagged(tmp_path):
    s = "units real\nfix 1 all npt temp ${T} ${T} 100 iso ${p} {pressure} 1000\nrun 10\n"
    out = L.substitute_variables(s, pressure=None)
    assert "None" not in out and "${p} {pressure}" in out and "300.0 300.0" in out
    f = tmp_path / "run.lammps"
    f.write_text(out)
    errors = L.validate_script(str(f))["errors"]
    assert any("Unresolved" in e and "'p'" in e and "'pressure'" in e for e in errors)


def test_validator_accepts_a_continued_definition(tmp_path):
    f = tmp_path / "run.lammps"
    f.write_text("variable &\n  temp equal 400\nvelocity all create ${temp} 1\nprint \"${nope}\"\n")
    unresolved = [e for e in L.validate_script(str(f))["errors"] if "Unresolved" in e]
    assert unresolved and "nope" in unresolved[0] and "'temp'" not in unresolved[0]


def _prompt(skill=True, **plan):
    a = MDSimulationAgent.__new__(MDSimulationAgent)
    a.tools_module = None
    a._get_skill_context = lambda section=None: "x" if skill else ""
    a._build_multi_sim_block = lambda p: ""
    seen = {}
    a._generate_text = lambda p: seen.setdefault("p", p)
    a._generate_md_input("system.data", "g", "d", {}, {
        "equilibration_time": 0.5, "production_time": 1.0, **plan})
    return seen["p"]


@pytest.mark.parametrize("skill", [True, False])
@pytest.mark.parametrize("ts,unit,steps", [(1.0, "fs", 1000000), (0.001, "ps", 1000000), (0.002, "PS", 500000)])
def test_step_count_uses_the_unit(ts, unit, steps, skill):
    p = _prompt(skill, timestep=ts, timestep_unit=unit)
    assert f"1.0 ns ({steps} steps)" in p and f"{ts} {unit.lower()}" in p


@pytest.mark.parametrize("skill", [True, False])
@pytest.mark.parametrize("plan", [{"timestep": 0.001}, {"timestep": 0.005, "timestep_unit": "tau"},
                                  {"timestep": None, "timestep_unit": "ps"}])
def test_no_step_count_without_a_known_unit(plan, skill):
    p = _prompt(skill, **plan)
    assert "1.0 ns" in p and not re.search(r"\d steps", p)




def test_plan_asks_for_the_unit():
    src = Path(__import__("inspect").getsourcefile(MDSimulationAgent)).read_text()
    assert '"timestep_unit": "fs"' in src and "LAMMPS metal, GROMACS dt" in src


def test_amber_pair_style_agrees_with_the_implementation():
    row = next(l for l in MD.splitlines() if l.startswith("| Organic / biomolecular"))
    assert "lj/cut/coul/long 10" in row and "charmm" not in row
    assert "pair_style lj/cut/coul/long 10.0" in MD
    assert re.search(r"\(CHARMM\).*lj/charmm/coul/long", MD)


def test_slab_advice():
    assert "kspace_modify slab 3.0" in MD and "wall/reflect zlo EDGE zhi EDGE" in MD
    rows = [l for l in MD.splitlines() if l.startswith("| Slab")]
    assert any("without kspace" in r and "p p s" in r for r in rows)
    assert any("long-range" in r and "p p f" in r for r in rows)
    assert "RUNS without error but is wrong" in MD


def test_self_referential_definition_is_filled():
    s = "variable T equal ${T}\nfix 1 all nvt temp ${T} ${T} 100\n"
    out = L.substitute_variables(s, temperature=350.0)
    assert out == "variable T equal 350.0\nfix 1 all nvt temp 350.0 350.0 100\n"
    own = "variable temp equal 1\nvariable temp equal ${temp}+1\nprint ${temp}\n"
    assert L.substitute_variables(own) == own


@pytest.mark.parametrize("ts,expect", [("1.0", "(1000000 steps)"), ("2 fs", None), ("", None)])
def test_string_timestep_does_not_crash(ts, expect):
    p = _prompt(timestep=ts, timestep_unit="fs", production_time="1.0")
    assert (expect in p) if expect else not re.search(r"\d steps", p)


def test_step_count_is_rounded():
    # 0.5 ns / 3 fs = 166666.67
    assert "(166667 steps)" in _prompt(timestep=0.003, timestep_unit="ps")


def _planned(reply):
    import logging
    a = MDSimulationAgent.__new__(MDSimulationAgent)
    a.logger = logging.getLogger("t")
    a.tools_module = None
    a._get_skill_context = lambda *a, **k: ""

    def gen(prompt):
        if isinstance(reply, Exception):
            raise reply
        return dict(reply)
    a._generate_json = gen
    return a.plan_simulation


def _call_plan(reply):
    import inspect
    f = _planned(reply)
    kw = {}
    for n, p in inspect.signature(f).parameters.items():
        if p.default is inspect._empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            kw[n] = {} if "info" in n else "x"
    return f(**kw)


def test_plan_fallback_is_fs_and_never_overwrites_the_models_timestep():
    d = _call_plan(ValueError("no plan"))
    assert (d["timestep"], d["timestep_unit"]) == (2.0, "fs")
    d = _call_plan({"timestep": 0.001, "timestep_unit": "ps"})
    assert (d["timestep"], d["timestep_unit"]) == (0.001, "ps")
    d = _call_plan({"timestep": 0.001})
    assert d["timestep"] == 0.001 and not d.get("timestep_unit")
    assert _call_plan({"timestep": None})["timestep"] is None


def test_slab_recipe_order_and_box():
    sec = MD[MD.index("Slabs with long-range electrostatics"):MD.index("### Equilibration protocols")]
    assert sec.index("`change_box all ortho` after `read_data` and before") > 0
    assert "without `tail yes`" in sec and "changes the vacuum uncontrollably" in sec
    assert "collapse" not in sec and "use `boundary p p p`" in sec
