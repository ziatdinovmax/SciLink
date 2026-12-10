"""#855 review round 2: per-fix shake judgment, placeholders in any constraint,
m with water's O mass, accelerated shake styles, variables used before they are
defined, a stage's ${name} kept when the full deck defined it, a caller's
timestep without the model's unit, and an explicit zero equilibration."""
import inspect
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_lammps_shake_water import DATA, SHAKE  # noqa: E402

from scilink.agents.sim_agents.md_simulation_agent import MDSimulationAgent
from scilink.skills.molecular_dynamics.lammps import lammps as L

MD = (Path(L.__file__).parent / "lammps.md").read_text()


@pytest.fixture
def info(tmp_path):
    p = tmp_path / "system.data"
    p.write_text(DATA)
    return L.parse_data_file(str(p))


def _check(info, lines):
    errors, warnings = [], []
    L._check_shake_angles(lines, info, errors, warnings)
    return errors, warnings


# ── shake ────────────────────────────────────────────────────────────────

def test_each_shake_is_judged_on_its_own_angles(info):
    """Maxim: 'a 2' on one fix, unfix, then a second shake without 'a' passed."""
    errors, _ = _check(info, [SHAKE + " a 2", "run 1000", "unfix SHAKE",
                              "fix S2 all shake 1.0e-5 100 0 m 1.008", "run 1000"])
    assert any("not its angle" in e for e in errors)
    errors, _ = _check(info, [SHAKE + " a 2", "unfix SHAKE", "fix S2 all shake 1.0e-5 100 0 m 1.008 a 2"])
    assert not errors


@pytest.mark.parametrize("line", ["fix S all shake 1.0e-5 100 0 b <OH> a 2",
                                  "fix S all shake 1.0e-5 100 0 t <OW> <HW> a 2",
                                  "fix S all shake 1.0e-5 100 0 m <mH> a 2"])
def test_a_placeholder_in_any_constraint_is_refused(info, line):
    errors, _ = _check(info, [line])
    assert any("placeholder" in e for e in errors)


def test_m_with_the_oxygen_mass_holds_water_bonds(info):
    assert info["rigid_water"]["o_masses"] == [15.999]
    errors, _ = _check(info, ["fix S all shake 1.0e-5 100 0 m 15.999"])
    assert any("not its angle" in e for e in errors)
    assert not _check(info, ["fix S all shake 1.0e-5 100 0 m 15.999 a 2"])[0]


@pytest.mark.parametrize("style", ["shake/kk", "rattle"])
def test_accelerated_shake_styles_are_checked(info, style, tmp_path):
    errors, _ = _check(info, [f"fix S all {style} 1.0e-5 100 0 m 1.008"])
    assert any("not its angle" in e for e in errors)
    deck = tmp_path / "in.lammps"
    deck.write_text(f"units real\natom_style full\nread_data system.data\nfix S all {style} 1.0e-5 100 0 m 1.008 a 2\nrun 10\n")
    assert L.validate_script(str(deck), info)["has_shake"] is True


def test_the_no_shake_warning_does_not_claim_water_is_flexible(info):
    _, warnings = _check(info, ["fix R all rigid/nvt/small molecule temp 300 300 100"])
    assert warnings and "no fix shake / rattle found" in warnings[0] and "held another way" in warnings[0]


def test_no_topology_is_read_without_bonds(tmp_path):
    p = tmp_path / "atoms.data"
    p.write_text("x\n\n2 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
                 "Masses\n\n1 63.546\n\nAtoms # atomic\n\n1 1 0 0 0\n2 1 1.8 0 0\n")
    assert L.parse_data_file(str(p))["rigid_water"] is None


# ── variables ────────────────────────────────────────────────────────────

def _validate(tmp_path, body):
    deck = tmp_path / "in.lammps"
    deck.write_text("units real\natom_style full\nread_data system.data\n" + body + "run 10\n")
    return L.validate_script(str(deck), None)


def test_a_variable_used_before_its_definition_is_an_error(tmp_path):
    """LAMMPS substitutes ${T} when it reads the line, so it stops there."""
    r = _validate(tmp_path, "fix 1 all nvt temp ${T} ${T} 100\nvariable T equal 300\n")
    assert any("used before their 'variable' command" in e and "${T} on line 4, defined on line 5" in e
               for e in r["errors"])


@pytest.mark.parametrize("body,where", [
    ("variable T equal ${T}\nvariable T equal 300\n", "${T} on line 4, defined on line 5"),   # LAMMPS stops
    ("fix 1 all nvt &\n   temp ${T} ${T} 100\nvariable T equal 300\n", "${T} on line 4, defined on line 6"),
    ('print "T = ${T}"\nvariable T equal 300\n', "${T} on line 4"),                              # plain print: now
])
def test_more_uses_before_definition(tmp_path, body, where):
    r = _validate(tmp_path, body)
    assert any(where in e for e in r["errors"]), r["errors"]


@pytest.mark.parametrize("body", [
    "variable T equal 300\nfix 1 all nvt temp ${T} ${T} 100\n",
    "variable &\n  T equal 300\nfix 1 all nvt temp ${T} ${T} 100\n",            # continued definition
    "variable T equal ${T}\n",                                                # a template: filled by the plan
    'fix p all print 5 "t=${mytemp}"\nvariable mytemp equal temp\n',          # print runs later
    'variable i equal 0\nif "${i} > 1" then "print ${prev}"\nvariable prev equal 1\n',   # commands run later
    'if "1 > 0" then "variable T equal 300"\nfix 1 all nvt temp ${T} ${T} 100\n',
])
def test_defined_before_use_passes(tmp_path, body):
    r = _validate(tmp_path, body)
    assert not any("used before" in e for e in r["errors"])


def test_skill_orders_variables_before_fixes():
    order = MD[MD.index("### Command ordering (required)"):][:900]
    assert order.index("variable definitions") < order.index("fix commands")


def test_a_stage_template_line_for_a_kept_name_stays_unresolved():
    """Full deck: variable T equal 900. A stage re-templating T must not get 300."""
    out = L.substitute_variables("variable T equal ${T}\nfix 1 all nvt temp ${T} ${T} 100", temperature=300, keep={"T"})
    assert out.startswith("variable T equal ${T}")
    assert L.substitute_variables("variable T equal ${T}", temperature=300).startswith("variable T equal 300")


def test_a_kept_name_is_not_filled():
    assert L.substitute_variables("fix 1 all nvt temp ${T} ${T} 100", temperature=300, keep={"T"}) == \
        "fix 1 all nvt temp ${T} ${T} 100"
    assert "300" in L.substitute_variables("fix 1 all nvt temp ${T} ${T} 100", temperature=300)


def test_a_stage_without_the_full_decks_definition_is_not_filled(tmp_path):
    """Full deck: variable T equal 900. A production stage using ${T} without its own
    definition must not silently run at the plan's 300 K: it stays unresolved."""
    from unittest.mock import MagicMock
    import scilink.agents.sim_agents.md_simulation_agent as M
    from scilink.agents.sim_agents.base_agent import SimulationAgent
    full = ("units real\natom_style full\nread_data system.data\nvariable T equal 900\n"
            "fix 1 all nvt temp ${T} ${T} 100\nrun 1000\n")
    stage = "units real\natom_style full\nread_data system.data\nfix 1 all nvt temp ${T} ${T} 100\nrun 1000\n"
    a = object.__new__(M.MDSimulationAgent)
    a.working_dir, a.skill_name, a.tools_module, a.logger = tmp_path, "lammps", L, MagicMock()
    a._validate = SimulationAgent._validate.__get__(a)
    a._entry_name = M.MDSimulationAgent._entry_name.__get__(a)
    a._get_skill_context = lambda section=None: ""
    a._campaign_shared_files = lambda *x, **k: {}
    a._clean_output = lambda s: s
    a._attempt_fix = lambda s, e, p: s
    a._generate_json = MagicMock(return_value={"production": stage})
    (tmp_path / "run.lammps").write_text(full)
    a.generate_simulation = lambda **k: {"script_path": str(tmp_path / "run.lammps"),
                                         "simulation_parameters": {"temperature": 300}, "system_info": {},
                                         "validation": {"valid": True, "errors": [], "warnings": []}}
    a.generate_staged_simulation("system.data", "goal")
    written = [p.read_text() for p in tmp_path.glob("*") if p.name != "run.lammps" and p.suffix in (".lammps", ".in")]
    assert written and all("300" not in w.split("fix 1", 1)[1].split("\n")[0] for w in written)
    assert a._generate_json.call_count > 1            # the unresolved ${T} sent the split back


# ── plan and prompt ──────────────────────────────────────────────────────

def _call_plan(reply, **kw):
    a = MDSimulationAgent.__new__(MDSimulationAgent)
    a.logger = logging.getLogger("t")
    a.tools_module = None
    a._get_skill_context = lambda *x, **k: ""
    a._generate_json = lambda prompt: dict(reply)
    f = a.plan_simulation
    args = {}
    for n, p in inspect.signature(f).parameters.items():
        if p.default is inspect._empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            args[n] = {} if "info" in n else "x"
    return f(**args, **kw)


def test_a_callers_timestep_drops_the_models_unit():
    d = _call_plan({"timestep": 0.001, "timestep_unit": "ps"}, timestep=1.0)
    assert d["timestep"] == 1.0 and "timestep_unit" not in d
    d = _call_plan({"timestep": 0.001, "timestep_unit": "ps"}, timestep=1.0, timestep_unit="fs")
    assert (d["timestep"], d["timestep_unit"]) == (1.0, "fs")


def test_an_explicit_zero_equilibration_is_shown_as_zero():
    a = MDSimulationAgent.__new__(MDSimulationAgent)
    a.tools_module = None
    a._get_skill_context = lambda section=None: "x"
    a._build_multi_sim_block = lambda p: ""
    seen = {}
    a._generate_text = lambda p: seen.setdefault("p", p)
    a._generate_md_input("system.data", "g", "d", {}, {"equilibration_time": 0, "production_time": 1.0,
                                                       "timestep": 1.0, "timestep_unit": "fs"})
    assert "0.0 ns (0 steps)" in seen["p"] and "0.5 ns" not in seen["p"]



# Checked with LAMMPS 29 Aug 2024 (stops = exit 1 before the definition is reached)
@pytest.mark.parametrize("body,flagged", [
    ('variable s string "T is ${T}"\nvariable T equal 300\n', True),                     # stops
    ("variable s string 'T is ${T}'\nvariable T equal 300\n", True),                     # stops
    ('if "${T} > 300" then "print hot"\nvariable T equal 300\n', True),                  # stops: condition
    ('fix a all ave/time 1 1 1 c_thermo_temp file t.dat title1 "T=${T}"\nvariable T equal 300\n', False),  # runs
    ('run 100 every 10 "print ${x}"\nvariable x equal step\n', True),                    # stops: runs here
    ('dump_modify d format line "%d ${T}"\nvariable T equal 300\n', False),                 # runs, literal
    ('thermo_modify format float "%g ${T}"\nvariable T equal 300\n', False),
    ('shell echo "${T}"\nvariable T equal 300\n', False),
    ('jump SELF setup\nlabel body\nprint "T=${T}"\njump SELF end\nlabel setup\n'
     'variable T equal 300\njump SELF body\nlabel end\n', False),                        # runs
])
def test_what_lammps_substitutes_when_it_reads_the_line(tmp_path, body, flagged):
    r = _validate(tmp_path, body)
    assert any("used before" in e for e in r["errors"]) is flagged, r["errors"]
