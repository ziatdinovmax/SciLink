"""#850 review round 2: leftover outputs, value spelling in carried fixes,
routine ZBRENT lines, and the dipole centre on a critic's fix."""
import sys
from io import StringIO
from pathlib import Path

import pytest

pytest.importorskip("ase")
sys.path.insert(0, str(Path(__file__).parent))
from test_dft_phases import FakeVasp, Critic, GOOD, RELAX, STRAIN

from scilink.agents.sim_agents.refinement import (Phase, RefinementContext, Stage,
                                                  policy_for, run_campaign)
from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
from scilink.skills.periodic_dft.vasp import vasp_output as vo


class SilentSecond(FakeVasp):
    """Plays VASP for the relax (CONTCAR, OUTCAR, CHGCAR); the second run exits 0
    and writes nothing. Records which files were in the folder before each run."""
    def run(self, input_files, run_command, run_dir):
        d = Path(run_dir)
        self.seen = getattr(self, "seen", []) + [sorted(p.name for p in d.iterdir()) if d.exists() else []]
        if self.runs:                                   # second run: silent
            for n, c in input_files.items():
                (d / n).write_text(c)
            self.runs.append({})
            return {"status": "completed", "output_dir": str(d), "returncode": 0}
        out = super().run(input_files, run_command, run_dir)
        (d / "CHGCAR").write_text("density\n")
        return out


class SeeingCritic(Critic):
    def assess(self, output_dir, research_goal, **kw):
        self.looked = getattr(self, "looked", []) + [sorted(p.name for p in Path(output_dir).iterdir())]
        return super().assess(output_dir, research_goal, **kw)


def _two(tmp_path, ex, critic):
    run = str(tmp_path / "run")
    keep = ["OUTCAR", "INCAR", "POSCAR", "CONTCAR"]
    relax = Phase(name="relax", input_files={"INCAR": RELAX, "POSCAR": "original\n"},
                  run_command="vasp_std", run_dir=run, keep_outputs=keep)
    strain = Phase(name="elastic", input_files={"INCAR": STRAIN}, run_command="vasp_std",
                   run_dir=run, carry={"POSCAR": "CONTCAR"}, keep_outputs=keep)
    ctx = RefinementContext(research_goal="bulk modulus", skill=None, domain=None, max_cycles=2)
    out = run_campaign([Stage(name="run", phases=[relax, strain])], ex, critic, policy_for("autonomous"), ctx)
    return out, Path(run)


def test_a_silent_later_phase_is_not_judged_on_the_relax_outputs(tmp_path):
    critic = SeeingCritic([GOOD])
    out, run = _two(tmp_path, SilentSecond(), critic)
    assert "OUTCAR" in critic.looked[0]
    assert "OUTCAR" not in critic.looked[1] and "CONTCAR" not in critic.looked[1]
    assert (run / "phase_logs" / "01_relax.OUTCAR").read_text() == "OUTCAR of run 1\n"
    assert (run / "phase_logs" / "01_relax.CONTCAR").read_text() == "relaxed\n"
    assert (run / "CHGCAR").is_file()                       # later phases may read it
    assert (run / "POSCAR").read_text() == "relaxed\n"      # the carry happened first


def test_a_file_the_relax_did_not_write_is_not_filed_under_it(tmp_path):
    run = tmp_path / "run"; run.mkdir()
    (run / "OUTCAR").write_text("from an earlier attempt\n")

    class NoOutcar(SilentSecond):
        def run(self, input_files, run_command, run_dir):
            if not self.runs:                         # relax: CONTCAR only
                d = Path(run_dir)
                for n, c in input_files.items():
                    (d / n).write_text(c)
                (d / "CONTCAR").write_text("relaxed\n")
                self.runs.append({})
                return {"status": "completed", "output_dir": str(d), "returncode": 0}
            return super().run(input_files, run_command, run_dir)
    critic = SeeingCritic([GOOD])
    _two(tmp_path, NoOutcar(), critic)
    assert not (run / "phase_logs" / "01_relax.OUTCAR").exists()
    assert "OUTCAR" not in critic.looked[1]


@pytest.mark.parametrize("nxt", ["ENCUT = 400.0", "ENCUT = 4E2", "encut = 400"])
def test_a_fix_carries_whatever_the_number_spelling(nxt):
    out = carry_phase_fixes({"INCAR": "ENCUT = 400\nPREC = Normal\n"},
                            {"INCAR": "ENCUT = 520\nPREC = Accurate\n"},
                            {"INCAR": nxt + "\nPREC = Normal\nIBRION = 6\n"})
    assert "ENCUT = 520" in out["input_files"]["INCAR"] and "PREC = Accurate" in out["input_files"]["INCAR"]


def test_logical_spellings_are_the_same_value():
    out = carry_phase_fixes({"INCAR": "LASPH = .TRUE.\nENCUT = 400\n"},
                            {"INCAR": "LASPH = .TRUE.\nENCUT = 520\n"},
                            {"INCAR": "LASPH = T\nENCUT = 400\n"})
    assert out["carried"] == ["INCAR ENCUT 400 -> 520"]
    own = carry_phase_fixes({"INCAR": "ENCUT = 400\n"}, {"INCAR": "ENCUT = 520\n"},
                            {"INCAR": "ENCUT = 600\n"})
    assert "ENCUT = 600" in own["input_files"]["INCAR"] and own["kept"]


def test_the_note_names_what_was_not_carried(tmp_path):
    from scilink.agents.sim_agents.refinement import _propagate_fixes
    run = tmp_path / "r"; run.mkdir()
    (run / "INCAR").write_text("ENCUT = 520\nISIF = 3\n")
    prev = Phase(name="relax", input_files={"INCAR": "ENCUT = 400\nISIF = 2\n"}, run_command="x", run_dir=str(run))
    nxt = Phase(name="elastic", input_files={"INCAR": "ENCUT = 400\nIBRION = 6\n"}, run_command="x", run_dir=str(run))
    note = _propagate_fixes(prev, nxt, RefinementContext(research_goal="", skill="vasp", domain=None))
    assert "carried INCAR ENCUT 400 -> 520" in note and "not carried: INCAR ISIF (phase-defining)" in note


ROUTINE = """ ZBRENT: bracketing found
 ZBRENT: interpolating
 ZBRENT: can't locate minimum, use default step
 ZBRENT: increasing intervall
 reached required accuracy - stopping structural energy minimisation
"""


def test_routine_zbrent_lines_are_not_a_problem(tmp_path):
    assert not any("ionic" in h for h in vo._classify_log_errors(ROUTINE))
    for fatal in (" ZBRENT: fatal error in bracketing\n", " ZBRENT: fatal internal in brackting\n"):
        assert any("ionic optimization stuck" in h for h in vo._classify_log_errors(fatal))


def test_a_critic_fix_that_turns_on_the_dipole_correction_gets_its_centre(tmp_path):
    from ase.build import add_adsorbate, fcc111, molecule
    from ase.io import write
    a = fcc111("Pt", (2, 2, 4), vacuum=8.0); add_adsorbate(a, molecule("CO"), 1.8, "ontop")
    s = StringIO(); write(s, a, format="vasp", direct=True)
    fix = {"verdict": "needs_fixes", "run_status": "succeeded",
           "suggested_fixes": {"INCAR": "IBRION = 2\nIDIPOL = 3\nLDIPOL = .TRUE.\n"}}
    ex = FakeVasp()
    ph = Phase(name="relax", input_files={"INCAR": "IBRION = 2\n", "POSCAR": s.getvalue()},
               run_command="vasp_std", run_dir=str(tmp_path / "run"))
    ctx = RefinementContext(research_goal="CO on Pt", skill="vasp", domain="periodic_dft", max_cycles=2)
    out = run_campaign([Stage(name="run", phases=[ph])], ex, Critic([fix, GOOD]), policy_for("autonomous"), ctx)
    assert any("DIPOL" in a for a in out["phases"][0]["completed_inputs"])      # recorded, not only logged
    assert "DIPOL = 0.5000 0.5000" in ex.runs[1]["INCAR"] and "added by SciLink" in ex.runs[1]["INCAR"]
    assert "DIPOL" not in ex.runs[0]["INCAR"]



def test_a_respelt_value_is_not_a_fix():
    out = carry_phase_fixes({"INCAR": "ENCUT = 400\nLREAL = .FALSE.\n"},
                            {"INCAR": "ENCUT = 400.0\nLREAL = F\n"},
                            {"INCAR": "ENCUT = 500\nLREAL = Auto\n"})
    assert out["carried"] == [] and out["kept"] == []
    assert "ENCUT = 500" in out["input_files"]["INCAR"]


def _slab_poscar():
    from ase.build import add_adsorbate, fcc111, molecule
    from ase.io import write
    a = fcc111("Pt", (2, 2, 4), vacuum=8.0); add_adsorbate(a, molecule("CO"), 1.8, "ontop")
    s = StringIO(); write(s, a, format="vasp", direct=True)
    return s.getvalue()


def test_a_validator_change_before_the_first_run_also_gets_its_centre(tmp_path):
    class Gate:
        """policy whose pre-run approval turns the correction on (a validator change)"""
        def __init__(self):
            self.p = policy_for("autonomous")
        def approve_change(self, inputs, verdict, ctx):
            if verdict == "pre":
                return {**inputs, "INCAR": "IBRION = 2\nIDIPOL = 3\nLDIPOL = .TRUE.\n"}
            return self.p.approve_change(inputs, verdict, ctx)
        def __getattr__(self, n):
            return getattr(self.p, n)
    ex = FakeVasp()
    ph = Phase(name="relax", input_files={"INCAR": "IBRION = 2\n", "POSCAR": _slab_poscar()},
               run_command="vasp_std", run_dir=str(tmp_path / "run"))
    ctx = RefinementContext(research_goal="CO on Pt", skill="vasp", domain="periodic_dft", max_cycles=1)
    out = run_campaign([Stage(name="run", phases=[ph])], ex, Critic([GOOD]), Gate(), ctx, pre_run_verdict="pre")
    assert "DIPOL = 0.5000 0.5000" in ex.runs[0]["INCAR"]
    assert any("DIPOL" in n for n in out["phase_notes"])


def test_a_later_phase_without_kpoints_still_runs_on_the_one_in_place(tmp_path):
    class Seeing(FakeVasp):
        def run(self, input_files, run_command, run_dir):
            d = Path(run_dir)
            self.seen = getattr(self, "seen", []) + [sorted(p.name for p in d.iterdir()) if d.exists() else []]
            return super().run(input_files, run_command, run_dir)
    run = str(tmp_path / "run")
    keep = ["OUTCAR", "INCAR", "KPOINTS", "POSCAR", "CONTCAR"]
    relax = Phase(name="relax", input_files={"INCAR": RELAX, "KPOINTS": "mesh\n", "POSCAR": "original\n"},
                  run_command="vasp_std", run_dir=run, keep_outputs=keep)
    strain = Phase(name="elastic", input_files={"INCAR": STRAIN}, run_command="vasp_std",
                   run_dir=run, carry={"POSCAR": "CONTCAR"}, keep_outputs=keep)
    ex = Seeing()
    run_campaign([Stage(name="run", phases=[relax, strain])], ex, Critic([GOOD]), policy_for("autonomous"),
                 RefinementContext(research_goal="", skill=None, domain=None, max_cycles=1))
    assert "KPOINTS" in ex.seen[1] and "OUTCAR" not in ex.seen[1]


def test_the_dipole_group_compares_values_not_spelling():
    full = "IDIPOL = 3\nLDIPOL = .TRUE.\nDIPOL = 0.5 0.5 0.44\nENCUT = 400\n"
    nxt = "IDIPOL = 3\nLDIPOL = T\nDIPOL = 0.5000 0.5000 0.4400\nENCUT = 400\nIBRION = 5\n"
    ran = full.replace("LDIPOL = .TRUE.", "LDIPOL = .FALSE.")
    out = carry_phase_fixes({"INCAR": full}, {"INCAR": ran}, {"INCAR": nxt})
    assert "LDIPOL = .FALSE." in out["input_files"]["INCAR"]


def test_a_repeated_fix_is_caught_when_scilink_completes_it(tmp_path):
    """#852's stall check must compare the deck that would run: the critic repeats an
    INCAR without DIPOL, SciLink adds it, so the raw fix never equals what ran."""
    fix = {"verdict": "needs_fixes", "run_status": "succeeded",
           "suggested_fixes": {"INCAR": "IBRION = 2\nIDIPOL = 3\nLDIPOL = .TRUE.\n"}}
    ex = FakeVasp()
    ph = Phase(name="relax", input_files={"INCAR": "IBRION = 2\n", "POSCAR": _slab_poscar()},
               run_command="vasp_std", run_dir=str(tmp_path / "run"))
    ctx = RefinementContext(research_goal="CO on Pt", skill="vasp", domain="periodic_dft", max_cycles=5)
    out = run_campaign([Stage(name="run", phases=[ph])], ex, Critic([fix]), policy_for("autonomous"), ctx)
    assert len(ex.runs) == 2                      # the fixed deck ran once, the repeat did not
    assert out["phases"][0]["status"] != "success"
