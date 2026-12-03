"""Multi-phase periodic DFT: relax first, then the property on the relaxed geometry.

One VASP run has one IBRION, so frequencies or elastic constants on a relaxed
structure need two runs. The agent may now answer with ``phases``; the first
phase is the normal deck, later phases carry the previous phase's final
structure (CONTCAR -> POSCAR) and keep their main outputs per phase. Engines
whose skill declares no ``final_structure_file`` (QE embeds its geometry) are
never offered phases.

Offline: the LLM is a canned reply, the engine a fake executor.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ase")          # before the sim_agents imports: skip, not error, without ase
from ase.build import bulk  # noqa: E402
from ase.io import write  # noqa: E402

from scilink.agents.sim_agents import refinement  # noqa: E402
from scilink.agents.sim_agents.periodic_dft_agent import PeriodicDFTAgent  # noqa: E402
from scilink.agents.sim_agents.refinement import (  # noqa: E402
    Executor, Phase, RefinementContext, Stage, policy_for, run_campaign,
)


RELAX = "IBRION = 2\nNSW = 80\nISIF = 3\nISMEAR = 0\n"
STRAIN = "IBRION = 6\nISIF = 3\nNSW = 1\nISMEAR = 0\n"
KP = "Automatic\n0\nGamma\n6 6 6\n"


class CannedModel:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate_content(self, prompt, generation_config=None):
        self.prompts.append(prompt)
        return SimpleNamespace(text=json.dumps(self.reply))


def _agent(reply, monkeypatch, pseudo=False):
    a = PeriodicDFTAgent.__new__(PeriodicDFTAgent)          # bypass credentialed __init__
    a.logger = logging.getLogger("test_dft_phases")
    a.model = CannedModel(reply)
    a.generation_config = None
    if pseudo:
        # stand-in for the library-grounded step: it adds the spec + prep script
        def fake_inject(result, ctx, software, agent_choice=None, overrides=None):
            result["input_files"]["POTCAR.spec"] = "Mg Mg\nO O\n"
            result["input_files"]["prepare_pseudopotentials.sh"] = "#!/bin/sh\n"
        monkeypatch.setattr(a, "_inject_pseudopotentials", fake_inject)
    monkeypatch.setattr(a, "_pseudopotential_context", lambda *x, **k: None)
    return a


@pytest.fixture
def mgo(tmp_path):
    p = tmp_path / "mgo.extxyz"
    write(str(p), bulk("MgO", "rocksalt", a=4.21, cubic=True), format="extxyz")
    return str(p)


# ── the agent ────────────────────────────────────────────────────────────

def test_vasp_prompt_offers_phases_and_qe_does_not(mgo, monkeypatch):
    a = _agent({"input_files": {"INCAR": RELAX, "KPOINTS": KP}}, monkeypatch)
    a.generate_inputs(mgo, "bulk modulus of MgO", software="vasp", allow_phases=True)
    assert "**Several runs:**" in a.model.prompts[-1] and "`CONTCAR` becomes its `POSCAR`" in a.model.prompts[-1]
    q = _agent({"input_files": {"qe.in": "&control\n/\n"}}, monkeypatch)
    q.generate_inputs(mgo, "bulk modulus of MgO", software="qe", allow_phases=True)
    assert "**Several runs:**" not in q.model.prompts[-1]


def test_relax_then_strain_becomes_two_phases(mgo, monkeypatch):
    reply = {"phases": [
        {"name": "relax", "input_files": {"INCAR": RELAX, "KPOINTS": KP}},
        {"name": "elastic", "input_files": {"INCAR": STRAIN, "KPOINTS": KP,
                                            "POSCAR": "the LLM wrote one anyway\n"}}]}
    r = _agent(reply, monkeypatch, pseudo=True).generate_inputs(mgo, "bulk modulus", software="vasp", allow_phases=True)
    assert r["status"] == "success"
    first, second = r["phases"]
    # the first phase is the normal deck: exact POSCAR, pseudopotential files
    assert r["input_files"] == first["input_files"]
    assert "Mg" in first["input_files"]["POSCAR"] and "POTCAR.spec" in first["input_files"]
    assert first.get("carry") is None
    assert first["keep_outputs"] == ["OUTCAR", "OSZICAR", "vasprun.xml", "INCAR", "KPOINTS", "POSCAR", "CONTCAR"]
    # the later phase: its own INCAR, the shared support files, no POSCAR of its own
    assert second["name"] == "elastic" and second["input_files"]["INCAR"] == STRAIN
    assert "POSCAR" not in second["input_files"]
    assert second["input_files"]["POTCAR.spec"] == first["input_files"]["POTCAR.spec"]
    assert second["carry"] == {"POSCAR": "CONTCAR"}


def test_a_one_phase_answer_is_a_single_deck(mgo, monkeypatch):
    reply = {"phases": [{"name": "relax", "input_files": {"INCAR": RELAX, "KPOINTS": KP}}]}
    r = _agent(reply, monkeypatch).generate_inputs(mgo, "lattice constant", software="vasp", allow_phases=True)
    assert r["status"] == "success" and "phases" not in r
    assert r["input_files"]["INCAR"] == RELAX and "POSCAR" in r["input_files"]


def test_an_engine_that_cannot_chain_rejects_phases(mgo, monkeypatch):
    reply = {"phases": [{"name": "a", "input_files": {"qe.in": "x"}},
                        {"name": "b", "input_files": {"qe.in": "y"}}]}
    r = _agent(reply, monkeypatch).generate_inputs(mgo, "x", software="qe", allow_phases=True)
    assert r["status"] == "error" and "final_structure_file" in r["message"]


def test_malformed_phases_are_an_error(mgo, monkeypatch):
    r = _agent({"phases": [{"name": "relax"}]}, monkeypatch).generate_inputs(mgo, "x", software="vasp", allow_phases=True)
    assert r["status"] == "error" and "phases" in r["message"]


# ── the pipeline ─────────────────────────────────────────────────────────

def test_collect_phases_passes_carry_and_kept_outputs():
    from scilink.agents.sim_agents.simulation_pipeline import _collect_phases
    gen = {"phases": [{"name": "relax", "input_files": {"INCAR": RELAX}, "keep_outputs": ["OUTCAR"]},
                      {"name": "elastic", "input_files": {"INCAR": STRAIN},
                       "carry": {"POSCAR": "CONTCAR"}, "keep_outputs": ["OUTCAR"]}]}
    a, b = _collect_phases(gen, "/tmp/run", "vasp_std")
    assert a.carry == {} and b.carry == {"POSCAR": "CONTCAR"} and b.keep_outputs == ["OUTCAR"]
    assert a.run_dir == b.run_dir                       # sequential phases share a folder


def test_the_validator_sees_every_phase_without_repeats():
    from scilink.agents.sim_agents.simulation_pipeline import _validation_files
    gen = {"input_files": {"INCAR": RELAX, "KPOINTS": KP},
           "phases": [{"name": "relax", "input_files": {"INCAR": RELAX, "KPOINTS": KP}},
                      {"name": "elastic", "input_files": {"INCAR": STRAIN, "KPOINTS": KP}}]}
    assert _validation_files(gen) == {"INCAR": RELAX, "KPOINTS": KP, "elastic/INCAR": STRAIN}
    # molecular QC: input_files already hold every deck -> unchanged
    qc = {"input_files": {"a.nw": "A", "b.nw": "B"},
          "phases": [{"name": "a.nw", "input_files": {"a.nw": "A"}},
                     {"name": "b.nw", "input_files": {"b.nw": "B"}}]}
    assert _validation_files(qc) == {"a.nw": "A", "b.nw": "B"}


# ── the campaign ─────────────────────────────────────────────────────────

class FakeVasp(Executor):
    """Writes the inputs, records what each run was given, and plays VASP:
    a relaxation writes a new CONTCAR; every run writes OUTCAR."""

    def __init__(self, write_contcar=True):
        # True / False, or f(INCAR text) -> bool to decide per run
        self.runs, self.write_contcar = [], write_contcar

    def run(self, input_files, run_command, run_dir):
        d = Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        for n, c in input_files.items():
            (d / n).write_text(c)
        # what the engine actually reads: the folder's files after this run's
        # inputs are written (a fix carries only the files it changes)
        incar = (d / "INCAR").read_text() if (d / "INCAR").exists() else ""
        poscar = (d / "POSCAR").read_text() if (d / "POSCAR").exists() else None
        self.runs.append({"INCAR": incar, "POSCAR": poscar})
        writes = self.write_contcar(incar) if callable(self.write_contcar) else self.write_contcar
        if writes:
            tag = "relaxed" if "IBRION = 2" in incar else f"after-strain-{len(self.runs)}"
            (d / "CONTCAR").write_text(tag + "\n")
        (d / "OUTCAR").write_text(f"OUTCAR of run {len(self.runs)}\n")
        return {"status": "completed", "output_dir": str(d), "returncode": 0}


class Critic:
    def __init__(self, verdicts):
        self.verdicts, self.n = list(verdicts), 0

    def assess(self, output_dir, research_goal, **kw):
        v = self.verdicts[min(self.n, len(self.verdicts) - 1)]
        self.n += 1
        return dict(v)


GOOD = {"verdict": "good", "run_status": "succeeded", "suggested_fixes": None}


def _campaign(tmp_path, executor, verdicts=(GOOD,), **phase2):
    run = str(tmp_path / "run")
    relax = Phase(name="relax", input_files={"INCAR": RELAX, "POSCAR": "original\n"},
                  run_command="vasp_std", run_dir=run, keep_outputs=["OUTCAR"])
    strain = Phase(name="elastic", input_files={"INCAR": STRAIN}, run_command="vasp_std",
                   run_dir=run, carry={"POSCAR": "CONTCAR"}, keep_outputs=["OUTCAR"], **phase2)
    ctx = RefinementContext(research_goal="bulk modulus", skill=None, domain=None, max_cycles=3)
    out = run_campaign([Stage(name="run", phases=[relax, strain])], executor,
                       Critic(verdicts), policy_for("autonomous"), ctx)
    return out, relax, strain, Path(run)


def test_the_second_phase_starts_from_the_relaxed_geometry(tmp_path):
    ex = FakeVasp()
    out, _, strain, run = _campaign(tmp_path, ex)
    assert out["status"] == "success"
    assert [r["POSCAR"] for r in ex.runs] == ["original\n", "relaxed\n"]
    # each phase's OUTCAR is kept, since phase 2 overwrote the shared one
    kept = sorted(p.name for p in (run / refinement.PHASE_LOG_DIR).iterdir())
    assert "01_relax.OUTCAR" in kept and "02_elastic.OUTCAR" in kept
    assert (run / refinement.PHASE_LOG_DIR / "01_relax.OUTCAR").read_text() == "OUTCAR of run 1\n"


def test_a_rerun_of_the_second_phase_keeps_the_carried_geometry(tmp_path):
    """Phase 2 overwrites CONTCAR; a refinement re-run must still start from
    the relaxed geometry, not from phase 2's own output."""
    fix = {"verdict": "needs_fixes", "run_status": "failed",
           "suggested_fixes": {"INCAR": STRAIN + "POTIM = 0.015\n"}}
    ex = FakeVasp()
    _campaign(tmp_path, ex, verdicts=(GOOD, fix, GOOD))
    assert [r["POSCAR"] for r in ex.runs] == ["original\n", "relaxed\n", "relaxed\n"]
    assert "POTIM" in ex.runs[2]["INCAR"]                  # the fix did reach the re-run


def test_no_contcar_means_the_second_phase_does_not_run(tmp_path):
    ex = FakeVasp(write_contcar=False)
    out, _, _, _ = _campaign(tmp_path, ex)
    assert len(ex.runs) == 1 and out["status"] != "success"
    rec = out["phases"][-1]
    assert rec["failure_class"] == "carry" and "CONTCAR" in rec["error"]


def test_a_stale_contcar_from_an_earlier_attempt_is_not_carried(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    old = run / "CONTCAR"
    old.write_text("from an earlier attempt\n")
    past = time.time() - 3600
    os.utime(old, (past, past))
    ex = FakeVasp(write_contcar=False)                   # this attempt's relax writes none
    out, _, _, _ = _campaign(tmp_path, ex)
    assert len(ex.runs) == 1 and "stale" in out["phases"][-1]["error"]


def test_carrying_does_not_rewrite_the_generation_result(tmp_path):
    from scilink.agents.sim_agents.simulation_pipeline import _collect_phases
    gen = {"phases": [{"name": "relax", "input_files": {"INCAR": RELAX, "POSCAR": "original\n"}},
                      {"name": "elastic", "input_files": {"INCAR": STRAIN},
                       "carry": {"POSCAR": "CONTCAR"}}]}
    phases = _collect_phases(gen, str(tmp_path / "run"), "vasp_std")
    ctx = RefinementContext(research_goal="g", skill=None, domain=None)
    run_campaign([Stage(name="run", phases=phases)], FakeVasp(), Critic([GOOD]),
                 policy_for("autonomous"), ctx)
    assert "POSCAR" not in gen["phases"][1]["input_files"]   # still what was generated


def test_a_stale_output_is_not_kept_under_the_wrong_phase(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    ph = Phase(name="p", input_files={}, run_command="x", run_dir=str(run), keep_outputs=["OUTCAR"])
    (run / "OUTCAR").write_text("old\n")
    past = time.time() - 3600
    os.utime(run / "OUTCAR", (past, past))
    before = refinement._file_stamps(str(run), ["OUTCAR"])     # the phase then writes nothing
    refinement._keep_phase_log(ph, 1, before=before)
    assert not (run / refinement.PHASE_LOG_DIR / "01_p.OUTCAR").exists()
    (run / "OUTCAR").write_text("this phase\n")                  # ... or does write it
    refinement._keep_phase_log(ph, 1, before=before)
    assert (run / refinement.PHASE_LOG_DIR / "01_p.OUTCAR").read_text() == "this phase\n"




# ── longer chains ────────────────────────────────────────────────────────

SCF = "NSW = 0\nISMEAR = -5\nLCHARG = .TRUE.\n"
BANDS = "NSW = 0\nICHARG = 11\nISMEAR = 0\n"


def _three(tmp_path, ex):
    run = str(tmp_path / "run")
    mk = lambda name, incar, **kw: Phase(name=name, input_files={"INCAR": incar, **kw.pop("files", {})},
                                         run_command="vasp_std", run_dir=run,
                                         keep_outputs=["OUTCAR"], **kw)
    phases = [mk("relax", RELAX, files={"POSCAR": "original\n"}),
              mk("scf", SCF, carry={"POSCAR": "CONTCAR"}),
              mk("bands", BANDS, carry={"POSCAR": "CONTCAR"})]
    ctx = RefinementContext(research_goal="band structure", skill=None, domain=None)
    return run_campaign([Stage(name="run", phases=phases)], ex, Critic([GOOD]),
                        policy_for("autonomous"), ctx), Path(run)


def test_three_phases_each_start_from_the_phase_before(tmp_path):
    ex = FakeVasp()
    out, run = _three(tmp_path, ex)
    assert out["status"] == "success"
    # phase 3 starts from phase 2's CONTCAR, not phase 1's
    assert [r["POSCAR"] for r in ex.runs] == ["original\n", "relaxed\n", "after-strain-2\n"]
    kept = sorted(p.name for p in (run / refinement.PHASE_LOG_DIR).iterdir() if p.name.endswith("OUTCAR"))
    assert kept == ["01_relax.OUTCAR", "02_scf.OUTCAR", "03_bands.OUTCAR"]


def test_a_middle_phase_that_writes_no_contcar_stops_the_chain(tmp_path):
    """Phase 1's CONTCAR is only seconds old when phase 3 starts; it must still
    be refused, because phase 2 did not rewrite it."""
    ex = FakeVasp(write_contcar=lambda incar: "IBRION = 2" in incar)   # only the relax writes one
    out, _ = _three(tmp_path, ex)
    assert len(ex.runs) == 2 and out["status"] != "success"
    assert out["phases"][-1]["failure_class"] == "carry" and "stale" in out["phases"][-1]["error"]


def test_the_agent_builds_three_phases(mgo, monkeypatch):
    reply = {"phases": [{"name": n, "input_files": {"INCAR": i, "KPOINTS": KP}}
                        for n, i in (("relax", RELAX), ("scf", SCF), ("bands", BANDS))]}
    r = _agent(reply, monkeypatch, pseudo=True).generate_inputs(mgo, "band structure", software="vasp", allow_phases=True)
    assert [p["name"] for p in r["phases"]] == ["relax", "scf", "bands"]
    assert all(p["carry"] == {"POSCAR": "CONTCAR"} for p in r["phases"][1:])
    assert all("POSCAR" not in p["input_files"] for p in r["phases"][1:])


# ── second review ────────────────────────────────────────────────────────

def test_a_caller_that_runs_one_deck_is_never_offered_phases(mgo, monkeypatch):
    """The orchestrator's DFT tool runs input_files only: phases must not be
    offered there, and a multi-phase reply must fail rather than drop phase 2."""
    a = _agent({"input_files": {"INCAR": RELAX, "KPOINTS": KP}}, monkeypatch)
    a.generate_inputs(mgo, "bulk modulus", software="vasp")              # default: no phases
    assert "**Several runs:**" not in a.model.prompts[-1]
    reply = {"phases": [{"name": "relax", "input_files": {"INCAR": RELAX}},
                        {"name": "elastic", "input_files": {"INCAR": STRAIN}}]}
    r = _agent(reply, monkeypatch).generate_inputs(mgo, "bulk modulus", software="vasp")
    assert r["status"] == "error" and "single deck" in r["message"]


def test_only_the_workflow_asks_for_phases(monkeypatch, mgo, tmp_path):
    from scilink.agents.sim_agents import simulation_pipeline as sp
    seen = []

    def fake(self, *a, **kw):
        seen.append(kw.get("allow_phases"))
        return {"status": "error", "message": "stop here"}
    monkeypatch.setattr(PeriodicDFTAgent, "generate_inputs", fake)
    monkeypatch.setattr(PeriodicDFTAgent, "__init__", lambda self, **kw: None)
    sp._generate_inputs(scale="periodic_dft", software="vasp", method="llm", structure_file=mgo,
                        request="x", output_dir=str(tmp_path), api_key=None, base_url=None,
                        model_name="m")                                    # the orchestrator's call
    assert seen == [False]
    import inspect
    assert "allow_phases=True" in inspect.getsource(sp._run_workflow_once)


def test_cluster_does_not_redownload_an_untouched_file(tmp_path):
    """A remote file the job did not touch is not downloaded again, so its
    local copy stays untouched and is not mistaken for this phase's output."""
    from scilink.agents.sim_agents.cluster_executor import ClusterExecutor
    import stat as st
    remote = {"CONTCAR": (1_600_000_000, 9)}
    downloads = []

    class Conn:
        def listdir(self, d):
            return [SimpleNamespace(filename=n, st_mode=st.S_IFREG | 0o644, st_mtime=m, st_size=z)
                    for n, (m, z) in remote.items()]

        def download(self, r, local):
            downloads.append(r)
            Path(local).write_text(f"copy {len(downloads)}\n")
    ex = ClusterExecutor.__new__(ClusterExecutor)
    ex.conn = Conn()
    ex._download_outputs("/remote/run", tmp_path)
    before = refinement._file_stamps(str(tmp_path), ["CONTCAR"])
    ex._download_outputs("/remote/run", tmp_path)                      # job left it alone
    assert len(downloads) == 1 and not refinement._written_since(str(tmp_path), "CONTCAR", before)
    remote["CONTCAR"] = (1_600_000_500, 12)                             # the next job rewrote it
    ex._download_outputs("/remote/run", tmp_path)
    assert len(downloads) == 2 and refinement._written_since(str(tmp_path), "CONTCAR", before)


def test_single_deck_callers_are_told_not_to_return_phases(mgo, monkeypatch):
    a = _agent({"input_files": {"INCAR": RELAX, "KPOINTS": KP}}, monkeypatch)
    a.generate_inputs(mgo, "bulk modulus", software="vasp")
    assert "**One run:**" in a.model.prompts[-1] and "**Several runs:**" not in a.model.prompts[-1]
    a.generate_inputs(mgo, "bulk modulus", software="vasp", allow_phases=True)
    assert "**One run:**" not in a.model.prompts[-1]


def test_the_critic_is_told_which_step_it_judges(tmp_path):
    from scilink.agents.sim_agents.simulation_pipeline import _collect_phases
    gen = {"phases": [{"name": "relax", "input_files": {"INCAR": RELAX, "POSCAR": "o\n"}},
                      {"name": "elastic", "input_files": {"INCAR": STRAIN}, "carry": {"POSCAR": "CONTCAR"}}]}
    phases = _collect_phases(gen, str(tmp_path / "run"), "vasp_std")
    assert phases[0].step == "step 1 of 2 (relax -> elastic)"

    class Recording(Critic):
        goals = []

        def assess(self, output_dir, research_goal, **kw):
            Recording.goals.append(research_goal)
            return super().assess(output_dir, research_goal, **kw)
    ctx = RefinementContext(research_goal="bulk modulus of MgO", skill=None, domain=None)
    run_campaign([Stage(name="run", phases=phases)], FakeVasp(), Recording([GOOD]),
                 policy_for("autonomous"), ctx)
    assert Recording.goals[0].startswith("bulk modulus of MgO") and "step 1 of 2" in Recording.goals[0]
    assert "step 2 of 2" in Recording.goals[1]
    # a single deck is judged against the plain goal
    single = _collect_phases({"input_files": {"INCAR": RELAX}}, str(tmp_path / "r2"), "vasp_std")
    assert single[0].step == ""


def test_a_carry_phase_first_in_its_folder_refuses_a_leftover(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "CONTCAR").write_text("from an earlier attempt\n")
    ph = Phase(name="elastic", input_files={"INCAR": STRAIN}, run_command="vasp_std",
               run_dir=str(run), carry={"POSCAR": "CONTCAR"})
    ctx = RefinementContext(research_goal="g", skill=None, domain=None)
    ex = FakeVasp()
    out = run_campaign([Stage(name="run", phases=[ph])], ex, Critic([GOOD]),
                       policy_for("autonomous"), ctx)
    assert ex.runs == [] and out["phases"][-1]["failure_class"] == "carry"


# ── Maxim's review (#850) ────────────────────────────────────────────────

def test_an_input_only_run_leaves_every_phase_deck_on_disk(tmp_path):
    from scilink.agents.sim_agents.simulation_pipeline import _phase_run_note, _save_phase_decks
    gen = {"input_files": {"INCAR": RELAX}, "phases": [
        {"name": "relax", "input_files": {"INCAR": RELAX, "KPOINTS": KP}},
        {"name": "elastic", "input_files": {"INCAR": STRAIN, "KPOINTS": KP}, "carry": {"POSCAR": "CONTCAR"}}]}
    _save_phase_decks(gen, str(tmp_path))
    assert (tmp_path / "phase_decks/01_relax/INCAR").read_text() == RELAX
    assert (tmp_path / "phase_decks/02_elastic/INCAR").read_text() == STRAIN
    note = _phase_run_note(gen)
    assert "2 runs that must run in order" in note and "02_elastic (first copy the previous run's CONTCAR -> POSCAR)" in note
    assert _phase_run_note({"input_files": {"INCAR": RELAX}}) is None


def test_single_deck_prompts_leave_out_the_phases_guidance(mgo, monkeypatch):
    a = _agent({"input_files": {"INCAR": RELAX, "KPOINTS": KP}}, monkeypatch)
    a.generate_inputs(mgo, "bulk modulus", software="vasp")
    single = a.model.prompts[-1]
    a.generate_inputs(mgo, "bulk modulus", software="vasp", allow_phases=True)
    multi = a.model.prompts[-1]
    assert "Multi-step calculations (phases)" not in single and "<!--" not in single
    assert "Multi-step calculations (phases)" in multi and "<!--" not in multi


def test_empty_phases_beside_a_deck_is_a_deck(mgo, monkeypatch):
    r = _agent({"input_files": {"INCAR": RELAX, "KPOINTS": KP}, "phases": []}, monkeypatch).generate_inputs(
        mgo, "x", software="vasp", allow_phases=True)
    assert r["status"] == "success" and "phases" not in r
    bad = _agent({"phases": [{"name": "relax"}]}, monkeypatch).generate_inputs(mgo, "x", software="vasp",
                                                                               allow_phases=True)
    assert bad["status"] == "error" and bad["raw_result"]["phases"] == [{"name": "relax"}]


def test_the_last_step_is_told_to_answer_the_goal():
    ctx = RefinementContext(research_goal="bulk modulus", skill=None, domain=None)
    first = refinement._phase_goal(ctx, Phase("relax", {}, "x", "/r", step="step 1 of 2 (relax -> elastic)"))
    last = refinement._phase_goal(ctx, Phase("elastic", {}, "x", "/r", step="step 2 of 2 (relax -> elastic)"))
    assert "Later steps compute" in first and "LAST step" in last and "Later steps" not in last


def test_the_vasp_hook_carries_shared_tags_only():
    from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
    gen = {"INCAR": "ENCUT = 400\nIBRION = 2\nISIF = 3\nISMEAR = 0\n", "KPOINTS": KP}
    ran = {"INCAR": "ENCUT = 520\nIBRION = 1\nISIF = 3\nISMEAR = 0\nPREC = Accurate\n", "KPOINTS": KP + "#\n"}
    nxt = {"INCAR": "ENCUT = 400\nIBRION = 6\nISIF = 3\nISMEAR = 0\n", "KPOINTS": KP}
    out = carry_phase_fixes(generated=gen, ran=ran, next_inputs=nxt)
    inc = out["input_files"]["INCAR"]
    assert "ENCUT = 520" in inc and "PREC = Accurate" in inc and "IBRION = 6" in inc and "ENCUT = 400" not in inc
    assert out["input_files"]["KPOINTS"] == KP + "#\n"                    # began identical: kept identical
    assert any("IBRION" in k for k in out["kept"])


def test_a_critic_fix_to_the_relax_reaches_the_property_phase(tmp_path):
    fix = {"verdict": "needs_fixes", "run_status": "failed",
           "suggested_fixes": {"INCAR": RELAX.replace("ISMEAR = 0", "ISMEAR = 0\nENCUT = 520")}}
    ex = FakeVasp()
    run = str(tmp_path / "run")
    relax = Phase(name="relax", input_files={"INCAR": RELAX + "ENCUT = 400\n", "POSCAR": "original\n"},
                  run_command="vasp_std", run_dir=run)
    strain = Phase(name="elastic", input_files={"INCAR": STRAIN + "ENCUT = 400\n"}, run_command="vasp_std",
                   run_dir=run, carry={"POSCAR": "CONTCAR"})
    ctx = RefinementContext(research_goal="bulk modulus", skill="vasp", domain="periodic_dft", max_cycles=3)
    out = run_campaign([Stage(name="run", phases=[relax, strain])], ex, Critic([fix, GOOD, GOOD]),
                       policy_for("autonomous"), ctx)
    assert "ENCUT = 520" in ex.runs[-1]["INCAR"] and "IBRION = 6" in ex.runs[-1]["INCAR"]
    assert any("ENCUT 400 -> 520" in n for n in out["phase_notes"])


def test_a_carry_failure_is_reported_on_the_result(tmp_path):
    out, _, _, _ = _campaign(tmp_path, FakeVasp(write_contcar=False))
    assert out["carry_failures"] and "CONTCAR" in out["carry_failures"][0]


def test_a_leftover_in_a_reused_remote_folder_is_not_downloaded(tmp_path):
    """Present before the job was submitted and unchanged after it: not this job's."""
    from scilink.agents.sim_agents.cluster_executor import ClusterExecutor
    import stat as st
    remote = {"CONTCAR": (1_600_000_000, 9)}
    downloads = []

    class Conn:
        def listdir(self, d):
            return [SimpleNamespace(filename=n, st_mode=st.S_IFREG | 0o644, st_mtime=m, st_size=z)
                    for n, (m, z) in remote.items()]

        def download(self, r, local):
            downloads.append(r)
            Path(local).write_text("x\n")
    ex = ClusterExecutor.__new__(ClusterExecutor)
    ex.conn = Conn()
    ex._presubmit = {"/remote/run": {"CONTCAR": (1_600_000_000, 9)}}       # what submit() saw
    ex._download_outputs("/remote/run", tmp_path)
    assert downloads == [] and not (tmp_path / "CONTCAR").exists()
    remote["CONTCAR"] = (1_600_000_900, 11)                                 # the job did write it
    ex._download_outputs("/remote/run", tmp_path)
    assert downloads == ["/remote/run/CONTCAR"]



def test_a_fix_to_the_relax_reaches_every_later_phase(tmp_path):
    """relax -> scf -> bands: ENCUT 400 -> 520 on the relax reaches the bands run
    too (it reads the scf charge density built at 520)."""
    fix = {"verdict": "needs_fixes", "run_status": "failed",
           "suggested_fixes": {"INCAR": RELAX + "ENCUT = 520\n"}}
    ex = FakeVasp()
    run = str(tmp_path / "run")
    mk = lambda n, inc, **kw: Phase(name=n, input_files={"INCAR": inc + "ENCUT = 400\n", **kw.pop("files", {})},
                                    run_command="vasp_std", run_dir=run, **kw)
    phases = [mk("relax", RELAX, files={"POSCAR": "original\n"}),
              mk("scf", SCF, carry={"POSCAR": "CONTCAR"}),
              mk("bands", BANDS, carry={"POSCAR": "CONTCAR"})]
    ctx = RefinementContext(research_goal="bands", skill="vasp", domain="periodic_dft", max_cycles=3)
    run_campaign([Stage(name="run", phases=phases)], ex, Critic([fix, GOOD, GOOD, GOOD]),
                 policy_for("autonomous"), ctx)
    assert "ENCUT = 520" in ex.runs[-2]["INCAR"] and "ENCUT = 520" in ex.runs[-1]["INCAR"]
    assert "ICHARG = 11" in ex.runs[-1]["INCAR"]


def test_a_later_phase_keeps_its_own_deliberate_value():
    from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
    gen = {"INCAR": "EDIFF = 1E-5\nENCUT = 400\n"}
    ran = {"INCAR": "EDIFF = 1E-6\nENCUT = 520\n"}
    nxt = {"INCAR": "EDIFF = 1E-8\nENCUT = 400\nIBRION = 5\n"}     # frequency run: tighter on purpose
    out = carry_phase_fixes(generated=gen, ran=ran, next_inputs=nxt)
    inc = out["input_files"]["INCAR"]
    assert "EDIFF = 1E-8" in inc and "ENCUT = 520" in inc
    assert any("EDIFF (the next phase's own value)" in k for k in out["kept"])


def test_semicolon_lines_keep_their_other_tags():
    from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
    gen = {"INCAR": "ISMEAR = 0; SIGMA = 0.05\nENCUT = 400\n"}
    ran = {"INCAR": "ISMEAR = 0; SIGMA = 0.02\nENCUT = 400\n"}
    nxt = {"INCAR": "ISMEAR = 0; SIGMA = 0.05  # gaussian\nIBRION = 6\n"}
    inc = carry_phase_fixes(generated=gen, ran=ran, next_inputs=nxt)["input_files"]["INCAR"]
    assert inc.count("SIGMA") == 1 and "SIGMA = 0.02" in inc and "ISMEAR = 0" in inc and "# gaussian" in inc


def test_a_retry_clears_the_previous_attempts_phase_decks(tmp_path):
    from scilink.agents.sim_agents.simulation_pipeline import _save_phase_decks
    three = {"phases": [{"name": n, "input_files": {"INCAR": n}} for n in ("relax", "scf", "bands")]}
    _save_phase_decks(three, str(tmp_path))
    assert (tmp_path / "phase_decks/03_bands").is_dir()
    _save_phase_decks({"input_files": {"INCAR": "x"}}, str(tmp_path))         # retry: one deck
    assert not (tmp_path / "phase_decks").exists()



def test_a_bang_comment_before_a_hash_is_one_comment():
    from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes
    out = carry_phase_fixes(generated={"INCAR": "ENCUT = 400 ! cutoff # eV\n"},
                            ran={"INCAR": "ENCUT = 520\n"},
                            next_inputs={"INCAR": "ENCUT = 400\nIBRION = 6\n"})
    assert "ENCUT = 520" in out["input_files"]["INCAR"]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
