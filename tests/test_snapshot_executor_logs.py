"""The critic sees the engine's own output, not only what a skill parser matched.

A skill's ``snapshot_run`` parser reports convergence and a fixed list of error
patterns. An error outside that list -- with the engine's own advice on fixing
it -- used to be filtered out before the critic saw it. Real case: VASP 6.4.3
stopping an IBRION = 6 / ISIF = 3 run with "remove the tag NPAR"; the critic got
"no log error hints", guessed a truncated run, and the same crash repeated.

Now every parsed snapshot carries the tail of the executor's run_stdout.log /
run_stderr.log, and the VASP parser reads those files too.
"""
import json
import shutil
from pathlib import Path

from scilink.agents.sim_agents import critics
from scilink.skills.periodic_dft.vasp import vasp_output as vo

NWCHEM_OUT = Path(__file__).resolve().parent / "fixtures" / "nwchem" / "h2o_b3lyp_smoketest.out"

NPAR_BOX = """\
 -----------------------------------------------------------------------------
|                                                                             |
|     EEEEEEE  RRRRRR   RRRRRR   OOOOOOO  RRRRRR      ###     ###     ###     |
|     E        R     R  R     R  O     O  R     R     ###     ###     ###     |
|     EEEEEEE  R     R  R     R  OOOOOOO  R     R     ###     ###     ###     |
|                                                                             |
|     VASP internal routines have requested a change of the k-point set.      |
|     Unfortunately, this is only possible if NPAR=number of nodes.           |
|     Please remove the tag NPAR from the INCAR file and restart the          |
|     calculation.                                                            |
|                                                                             |
|       ---->  I REFUSE TO CONTINUE WITH THIS SICK JOB ... BYE!!! <----       |
|                                                                             |
 -----------------------------------------------------------------------------
"""


def _prompt_view(snapshot):
    """What the critic prompt actually receives (critics.py truncates it)."""
    return json.dumps(snapshot, indent=2, default=str)[:12000]


def test_vasp_snapshot_hands_the_critic_the_engine_error(tmp_path):
    # a long stdout before the error: the tail must still reach the prompt
    (tmp_path / "run_stdout.log").write_text(
        "".join(f" DAV: {i:3d}   -0.47865E+02   -0.1E-06   0.5E-03  1504  0.1E-01\n"
                for i in range(400)) + NPAR_BOX)
    (tmp_path / "run_stderr.log").write_text(
        "prterun detected that one or more processes exited with non-zero status\n")
    (tmp_path / "OUTCAR").write_text(" vasp.6.4.3\n NELM   =     60\n")
    snap = critics._snapshot_run_outputs(str(tmp_path), "vasp")
    tails = snap["executor_log_tails"]
    assert set(tails) == {"run_stdout.log", "run_stderr.log"}
    assert all(len(t) <= critics._EXECUTOR_TAIL_CHARS for t in tails.values())
    view = _prompt_view(snap)
    assert "remove the tag NPAR" in view and "prterun detected" in view
    # this error matches no hint pattern: the fatal box marks it failed, and the
    # tail is what carries the explanation
    assert "run_stdout.log" in snap["files_found"]
    assert snap["convergence_status"] == "failed"
    assert not any("NELM" in h for h in snap["log_error_hints"])   # OUTCAR echo not read


def test_known_vasp_patterns_still_match_in_executor_stdout(tmp_path):
    (tmp_path / "run_stdout.log").write_text(" ZBRENT: fatal error in bracketing\n")
    snap = vo.snapshot_run(str(tmp_path))
    assert any(h.startswith("ZBRENT") for h in snap["log_error_hints"])
    assert snap["convergence_status"] == "failed"


def test_legacy_vasp_log_names_still_work(tmp_path):
    (tmp_path / "vasp.out").write_text(" ZBRENT: fatal error in bracketing\n")
    assert any(h.startswith("ZBRENT") for h in vo.snapshot_run(str(tmp_path))["log_error_hints"])


def test_nwchem_parsed_snapshot_plus_tails_fit_the_prompt(tmp_path):
    # a real NWChem output as the executor writes it, plus an error tail in stderr
    shutil.copy(NWCHEM_OUT, tmp_path / "run_stdout.log")
    (tmp_path / "run_stderr.log").write_text(" ARMCI DASSERT fail: memory exhausted -- custom marker\n")
    snap = critics._snapshot_run_outputs(str(tmp_path), "nwchem")
    assert "executor_log_tails" in snap
    assert "custom marker" in _prompt_view(snap)


def test_no_logs_no_key_and_generic_snapshot_unchanged(tmp_path):
    (tmp_path / "run_stdout.log").write_text("   \n")          # empty: left out
    snap = critics._snapshot_run_outputs(str(tmp_path), "vasp")
    assert "executor_log_tails" not in snap
    gen = critics._snapshot_run_outputs(str(tmp_path), None)   # no skill: generic path
    assert gen.get("snapshot_kind") == "generic" and "executor_log_tails" not in gen


def test_vasp_out_is_read_when_the_command_redirects_vasp(tmp_path):
    # run command "mpirun vasp_std > vasp.out": run_stdout.log empty, stderr has noise
    (tmp_path / "run_stdout.log").write_text("")
    (tmp_path / "run_stderr.log").write_text("Lmod has detected the following error\n")
    (tmp_path / "vasp.out").write_text(" ZBRENT: fatal error in bracketing\n VERY BAD NEWS!\n")
    (tmp_path / "OUTCAR").write_text(" NELM   =     60\n")
    snap = vo.snapshot_run(str(tmp_path))
    hints = snap["log_error_hints"]
    assert any(h.startswith("ZBRENT") for h in hints) and any(h.startswith("VERY BAD NEWS") for h in hints)
    assert not any("NELM" in h for h in hints)
    assert snap["convergence_status"] == "failed"


def test_non_ascii_tails_still_fit_the_prompt(tmp_path):
    (tmp_path / "run_stdout.log").write_text("".join("█" * 70 + "\n" for _ in range(200)))
    (tmp_path / "run_stderr.log").write_text("stderr marker: segmentation fault\n")
    snap = critics._snapshot_run_outputs(str(tmp_path), "vasp")
    assert all(len(json.dumps(t)) <= critics._EXECUTOR_TAIL_CHARS + 2
               for t in snap["executor_log_tails"].values())
    assert "stderr marker" in _prompt_view(snap)


def test_nelm_hint_is_the_scf_failure_not_the_startup_warning(tmp_path):
    log = tmp_path / "run_stdout.log"
    # real line from a healthy VASP 6.4.3 start; it used to read as an SCF failure
    log.write_text(" WARNING: random wavefunctions but no delay for mixing, default for NELMDL\n")
    assert vo.snapshot_run(str(tmp_path))["log_error_hints"] == []
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "unknown"
    log.write_text(   # real VASP 6.4.3 lines
        "|     The electronic self-consistency was not achieved in the given           |\n"
        "|     number of steps (NELM). The forces and other quantities evaluated       |\n")
    snap = vo.snapshot_run(str(tmp_path))
    assert any("NELM" in h for h in snap["log_error_hints"])
    assert snap["convergence_status"] == "failed"


def test_elastic_parallelization_rule_is_outside_the_phases_block():
    md = (Path(vo.__file__).parent / "vasp.md").read_text()
    single = md.split("<!-- phases -->")[0] + md.split("<!-- /phases -->")[1]
    assert "leave out NCORE and NPAR; KPAR is fine" in single
    assert "can stop, with symmetry on" in single
    assert "NCORE, NPAR and KPAR" not in md
