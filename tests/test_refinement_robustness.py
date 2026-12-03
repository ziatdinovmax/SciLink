"""The refinement loop on the failures a real campaign meets: two faults in one
deck, a timeout, large or crowded run folders, and a critic that does not answer.

Real LocalExecutor, scripted critics, no LLM.
"""
import json
import logging
import os
import sys
import time

import pytest

from scilink.agents.sim_agents import critics, refinement as rf
from scilink.executors import run_engine

posix = pytest.mark.skipif(sys.platform == "win32", reason="shell commands")


def V(verdict="needs_fixes", fixes=None, **kw):
    return {"verdict": verdict, "run_status": "succeeded", "suggested_fixes": fixes, **kw}


class Critic:
    """Answers in order (the last repeats); an exception instance is raised."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def assess(self, **kw):
        self.seen.append(dict(kw["input_files"]))
        r = self.replies[min(len(self.seen), len(self.replies)) - 1]
        if isinstance(r, BaseException):
            raise r
        return r


def go(tmp_path, critic, files=None, cmd="echo ran", policy=None, timeout=30, **ctx):
    ph = rf.Phase("p", files or {"A": "a1"}, cmd, str(tmp_path / "run"))
    ctx = rf.RefinementContext("goal", **ctx)
    res = rf.run_refinement([ph], rf.LocalExecutor(timeout=timeout), critic,
                            policy or rf.AutonomousPolicy(), ctx)
    return res, res["phases"][0]


# ── stall ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("policy", [rf.AutonomousPolicy, rf.AutopilotPolicy])
def test_two_faults_in_a_row_are_both_fixed(tmp_path, policy):
    c = Critic(V(fixes={"A": "a2"}), V(fixes={"A": "a3"}), V("good"))
    res, rec = go(tmp_path, c, policy=policy())
    assert (res["status"], rec["status"], rec["cycles"]) == ("success", "success", 3)


def test_a_worse_verdict_with_a_new_fix_continues(tmp_path):
    c = Critic(V("poor", {"A": "a2"}), V("needs_fixes", {"A": "a3"}), V("good"))
    assert go(tmp_path, c)[0]["status"] == "success"


@pytest.mark.parametrize("policy", [rf.AutonomousPolicy, rf.AutopilotPolicy])
def test_a_fix_back_to_an_earlier_deck_stops(tmp_path, policy):
    c = Critic(V(fixes={"A": "a2"}), V(fixes={"A": "a1  "}))      # a1 again, re-typed
    res, rec = go(tmp_path, c, policy=policy(), max_cycles=6)
    assert (rec["status"], rec["cycles"], len(c.seen)) == ("stopped", 2, 2)


def test_a_fix_equal_to_the_deck_just_run_stops_at_once(tmp_path):
    c = Critic(V(fixes={"A": "a1"}))
    assert go(tmp_path, c)[1]["cycles"] == 1


def test_the_same_file_beside_a_new_one_is_a_new_deck(tmp_path):
    c = Critic(V(fixes={"A": "a2"}), V(fixes={"A": "a2", "B": "b2"}), V("good"))
    assert go(tmp_path, c, files={"A": "a1", "B": "b1"})[0]["status"] == "success"


def test_new_fixes_are_bounded_by_the_budget(tmp_path):
    c = Critic(*[V(fixes={"A": f"a{i}"}) for i in range(2, 9)])
    res, rec = go(tmp_path, c, max_cycles=3)
    assert (rec["status"], rec["cycles"], len(c.seen)) == ("exhausted", 3, 3)


def test_each_phase_has_its_own_memory(tmp_path):
    c = Critic(V(fixes={"A": "x"}), V("good"), V(fixes={"A": "x"}), V("good"))
    phs = [rf.Phase(n, {"A": "a1"}, "echo ran", str(tmp_path / n)) for n in ("p", "q")]
    res = rf.run_refinement(phs, rf.LocalExecutor(), c, rf.AutonomousPolicy(),
                            rf.RefinementContext("g"))
    assert res["status"] == "success" and len(c.seen) == 4


def test_a_partial_fix_is_compared_with_the_whole_deck(tmp_path):
    # fix A, then a "fix" of A back to its first text: B unchanged throughout
    c = Critic(V(fixes={"A": "a2"}), V(fixes={"A": "a1"}))
    assert go(tmp_path, c, files={"A": "a1", "B": "b1"}, max_cycles=6)[1]["cycles"] == 2


# ── last cycle ───────────────────────────────────────────────────────────

def test_an_acceptable_last_verdict_is_success_even_with_a_fix_left(tmp_path):
    c = Critic(V(fixes={"A": "a2"}), V("poor", {"A": "a3"}), V("warning", {"A": "a4"}))
    res, rec = go(tmp_path, c, max_cycles=3)
    assert (res["status"], rec["status"], rec["cycles"]) == ("success", "success", 3)


def test_a_failed_engine_on_the_last_cycle_is_not_success(tmp_path):
    c = Critic(V("warning", {"A": "a2"}))
    res, rec = go(tmp_path, c, cmd="exit 3", max_cycles=1)
    assert (res["status"], rec["status"], rec["cycles"]) == ("failed", "exhausted", 1)


# ── the file set ─────────────────────────────────────────────────────────

def test_the_critic_keeps_seeing_every_file(tmp_path):
    c = Critic(V(fixes={"A": "a2"}), V(fixes={"B": "b2"}), V("good"))
    go(tmp_path, c, files={"A": "a1", "B": "b1"})
    assert c.seen == [{"A": "a1", "B": "b1"}, {"A": "a2", "B": "b1"}, {"A": "a2", "B": "b2"}]


@posix
def test_a_file_the_run_changed_in_place_is_not_rewritten(tmp_path):
    # a setup step assembles/edits B; a fix to A must not restore the generated B
    c = Critic(V(fixes={"A": "a2"}), V("good"))
    go(tmp_path, c, files={"A": "a1", "B": "generated"}, cmd="echo changed >> B")
    assert (tmp_path / "run" / "B").read_text().count("changed") == 2


# ── timeout ──────────────────────────────────────────────────────────────

@posix
def test_a_timeout_keeps_what_the_run_wrote(tmp_path):
    ex = rf.LocalExecutor(timeout=2)
    r = ex.run({}, "echo RESULT; echo W$((40+2)) 1>&2; sleep 30", str(tmp_path))
    assert r["status"] == "error" and "timed out" in r["error"]
    assert "RESULT" in (tmp_path / "run_stdout.log").read_text()
    err = (tmp_path / "run_stderr.log").read_text()
    assert "W42" in err and "Timed out after 2s" in err
    assert (tmp_path / "run_returncode.txt").read_text() == "timeout"


@posix
def test_a_timeout_is_bounded_when_an_orphan_holds_the_pipe(tmp_path):
    # the helper leaves the process group AND keeps stdout open
    orphan = ("import os,sys,time\nif os.fork()==0:\n os.setsid()\n"
              " if os.fork()==0:\n  time.sleep(25)\n os._exit(0)\n"
              "os.wait()\nprint('RESULT',flush=True)\ntime.sleep(30)\n")
    (tmp_path / "o.py").write_text(orphan)
    t = time.time()
    rf.LocalExecutor(timeout=2).run({}, f"{sys.executable} o.py", str(tmp_path))
    assert time.time() - t < 18
    assert "RESULT" in (tmp_path / "run_stdout.log").read_text()


@posix
def test_the_engine_timeout_carries_its_output():
    import subprocess
    with pytest.raises(subprocess.TimeoutExpired) as e:
        run_engine("echo hi; sleep 30", shell=True, capture_output=True, text=True, timeout=1)
    out = e.value.stdout
    assert "hi" in (out.decode() if isinstance(out, bytes) else out or "")
    with pytest.raises(subprocess.TimeoutExpired):       # strict decoding must not hide the timeout
        run_engine(r"printf '\366'; sleep 30", shell=True, capture_output=True, text=True, timeout=1)
    with pytest.raises(subprocess.TimeoutExpired):       # nothing captured
        run_engine("sleep 30", shell=True, timeout=1)


@posix
def test_output_that_is_not_utf8_does_not_cost_the_run(tmp_path):
    r = rf.LocalExecutor().run({}, r"printf 'Schr\366dinger OK'", str(tmp_path))
    assert r["status"] == "completed" and "OK" in (tmp_path / "run_stdout.log").read_text()


# ── snapshot: what the critic's prompt shows ─────────────────────────────

BUDGET = 12000


def prompt_view(d, skill="lammps"):
    """The snapshot section of the prompt RunCritic really sends."""
    c = run_critic(GOOD)
    c.assess(output_dir=str(d), research_goal="g", skill=skill,
             domain="periodic_dft" if skill == "vasp" else "molecular_dynamics",
             input_files={"in": "x"})
    return c.prompts[0].split("(parsed from the run directory) ===\n")[1].split("\n\n=== Current input files")[0]


def rows(view):
    """Distinct rows of numbers shown (a duplicated log adds no information)."""
    out = set()
    for ln in view.replace("\\n", "\n").split("\n"):
        tok = ln.strip().strip('",').split()
        try:
            [float(t) for t in tok]
        except ValueError:
            continue
        if len(tok) >= 4:
            out.add(tuple(tok))
    return len(out)


def base_view(d):
    """The snapshot as it was before this change (3d041a89)."""
    tails, files = {}, []
    for p in sorted(q for q in d.iterdir() if q.is_file())[:40]:
        files.append({"name": p.name, "size_bytes": p.stat().st_size})
        if p.stat().st_size <= 256_000 and b"\x00" not in p.read_bytes()[:8192]:
            tails[p.name] = "\n".join(p.read_text(errors="replace").splitlines()[-80:])
    return json.dumps({"snapshot_kind": "generic", "note": "n" * 190, "files": files,
                       "file_tails": tails}, indent=2)[:BUDGET]


BLOCK = "".join(f"{n:<8}| {i}.1234 | {i}.2345 | {i}.3456 | 0.0 | {i}.01\n" for i, n in enumerate(
    ["Pair", "Bond", "Kspace", "Neigh", "Comm", "Output", "Modify", "Other"])) + \
    "Loop time of 12.3 on 4 procs\n" + "Histogram: x y z\n" * 30 + "Total wall time: 0:00:12\n"


def lammps_run(d, cols=8, n=2000, block=True, end=""):
    d.mkdir(exist_ok=True)
    thermo = "".join(" ".join(f"{i * 1.0 + c / 7:14.6f}" for c in range(cols)) + "\n" for i in range(n))
    body = "Step Temp\n" + thermo + (BLOCK if block else "") + end
    (d / "log.lammps").write_text("run 1000\n" + body)
    (d / "run_stdout.log").write_text("LAMMPS\n" + body)
    (d / "run_stderr.log").write_text("")
    (d / "run_returncode.txt").write_text("0")
    (d / "in.lammps").write_text("units lj\nrun 1000\n")
    (d / "final.data").write_text("".join(f"{i} 1 0.0 {i}.5 2.5 3.5\n" for i in range(800)))
    (d / "system.data").write_text("".join(f"{i} 2 0.5 {i}.5 1.5 3.5\n" for i in range(300)))
    return d


@pytest.mark.parametrize("block", [True, False])
@pytest.mark.parametrize("cols", [4, 8, 16, 17])
def test_thermo_rows_are_never_fewer_than_before(tmp_path, cols, block):
    d = lammps_run(tmp_path / "r", cols, n=400, block=block)
    view = prompt_view(d)
    data = {tuple(ln.split()) for f in ("final.data", "system.data") for ln in (d / f).read_text().splitlines()}
    thermo = {tuple(ln.split()) for ln in (d / "log.lammps").read_text().splitlines()}

    def thermo_rows(v):
        return sum(tuple(ln.strip().strip('",').split()) in thermo - data and ln.split()[0][-1:].isdigit()
                   for ln in set(" ".join(x.split()) for x in v.replace("\\n", "\n").split("\n")) if ln.split())
    assert thermo_rows(view) >= thermo_rows(base_view(d)) and thermo_rows(view) >= 20
    assert thermo_rows(view) >= (34 if cols > 8 else 79 if cols > 4 else 80)
    if block:
        assert "Total wall time" in view


def test_a_394_kb_log_shows_rows_and_its_error(tmp_path):
    d = lammps_run(tmp_path / "r", 8, n=3400, block=False, end="ERROR: Lost atoms: original 4 current 3\n")
    assert (d / "log.lammps").stat().st_size > 390_000
    view = prompt_view(d)
    assert "Lost atoms" in view and rows(view) > 60


def test_crowded_folder_and_data_do_not_hide_the_logs(tmp_path):
    for i in range(80):
        (tmp_path / f"a_piece_{i:02d}.xyz").write_text("H 0.1 0.2 0.3\n" * 50)
    (tmp_path / "a_big.dump").write_text("1 1 0.5 0.5 0.5\n" * 40000)
    (tmp_path / "log.lammps").write_text("step\n" * 500 + "LAST LOG LINE\n")
    (tmp_path / "run_stdout.log").write_text("x\n" * 500 + "ERROR: at the end\n")
    (tmp_path / "run_stderr.log").write_text("stderr end\n")
    (tmp_path / "run_returncode.txt").write_text("1")
    view = prompt_view(tmp_path)
    for want in ("ERROR: at the end", "stderr end", "LAST LOG LINE", "run_returncode.txt"):
        assert want in view
    assert json.loads(view)["files_not_listed"] == 45


def test_a_log_sorted_after_hundreds_of_files_is_still_read(tmp_path):
    for i in range(300):
        (tmp_path / f"a{i:03d}.xyz").write_text("H 0 0 0\n")
    (tmp_path / "zz.log").write_text("LATE LOG\n")
    assert "LATE LOG" in prompt_view(tmp_path)


def test_the_newest_log_gets_its_share_first(tmp_path):
    for k, n in enumerate(["new.log", *[f"a_old{i}.log" for i in range(60)]]):
        (tmp_path / n).write_text("".join(f"{n} line {i} {'x' * 90}\n" for i in range(200)) + f"END {n}\n")
        os.utime(tmp_path / n, (2e9 - k, 2e9 - k))
    view = prompt_view(tmp_path)
    assert "END new.log" in view and len(view) <= BUDGET and json.loads(view)


def test_a_nul_in_the_captured_output_does_not_hide_it(tmp_path):
    (tmp_path / "run_stdout.log").write_bytes(b"first\x00\nERROR: real message\n")
    assert "real message" in prompt_view(tmp_path) and "real message" in prompt_view(tmp_path, "vasp")


def test_executor_logs_are_not_shown_twice(tmp_path):
    (tmp_path / "run_stdout.log").write_text("UNIQUE\n")
    assert prompt_view(tmp_path).count("UNIQUE") == 1


def test_a_parsers_surplus_is_cut_before_the_logs(tmp_path, monkeypatch):
    big = {"big": ["y" * 50] * 2000, "status": "ok", "note": 'q"\\' * 9000, "z_small": "KEEP ME",
           "executor_log_tails": {"run_stdout.log": "ERROR at the end"}}
    monkeypatch.setattr(critics, "_snapshot_run_outputs", lambda *a, **k: big)
    view = prompt_view(tmp_path)
    assert "ERROR at the end" in view and "KEEP ME" in view and len(view) <= BUDGET
    json.loads(view)


# ── critic replies ───────────────────────────────────────────────────────

def run_critic(*texts):
    c = critics.RunCritic.__new__(critics.RunCritic)
    c.logger, c.futurehouse_api_key, c.prompts = logging.getLogger("t"), None, []

    class M:
        def generate_content(self, prompt, generation_config=None):
            c.prompts.append(prompt)
            t = texts[min(len(c.prompts), len(texts)) - 1]
            if isinstance(t, Exception):
                raise t
            return type("R", (), {"text": t})()
    c.model = M()
    return c


GOOD = json.dumps({"verdict": "good", "run_status": "succeeded", "suggested_fixes": None})


@pytest.mark.parametrize("bad", ["not json", '[{"verdict": "good"}]', '"good"', "", '{"verdict": "good", "sug'])
def test_an_unusable_reply_is_asked_again_once(tmp_path, bad):
    c = run_critic(bad, GOOD)
    res, rec = go(tmp_path, c)
    assert res["status"] == "success" and len(c.prompts) == 2 and "previous reply" in c.prompts[1]


@pytest.mark.parametrize("bad", ["not json", '[{"verdict": "good"}]'])
def test_two_unusable_replies_are_unassessed_not_pass_not_deck_failure(tmp_path, bad):
    c = run_critic(bad)
    res, rec = go(tmp_path, c)
    assert (res["status"], rec["status"], len(c.prompts)) == ("unassessed", "unassessed", 2)
    assert rec["failure_class"] is None and "failure_class" not in res and res["unassessed"]
    assert res["history"][0]["verdict"] == "unassessed"


@pytest.mark.parametrize("reply", [RuntimeError("503"), ["good"], None])
def test_a_critic_that_fails_keeps_the_campaigns_history(tmp_path, reply):
    c = Critic(V("good"), reply)
    phs = [rf.Phase(n, {"A": "a1"}, "echo ran", str(tmp_path / n)) for n in ("p", "q")]
    res = rf.run_refinement(phs, rf.LocalExecutor(), c, rf.AutonomousPolicy(), rf.RefinementContext("g"))
    assert res["status"] == "unassessed"
    assert [p["status"] for p in res["phases"]] == ["success", "unassessed"]
    assert len(res["history"]) == 2


def test_a_crashed_run_without_a_verdict_still_names_the_crash(tmp_path):
    res, rec = go(tmp_path, Critic(RuntimeError("503")), cmd="exit 3")
    assert rec["status"] == "unassessed" and "code 3" in rec["engine_failure"]


def test_a_stop_is_not_swallowed(tmp_path):
    from scilink.ui.output_capture import AgentStoppedError
    with pytest.raises(AgentStoppedError):
        go(tmp_path, Critic(AgentStoppedError("stop")))


def test_fan_out_and_combine_report_unassessed(tmp_path):
    def members(n):
        return [rf.Phase(f"m{i}", {"A": "a"}, "echo", str(tmp_path / f"m{i}")) for i in range(n)]
    c = Critic(V("good"), RuntimeError("x"))
    res = rf.run_campaign([rf.Stage("s", members(2), parallel=True)], rf.LocalExecutor(), c,
                          rf.AutonomousPolicy(), rf.RefinementContext("g"))
    assert res["status"] == "unassessed" and [p["status"] for p in res["phases"]] == ["success", "unassessed"]
    c = Critic(V("poor"), RuntimeError("x"))                 # a real failure is still a failure
    res = rf.run_campaign([rf.Stage("s", members(2), parallel=True)], rf.LocalExecutor(), c,
                          rf.AutonomousPolicy(), rf.RefinementContext("g"))
    assert res["status"] == "failed"
    res = rf.run_campaign([rf.Stage("c", members(1), kind="combine")], rf.LocalExecutor(),
                          Critic(RuntimeError("x")), rf.AutonomousPolicy(), rf.RefinementContext("g"))
    assert res["status"] == "unassessed"


@pytest.mark.parametrize("reply", [{"foo": 1}, {"verdict": None}, {"verdict": ["good"]}, {"verdict": "great"},
                                   {"status": "error", "error": "no output_dir"}])
def test_a_reply_without_one_of_the_known_verdicts_is_unassessed(tmp_path, reply):
    res, rec = go(tmp_path, Critic(reply))
    assert res["status"] == "unassessed" and rec["failure_class"] is None


# ── acceptable verdicts keep their rule ──────────────────────────────────

def test_an_acceptable_verdict_that_does_not_improve_stops_as_success(tmp_path):
    c = Critic(V("warning", {"A": "a2"}), V("warning", {"A": "a3"}), V("poor", {"A": "a4"}))
    res, rec = go(tmp_path, c, max_cycles=5)
    assert (res["status"], rec["cycles"]) == ("success", 2)


def test_an_improving_verdict_is_polished_once_more(tmp_path):
    c = Critic(V("poor", {"A": "a2"}), V("warning", {"A": "a3"}), V("good"))
    res, rec = go(tmp_path, c, max_cycles=5)
    assert (res["status"], rec["cycles"], rec["verdict"]) == ("success", 3, "good")


@pytest.mark.parametrize("change", ["\na1", "a1\n", "a1\n\n"])
def test_blank_lines_and_the_final_newline_are_a_change(tmp_path, change):
    assert go(tmp_path, Critic(V(fixes={"A": change}), V("good")))[0]["status"] == "success"


# ── what the run left on disk ────────────────────────────────────────────

@posix
def test_the_critic_sees_files_as_the_run_left_them(tmp_path):
    c = Critic(V(fixes={"A": "a2"}), V("good"))
    go(tmp_path, c, files={"A": "a1", "B": "b1"}, cmd="echo setup > B")
    assert c.seen[0] == {"A": "a1", "B": "setup\n"} and c.seen[1]["A"] == "a2"
    assert (tmp_path / "run" / "B").read_text() == "setup\n"


def test_an_older_local_copy_is_not_shown_for_the_submitted_file(tmp_path):
    # a cluster run writes remotely; the local folder still holds the old deck
    d = tmp_path / "run"
    d.mkdir()
    (d / "A").write_text("OLD LOCAL COPY")

    class Remote(rf.Executor):
        def run(self, input_files, run_command, run_dir):
            return {"status": "completed", "returncode": 0, "output_dir": run_dir}
    c = Critic(V("good"))
    rf.run_refinement([rf.Phase("p", {"A": "submitted"}, "x", str(d))], Remote(), c,
                      rf.AutonomousPolicy(), rf.RefinementContext("g"))
    assert c.seen == [{"A": "submitted"}]


@posix
def test_binary_and_huge_inputs_are_not_re_read(tmp_path):
    c = Critic(V("good"))
    go(tmp_path, c, files={"A": "a1", "B": "b1"},
       cmd=r"printf 'x\000y' > A; head -c 300000 /dev/zero | tr '\0' z > B")
    assert c.seen == [{"A": "a1", "B": "b1"}]


@posix
def test_a_binary_file_made_in_place_survives_the_next_fix(tmp_path):
    c = Critic(V(fixes={"A": "a2"}), V("good"))
    go(tmp_path, c, files={"A": "a1", "B": "b1"}, cmd=r"[ -e made ] || { touch made; printf 'x\000y' > B; }")
    assert (tmp_path / "run" / "B").read_bytes() == b"x\x00y"


@posix
def test_the_allowed_repeat_is_per_phase(tmp_path):
    cmd = "if [ -e ok ]; then echo fine; else touch ok; exit 1; fi"
    c = Critic(V(fixes={"A": "a1"}), V("good"), V(fixes={"A": "a1"}), V("good"))
    phs = [rf.Phase(n, {"A": "a1"}, cmd, str(tmp_path / n)) for n in ("p", "q")]
    assert rf.run_refinement(phs, rf.LocalExecutor(), c, rf.AutonomousPolicy(),
                             rf.RefinementContext("g"))["status"] == "success"


@posix
def test_kept_timeout_output_is_bounded(tmp_path):
    rf.LocalExecutor(timeout=4).run({}, "head -c 3000000 /dev/zero | tr '\\0' z; echo END; sleep 30", str(tmp_path))
    text = (tmp_path / "run_stdout.log").read_text()
    assert len(text) == 1_000_000 and text.endswith("END\n")


# ── other critics ────────────────────────────────────────────────────────

def _other(cls, text):
    c = cls.__new__(cls)
    c.logger, c.futurehouse_api_key = logging.getLogger("t"), None
    c.model = type("M", (), {"generate_content": lambda self, p, generation_config=None: type("R", (), {"text": text})()})()
    return c


@pytest.mark.parametrize("text", ["not json", "[]", "{}", '{"verdict": ["good"]}'])
def test_a_malformed_reply_is_not_a_pass(text):
    r = _other(critics.ReferencePropertyCritic, text).assess(
        [{"component": "water", "property": "density", "status": "measured", "value": 0.9, "units": "g/cm3"}])
    assert r["verdict"] not in ("good", "poor")
    t = _other(critics.TrendCritic, text)
    r = t.assess([{"point": 300, "value": 1.0}, {"point": 350, "value": 2.0}], "D", "T")
    assert r["verdict"] not in ("good", "poor") and r["consistent"] is None


# ── trimming ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("skill", ["lammps", "vasp", "nwchem", "orca"])
@pytest.mark.parametrize("ch", ["é", "█", "😀", '"', "\\", "\t", "\x1b", "a"])
def test_any_text_keeps_its_end_in_a_valid_prompt(tmp_path, skill, ch):
    for n in ("run_stdout.log", "run_stderr.log", "other.log"):
        (tmp_path / n).write_text((ch * 90 + "\n") * 400 + f"END OF {n}\n")
    d = {"vasp": "periodic_dft", "lammps": "molecular_dynamics"}.get(skill, "molecular_qc")
    c = run_critic(GOOD)
    c.assess(output_dir=str(tmp_path), research_goal="g", skill=skill, domain=d, input_files={"in": "x"})
    view = c.prompts[0].split("(parsed from the run directory) ===\n")[1].split("\n\n=== Current input files")[0]
    assert len(view) <= BUDGET
    snap = json.loads(view)
    tails = snap.get("file_tails") or snap["executor_log_tails"]
    for n in ("run_stdout.log", "run_stderr.log"):
        assert tails[n].rstrip().endswith(f"END OF {n}") and len(tails[n]) > 150


def test_binaries_are_skipped_and_text_is_read_newest_first(tmp_path):
    (tmp_path / "c.bin").write_bytes(b"BINARYTEXT\n" * 50000 + b"\x00\x00")
    for k, n in enumerate(("z_new.txt", "a_old.txt")):
        (tmp_path / n).write_text(f"says {n}\n")
        os.utime(tmp_path / n, (2e9 - k, 2e9 - k))
    view = prompt_view(tmp_path)
    assert "BINARYTEXT" not in view
    assert list(json.loads(view)["file_tails"]) == ["z_new.txt", "a_old.txt"]


def test_the_log_is_the_main_text_when_stdout_is_only_the_launcher(tmp_path):
    d = lammps_run(tmp_path / "r", 8, n=400, block=False)
    (d / "run_stdout.log").write_text("srun: job started\n")
    view = prompt_view(d)
    log = [" ".join(ln.split()) for ln in (d / "log.lammps").read_text().splitlines()]
    assert "job started" in view and sum(ln in view for ln in log[-70:]) == 70


def test_a_long_listing_does_not_overflow_the_prompt(tmp_path):
    for i in range(60):
        (tmp_path / f"piece_with_a_rather_long_name_{i:02d}.xyz").write_text("H 0 0 0\n" * 90)
    for n in ("run_stdout.log", "run_stderr.log", "x.log"):
        (tmp_path / n).write_text("".join(f"line {i} {'y' * 60}\n" for i in range(400)) + f"END {n}\n")
    snap = json.loads(prompt_view(tmp_path))
    assert isinstance(snap["files"], list) and len(snap["files"]) == 40
    assert all(snap["file_tails"][n].endswith(f"END {n}") for n in ("run_stdout.log", "run_stderr.log"))


@posix
def test_returning_the_file_as_shown_is_a_repeat(tmp_path):
    c = Critic(V(fixes={"A": "a1 x\n"}))            # what the run left, unchanged by the "fix"
    assert go(tmp_path, c, cmd="printf 'a1 x\\n' > A", max_cycles=6)[1]["cycles"] == 1


# ── verdicts and fixes ───────────────────────────────────────────────────

@pytest.mark.parametrize("text", [" Good ", "WARNING", "good\n"])
def test_verdict_spelling_is_tolerated(tmp_path, text):
    assert go(tmp_path, Critic(V(text)))[0]["status"] == "success"
    c = run_critic(json.dumps({"verdict": text}))
    assert go(tmp_path / "b", c)[0]["status"] == "success" and len(c.prompts) == 1


@pytest.mark.parametrize("bad", ['{"verdict": "great"}', '{"foo": 1}', '{"verdict": ["good"]}'])
def test_an_unknown_verdict_is_asked_again_once(tmp_path, bad):
    c = run_critic(bad, GOOD)
    assert go(tmp_path, c)[0]["status"] == "success" and len(c.prompts) == 2
    c = run_critic(bad)
    assert go(tmp_path / "b", c)[0]["status"] == "unassessed" and len(c.prompts) == 2


def test_a_structure_cause_keeps_its_routing_without_a_verdict(tmp_path):
    res, _ = go(tmp_path, Critic({"verdict": "bad", "failure_class": "structure"}))
    assert (res["status"], res["failure_class"]) == ("unassessed", "structure")
    c = run_critic('{"verdict": "bad", "failure_class": "structure"}')
    assert go(tmp_path / "b", c)[0]["failure_class"] == "structure"
    assert "failure_class" not in go(tmp_path / "c", Critic({"verdict": "bad", "failure_class": "deck"}))[0]


def test_an_unassessed_run_proposes_nothing(tmp_path):
    ctx = rf.RefinementContext("g")
    v = rf._assess(Critic({"verdict": "unassessed", "suggested_fixes": {"A": "x"}, "failure_class": "deck",
                           "run_status": "failed"}), "p", output_dir=str(tmp_path), input_files={})
    assert (v["suggested_fixes"], v["failure_class"], v["run_status"]) == (None, None, None)


def test_paths_into_the_run_folder_become_plain_names(tmp_path):
    run = tmp_path / "run"
    c = Critic(V(fixes={"./A": "a2", str(run / "B"): "b2"}), V("good"))
    assert go(tmp_path, c, files={"A": "a1", "B": "b1"})[0]["status"] == "success"
    assert ((run / "A").read_text(), (run / "B").read_text()) == ("a2", "b2")


@pytest.mark.parametrize("name,text", [("../x", "t"), ("/abs", "t"), ("sub/x", "t"), ("sub\\x", "t"), ("", "t"),
                                       (".", "t"), ("..", "t"), ("a\x00b", "t"), ("./B", "t"), ("C", None),
                                       ("C", {"x": 1}), ("C", "\udc80"), (3, "t")])
def test_one_unusable_entry_rejects_the_whole_fix(tmp_path, name, text, caplog):
    with caplog.at_level(logging.WARNING):
        res, rec = go(tmp_path, Critic(V(fixes={"B": "b2", name: text})), files={"A": "a1", "B": "b1"})
    assert rec["status"] == "stopped" and rec["cycles"] == 1 and "dropped" in caplog.text
    assert (tmp_path / "run" / "B").read_text() == "b1" and not (tmp_path / "x").exists()


def test_run_critic_itself_returns_only_usable_fixes(tmp_path):
    def fixes(f):
        c = run_critic(json.dumps({"verdict": "needs_fixes", "suggested_fixes": f}))
        return c.assess(output_dir=str(tmp_path), research_goal="g", input_files={"A": "a"})["suggested_fixes"]
    assert fixes({"./A": "run 1"}) == {"A": "run 1"}
    assert fixes({"A": "run 1", "../x": "run 1"}) is None and fixes(["A"]) is None


@posix
def test_one_repeat_after_a_crash_none_after_a_timeout(tmp_path):
    cmd = "if [ -e ok ]; then echo fine; else touch ok; exit 1; fi"
    res, rec = go(tmp_path, Critic(V(fixes={"A": "a1"}), V("good")), cmd=cmd)
    assert (res["status"], rec["cycles"]) == ("success", 2)
    assert go(tmp_path / "b", Critic(V(fixes={"A": "a1"})), cmd="exit 1", max_cycles=6)[1]["cycles"] == 2
    assert go(tmp_path / "c", Critic(V(fixes={"A": "a1"})), cmd="sleep 9", timeout=1, max_cycles=6)[1]["cycles"] == 1


@posix
def test_a_repeat_is_seen_although_the_run_edits_its_inputs(tmp_path):
    c = Critic(V(fixes={"A": "a2"}), V(fixes={"A": "a1"}))
    rec = go(tmp_path, c, files={"A": "a1", "B": "b"}, cmd="date +%s%N >> B", max_cycles=6)[1]
    assert rec["cycles"] == 2


@posix
def test_only_files_still_on_disk_are_called_current(tmp_path):
    c = run_critic(GOOD)
    go(tmp_path, c, files={"A": "run 1", "B": "run 2"}, cmd="rm B; echo x >> A")
    line = [ln for ln in c.prompts[0].splitlines() if "as submitted, no longer on disk" in ln]
    assert len(line) == 1 and "B" in line[0].split(":")[1] and "A" not in line[0].split(":")[1]
    c = run_critic(GOOD)
    go(tmp_path / "b", c)
    assert "no longer on disk" not in c.prompts[0]


def test_the_workflow_warns_about_an_unassessed_run(tmp_path, monkeypatch):
    import scilink.agents.sim_agents.simulation_pipeline as sp

    def gen(**kw):
        return {"status": "success", "input_files": {"run.lammps": "run 1\n"}, "entry_file": "run.lammps"}
    monkeypatch.setattr(sp, "_generate_inputs", gen)
    monkeypatch.setattr(critics, "RunCritic", lambda **kw: Critic(RuntimeError("503")))
    (tmp_path / "s.data").write_text("x")
    r = sp.run_complete_workflow("goal", scale="periodic_dft", software="vasp", structure_file=str(tmp_path / "s.data"),
                                 output_dir=str(tmp_path / "out"), api_key="fake", validate=False,
                                 executor=rf.LocalExecutor(timeout=30), run_command="true")
    assert r["final_status"] == "refinement_unassessed"
    assert any("no usable verdict" in w and "503" in w for w in r["warnings"])
