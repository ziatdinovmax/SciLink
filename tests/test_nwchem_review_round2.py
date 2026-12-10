"""#854 review round 2: which log is read (appended runs, a stale fixed-name file),
the read cap, the snapshot's field order, and the `all` extra."""
import lzma
import os
import time
import tomllib
from pathlib import Path

from scilink.agents.sim_agents import critics
from scilink.skills.molecular_qc.nwchem import nwchem_output as no

FIX = Path(__file__).resolve().parent / "fixtures" / "nwchem"
ROOT = Path(__file__).resolve().parents[1]


def _text(name):
    return lzma.decompress((FIX / f"{name}.log.xz").read_bytes()).decode()


def _age(path, seconds_ago):
    t = time.time() - seconds_ago
    os.utime(path, (t, t))


def test_an_appended_log_is_judged_by_its_last_run(tmp_path):
    """Maxim's probe: opt.nw then a newer freq.nw, both appended to job.out."""
    water = _text("real_water")
    (tmp_path / "opt.nw").write_text("start\n")
    (tmp_path / "freq.nw").write_text("restart\n")
    (tmp_path / "run_stdout.log").write_text("")
    (tmp_path / "run_returncode.txt").write_text("0")
    (tmp_path / "job.out").write_text(water.replace("job.nw", "opt.nw") + water.replace("job.nw", "freq.nw"))
    _age(tmp_path / "opt.nw", 600)
    snap = no.snapshot_run(str(tmp_path))
    assert snap["log_file"] == "job.out" and snap["convergence_status"] != "unknown", snap["headline"]


def test_a_stale_fixed_name_does_not_win_over_a_newer_output(tmp_path):
    """An old nwchem.out (a failed SCF) beside a fresh job.out (finished)."""
    (tmp_path / "job.nw").write_text("start\n")
    (tmp_path / "run_stdout.log").write_text("")
    (tmp_path / "run_returncode.txt").write_text("0")
    (tmp_path / "nwchem.out").write_text(_text("v731_scffail"))
    (tmp_path / "job.out").write_text(_text("real_water"))
    _age(tmp_path / "nwchem.out", 3600)
    snap = no.snapshot_run(str(tmp_path))
    assert snap["log_file"] == "job.out" and snap["convergence_status"] == "converged"
    assert "nwchem.out" in snap["log_note"]                   # the other output is still named


def test_the_run_log_still_comes_first(tmp_path):
    (tmp_path / "job.nw").write_text("start\n")
    (tmp_path / "run_stdout.log").write_text(_text("real_water"))
    (tmp_path / "late.out").write_text(_text("v731_scffail"))
    _age(tmp_path / "run_stdout.log", 3600)
    assert no.snapshot_run(str(tmp_path))["log_file"] == "run_stdout.log"


def test_the_default_cap_is_read_when_called(tmp_path, monkeypatch):
    t = _text("real_water")
    p = tmp_path / "run_stdout.log"
    p.write_text(t[:8000] + "filler line\n" * 60_000 + t[8000:])
    monkeypatch.setattr(no, "_HEAD", 20_000)
    monkeypatch.setattr(no, "_READ_CAP", 400_000)
    assert len(no._read_text(p)) < 410_000
    assert no.snapshot_run(str(tmp_path))["parse"].get("partial_read") is True


def test_the_thermochemistry_survives_a_cut_snapshot(tmp_path, monkeypatch):
    (tmp_path / "run_stdout.log").write_text(_text("real_water"))
    snap = no.snapshot_run(str(tmp_path))
    keys = list(snap["parse"])
    assert keys[-1] == "energies" and keys.index("thermo") < keys.index("energies")
    snap["parse"]["energies"] = snap["parse"]["energies"] * 40       # a deck with many levels
    monkeypatch.setattr(critics, "_SNAPSHOT_PROMPT_CHARS", len(critics.json.dumps(snap, indent=2)) // 2)
    assert "entropy_cal_mol_K" in critics._snapshot_json(snap)


def test_all_includes_the_qc_extra():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert "scilink[qc]" in extras["all"]


def test_equal_times_keep_the_fixed_name_order_and_fractions_count(tmp_path):
    (tmp_path / "job.nw").write_text("start\n")
    (tmp_path / "run_stdout.log").write_text("")
    (tmp_path / "nwchem.out").write_text(_text("real_water"))
    (tmp_path / "job.out").write_text(_text("v731_scffail"))
    t = time.time() - 100
    for name in ("nwchem.out", "job.out"):
        os.utime(tmp_path / name, (t, t))
    assert no.snapshot_run(str(tmp_path))["log_file"] == "nwchem.out"      # a tie: find_logs order
    os.utime(tmp_path / "job.out", (t + 0.5, t + 0.5))
    assert no.snapshot_run(str(tmp_path))["log_file"] == "job.out"          # half a second newer
