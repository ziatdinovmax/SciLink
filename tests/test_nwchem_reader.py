"""NWChem output reader, skill deck rules and geometry check, on REAL outputs.

Fixtures: 7 completed SciLink runs (NWChem 7.2.3) and local 7.3.1 runs, hostnames
and paths scrubbed, per-orbital listings removed.
"""
import lzma
import os
import re
import time
from pathlib import Path

import pytest

from scilink.agents.sim_agents import critics
from scilink.skills.molecular_qc.nwchem import nwchem_output as no
from scilink.skills.molecular_qc.nwchem.nwchem_convergence import read_convergence_observable
from scilink.skills.molecular_qc.nwchem.nwchem_geometry import check_geometry_consistency

FIX = Path(__file__).resolve().parent / "fixtures" / "nwchem"
EV = 27.211386245988


def _text(name):
    return lzma.decompress((FIX / f"{name}.log.xz").read_bytes()).decode()


def _snap(tmp_path, name, as_name="run_stdout.log"):
    (tmp_path / as_name).write_text(_text(name))
    return no.snapshot_run(str(tmp_path))


def _levels(snap):
    return {(e["method"].split()[0], e["basis"]): e for e in snap["parse"]["energies"]}


# last SVP and last single-point energy as printed in each log
@pytest.mark.parametrize("name,last,basis,imag", [
    ("real_co2", -188.671600296584, "def2-tzvp", 0),
    ("real_methane", -40.537874155930, "def2-tzvp", 0),
    ("real_water", -76.463535179751, "def2-tzvp", 0),
    ("real_ferrocene", -1651.018273736572, "def2-tzvp", 0),
    ("real_glycine_zwitter", -284.591111392685, "def2-tzvpd", 1),
    ("real_ammonium", -57.057797277130, "def2-tzvp", 0),
    ("real_ethanol", -155.113943394942, "def2-tzvp", 0),
])
def test_completed_scilink_runs_are_read(tmp_path, name, last, basis, imag):
    s = _snap(tmp_path, name)
    assert s["convergence_status"] == "converged" and s["converged"] is True
    assert s["parse"]["last_energy"]["energy_hartree"] == pytest.approx(last, abs=1e-9)
    assert s["parse"]["last_energy"]["basis"] == basis
    assert s["scf_energy"] == pytest.approx(last * EV)
    assert s["imaginary_freqs"] == imag
    assert {e["basis"] for e in s["parse"]["energies"]} == {"def2-svp", basis}
    assert s["free_energy"] < s["parse"]["enthalpy_hartree"] < 0
    assert s["log_error_hints"] == []


def test_imaginary_mode_is_visible_and_neutral(tmp_path):
    s = _snap(tmp_path, "real_glycine_zwitter")
    assert s["parse"]["imaginary_freqs_cm1"] == [-190.91]
    assert "-191 cm-1" in s["headline"] and "transition state" in s["headline"]
    assert "minimum" in s["headline"] and s["convergence_status"] == "converged"


def test_small_real_mode_is_not_dropped(tmp_path):
    s = _snap(tmp_path, "real_ferrocene")
    assert s["parse"]["lowest_real_freqs_cm1"][0] == pytest.approx(20.49)


def test_planar_ammonia_and_saddle_search(tmp_path):
    s = _snap(tmp_path, "v731_imag")
    assert s["imaginary_freqs"] == 1 and s["parse"]["imaginary_freqs_cm1"] == [-829.74]
    (tmp_path / "ts").mkdir()
    s = _snap(tmp_path / "ts", "v731_saddle")          # freq, saddle, freq: the LAST table
    assert s["parse"]["imaginary_freqs_cm1"] == [-1121.79]
    assert s["convergence_status"] == "converged" and s["converged"] is True


def test_numerical_hessian_displacements_are_not_the_energy(tmp_path):
    s = _snap(tmp_path, "v731_numfreq")
    assert s["parse"]["last_energy"]["energy_hartree"] == pytest.approx(-76.359866773621)
    assert s["parse"]["enthalpy_hartree"] == pytest.approx(-76.359866773621 + 0.024961, abs=1e-6)


def test_thermochemistry_uses_the_frequency_level(tmp_path):
    s = _snap(tmp_path, "real_water")
    t = s["parse"]["thermo"]
    svp = _levels(s)[("B3LYP", "def2-svp")]["energy_hartree"]
    assert s["parse"]["enthalpy_hartree"] == pytest.approx(svp + t["enthalpy_correction_hartree"], abs=1e-6)
    assert s["free_energy"] == pytest.approx(
        s["parse"]["enthalpy_hartree"] - t["temperature_K"] * t["entropy_cal_mol_K"] / 1000 / 627.509474)


@pytest.mark.parametrize("name,hint", [
    ("v731_scffail", "calculation failed to converge"),
    ("v731_hffail", "calculation failed to converge"),
    ("v731_optfail", "failed to converge in maximum number of steps"),
    ("v731_optok_spfail", "calculation failed to converge"),
    ("v731_ccfail", "ccsd_energy_loc"),
])
def test_unconverged_runs_are_not_converged(tmp_path, name, hint):
    s = _snap(tmp_path, name)
    assert s["convergence_status"] == "not_converged"
    assert any(h.startswith(hint) for h in s["log_error_hints"])
    assert s["scf_energy"] is not None                  # an energy WAS printed


def test_a_converged_optimization_does_not_hide_a_failed_single_point(tmp_path):
    s = _snap(tmp_path, "v731_optok_spfail")
    assert s["converged"] is True and "SCF did NOT converge" in s["headline"]
    lv = _levels(s)
    assert lv[("B3LYP", "def2-svp")]["scf_converged"] and not lv[("B3LYP", "def2-tzvp")]["scf_converged"]


def test_geometry_failure_is_not_called_an_scf_failure(tmp_path):
    s = _snap(tmp_path, "v731_optfail")
    assert s["headline"].startswith("Optimization did NOT converge")
    assert not any("SCF did not" in h for h in s["log_error_hints"])


def test_input_error_quotes_nwchem(tmp_path):
    s = _snap(tmp_path, "v731_badinput")
    assert s["convergence_status"] == "failed"
    assert "unknown directive" in s["headline"] and "xcc b3lyp" in s["headline"]


def test_cut_short_output_is_not_converged(tmp_path):
    t = _text("real_water")
    (tmp_path / "run_stdout.log").write_text(t[:t.index("Optimization converged")])
    s = no.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "unknown" and s["converged"] is False
    (tmp_path / "run_stdout.log").write_text(t[:t.rindex("Total DFT energy") + 60])
    assert no.snapshot_run(str(tmp_path))["convergence_status"] == "unknown"


def test_a_later_good_optimization_outranks_an_earlier_failure(tmp_path):
    (tmp_path / "run_stdout.log").write_text(
        _text("v731_optfail").replace("dft optimize failed", "x") + _text("real_water"))
    s = no.snapshot_run(str(tmp_path))
    assert s["parse"]["optimization"] == "converged"


def test_ccsdt_spin_is_the_reference_spin(tmp_path):
    s = _snap(tmp_path, "v731_ch2")                    # scf rohf; nopen 2
    e = _levels(s)[("CCSD(T)", "def2-svp")]
    assert e["energy_hartree"] == pytest.approx(-39.017700314332) and e["spin_multiplicity"] == "triplet"
    assert s["parse"]["last_energy"]["method"] == "CCSD(T)"
    (tmp_path / "o").mkdir()
    e = _levels(_snap(tmp_path / "o", "v731_ch2old"))[("CCSD(T)", "def2-svp")]   # mult in dft only
    assert e["spin_multiplicity"] == "singlet" and e["energy_hartree"] > -38.98


def test_cosmo_removed_with_start_is_gas_phase_and_restart_is_not(tmp_path):
    for d in "abr":
        (tmp_path / d).mkdir()
    a = _snap(tmp_path / "a", "v731_cosmo_a")["parse"]["last_energy"]
    b = _snap(tmp_path / "b", "v731_cosmo_b")["parse"]["last_energy"]
    r = _snap(tmp_path / "r", "v731_cosmo_restart")["parse"]["last_energy"]
    assert a["solvated"] and not b.get("solvated") and r["solvated"]
    assert b["energy_hartree"] == pytest.approx(-76.359655, abs=1e-5)
    assert r["energy_hartree"] == pytest.approx(a["energy_hartree"], abs=1e-8)


def test_smd_counts_as_solvated(tmp_path):
    assert _snap(tmp_path, "v731_skel_smd")["parse"]["last_energy"]["solvated"]


def test_charges_are_kept_apart(tmp_path):
    t = _text("v731_cosmo_b")
    (tmp_path / "run_stdout.log").write_text(
        t + t.replace("Charge           :     0", "Charge           :     1").replace(no._BANNER, "x")
        .replace('Geometry "', "Geom "))
    assert [e["charge"] for e in no.snapshot_run(str(tmp_path))["parse"]["energies"]] == [0.0, 1.0]


def test_no_cclib_needed(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "cclib", None)
    assert _snap(tmp_path, "real_co2")["convergence_status"] == "converged"


def test_snapshot_stays_small(tmp_path):
    import json
    _snap(tmp_path, "real_ferrocene")
    snap = critics._snapshot_run_outputs(str(tmp_path), "nwchem")
    assert len(json.dumps(snap)) < 9000


# ── which file is read ─────────────────────────────────────────────

def test_redirected_output_is_read_when_stdout_is_empty(tmp_path):
    (tmp_path / "job.nw").write_text("start w\n")
    (tmp_path / "run_stdout.log").write_text("")
    s = _snap(tmp_path, "real_water", "job.out")
    assert s["log_file"] == "job.out" and "run_stdout.log" in s["log_note"]
    assert s["convergence_status"] == "converged"
    assert read_convergence_observable(str(tmp_path), "total_energy") == pytest.approx(-76.463535179751 * EV)


def test_stdout_with_launcher_text_only_is_passed_over(tmp_path):
    (tmp_path / "run_stdout.log").write_text("Loading module gcc\n")
    assert _snap(tmp_path, "real_water", "job.out")["log_file"] == "job.out"


def test_stdout_wins_over_another_output(tmp_path):
    (tmp_path / "other.out").write_text(_text("real_co2"))
    s = _snap(tmp_path, "real_water")
    assert s["log_file"] == "run_stdout.log" and s["log_note"] == "other NWChem outputs here: other.out: finished"


def _executor_dir(tmp_path, text, marker, deck="job.nw", age=600, name="job.out"):
    (tmp_path / name).write_text(text)
    old = time.time() - age
    os.utime(tmp_path / name, (old, old))
    (tmp_path / deck).write_text("start w\n")
    (tmp_path / marker).write_text("")


@pytest.mark.parametrize("marker", ["run_stdout.log", "run_stderr.log", "run_returncode.txt"])
@pytest.mark.parametrize("name", ["job.out", "nwchem.out", "stdout"])
def test_an_output_older_than_its_deck_is_read_but_not_trusted(tmp_path, marker, name):
    _executor_dir(tmp_path, _text("real_water"), marker, name=name)
    s = no.snapshot_run(str(tmp_path))
    assert s["log_file"] == name and s["convergence_status"] == "unknown"
    assert "older than its deck" in s["log_note"] and "Cannot tell" in s["headline"]
    assert s["scf_energy"] is not None                      # the values are still shown
    assert read_convergence_observable(str(tmp_path), "total_energy") is None


def test_a_fresh_redirected_output_is_trusted(tmp_path):
    (tmp_path / "job.nw").write_text("start w\n")
    (tmp_path / "run_stdout.log").write_text("")
    s = _snap(tmp_path, "real_water", "job.out")
    assert s["convergence_status"] == "converged"


def test_an_earlier_steps_output_is_not_trusted_for_the_next(tmp_path):
    (tmp_path / "job.nw").write_text("start w\n")
    (tmp_path / "job.out").write_text(_text("real_water"))      # input = job.nw
    t = time.time() - 300
    os.utime(tmp_path / "job.nw", (t - 5, t - 5))
    os.utime(tmp_path / "job.out", (t, t))
    (tmp_path / "freq.nw").write_text("restart w\n")
    (tmp_path / "run_stderr.log").write_text("launch failed\n")
    s = no.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "unknown" and "a deck in the folder is newer" in s["log_note"]


def test_the_runs_own_stdout_is_never_doubted(tmp_path):
    (tmp_path / "run_stdout.log").write_text(_text("real_water"))
    t = time.time() - 600
    os.utime(tmp_path / "run_stdout.log", (t, t))           # cluster download order
    (tmp_path / "job.nw").write_text("start w\n")
    assert no.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


def test_a_users_folder_is_not_doubted(tmp_path):
    (tmp_path / "job.out").write_text(_text("real_water"))
    t = time.time() - 600
    os.utime(tmp_path / "job.out", (t, t))
    (tmp_path / "job.nw").write_text("start w\n")
    assert no.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


def test_other_outputs_are_named_with_how_they_ended(tmp_path):
    (tmp_path / "opt.out").write_text(_text("v731_optfail"))
    s = _snap(tmp_path, "real_water")
    assert "opt.out: failed" in s["log_note"] and s["convergence_status"] == "converged"


def test_a_module_named_nwchem_is_launcher_text(tmp_path):
    (tmp_path / "run_stdout.log").write_text("Loading NWChem/7.2.3\n")
    assert _snap(tmp_path, "real_water", "job.out")["log_file"] == "job.out"


# ── several runs in one log ────────────────────────────────────────

def test_only_the_last_run_in_an_appended_log_counts(tmp_path):
    good, bad = _text("real_water"), _text("v731_scffail")
    (tmp_path / "run_stdout.log").write_text(good + bad)
    s = no.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "not_converged" and s["converged"] is None
    assert s["parse"]["earlier_runs_in_log"] == 1 and s["imaginary_freqs"] is None
    assert [e["basis"] for e in s["parse"]["energies"]] == ["def2-svp"]
    (tmp_path / "run_stdout.log").write_text(_text("v731_badinput") + bad + good)
    s = no.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "converged" and s["log_error_hints"] == []
    assert "error" not in s["parse"] and s["parse"]["earlier_runs_in_log"] == 2


def test_a_new_run_cut_short_is_not_finished_by_the_old_one(tmp_path):
    t = _text("real_water")
    (tmp_path / "run_stdout.log").write_text(t + t[:t.index("Optimization converged")])
    assert no.snapshot_run(str(tmp_path))["convergence_status"] == "unknown"
    assert no.snapshot_run(str(tmp_path))["parse"]["finished"] is False


def test_the_sweep_reads_the_last_run(tmp_path):
    (tmp_path / "run_stdout.log").write_text(_text("v731_ch2") + _text("real_water"))
    assert read_convergence_observable(str(tmp_path), "total_energy") == pytest.approx(-76.463535179751 * EV)


# ── levels ─────────────────────────────────────────────────────────

def test_cosmo_optimization_is_one_solvated_level(tmp_path):
    for n, e in (("v731_b4opt", -76.370502415893), ("v731_hfcosmoopt", -75.974403901807)):
        (tmp_path / n).mkdir()
        s = _snap(tmp_path / n, n)
        (lv,) = s["parse"]["energies"]
        assert lv["solvated"] and lv["energy_hartree"] == pytest.approx(e) and lv["n_values"] > 2
        assert s["parse"]["last_energy"] is lv


def test_gas_then_cosmo_and_two_solvents_keep_every_energy(tmp_path):
    for d in "ab":
        (tmp_path / d).mkdir()
    e = _snap(tmp_path / "a", "v731_b4two")["parse"]["energies"]
    assert [x.get("solvent") for x in e] == [None, "dielectric 78.4"]
    assert e[0]["energy_hartree"] == pytest.approx(-76.359655017856)
    e = _snap(tmp_path / "b", "v731_b4twosolv")["parse"]["energies"]
    assert [x["solvent"] for x in e] == ["dielectric 78.4", "dielectric 35.688"]


def test_smd_is_named(tmp_path):
    assert _snap(tmp_path, "v731_skel_smd")["parse"]["last_energy"]["solvent"] == "dielectric 78.4 SMD"


def test_two_molecules_in_one_deck_are_kept_apart(tmp_path):
    e = _snap(tmp_path, "v731_hcnhnc")["parse"]["energies"]
    assert [round(x["energy_hartree"], 6) for x in e] == [-93.354516, -93.333003]
    assert {x["formula"] for x in e} == {"CHN"}


def test_dispersion_is_part_of_the_level(tmp_path):
    for d in "ab":
        (tmp_path / d).mkdir()
    e = _snap(tmp_path / "a", "v731_disp")["parse"]["energies"]
    assert [bool(x.get("dispersion")) for x in e] == [False, True]
    (lv,) = _snap(tmp_path / "b", "v731_dispopt")["parse"]["energies"]
    assert lv["dispersion"]


def test_hf_spin_and_wavefunction(tmp_path):
    e = _snap(tmp_path, "v731_hfspin")["parse"]["energies"]
    assert [(x["wavefunction"], x["spin_multiplicity"]) for x in e] == [("RHF", 1), ("UHF", 3), ("ROHF", 3)]


@pytest.mark.parametrize("name,method,val", [
    ("v731_m_mbpt4", "MBPT(4)", -76.182644536534), ("v731_m_ccd", "CCD", -76.178943577706)])
def test_other_correlated_totals_are_the_last_energy(tmp_path, name, method, val):
    last = _snap(tmp_path, name)["parse"]["last_energy"]
    assert last["method"] == method and last["energy_hartree"] == pytest.approx(val)


def test_unconverged_ccsd_total_is_flagged(tmp_path):
    s = _snap(tmp_path, "v731_ccsd_nc")
    e = _levels(s)[("CCSD", "def2-svp")]
    assert e["converged"] is False and s["convergence_status"] == "not_converged"
    assert "SCS-CCSD" not in {x["method"] for x in s["parse"]["energies"]}
    assert "converged" not in _levels(s)[("MP2", "def2-svp")]


# ── numerical Hessians with correlated methods ─────────────────────

@pytest.mark.parametrize("name,method,ref,corr", [
    ("v731_b5mp2", "MP2", -76.170908046486, 0.025541), ("v731_b5tce", "CCSD", -76.179758299804, 0.025722)])
def test_correlated_numerical_frequencies(tmp_path, name, method, ref, corr):
    s = _snap(tmp_path, name)
    assert s["parse"]["last_energy"]["method"] == method
    assert s["parse"]["last_energy"]["energy_hartree"] == pytest.approx(ref, abs=1e-9)
    assert s["parse"]["enthalpy_hartree"] == pytest.approx(ref + corr, abs=1e-6)


def test_resumed_numerical_hessian_is_not_vouched_for(tmp_path):
    s = _snap(tmp_path, "v731_fd_resumed")           # PBE0 deck resuming B3LYP points
    assert s["convergence_status"] == "unknown" and ".fdrst" in s["headline"]
    assert s["free_energy"] is None and "enthalpy_hartree" not in s["parse"]
    assert s["scf_energy"] is None                   # every energy is a displaced point


# ── outcomes ───────────────────────────────────────────────────────

def test_ignored_failure_is_in_the_headline(tmp_path):
    s = _snap(tmp_path, "v731_ignored2")
    assert s["convergence_status"] == "converged" and "dft energy failed" in s["headline"]


def test_stepper_outcome_is_read(tmp_path):
    for d in "ab":
        (tmp_path / d).mkdir()
    assert _snap(tmp_path / "a", "v731_stepper")["converged"] is True
    s = _snap(tmp_path / "b", "v731_step_nc")
    assert s["converged"] is False and s["convergence_status"] == "not_converged"


def test_huge_log_is_read_within_a_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(no, "_HEAD", 20_000)
    t = _text("real_water")
    p = tmp_path / "run_stdout.log"
    p.write_text(t[:8000] + "filler line\n" * 60_000 + t[8000:])
    got = no._read_text(p, 400_000)
    assert len(got) < 410_000 and got.startswith(t[:100]) and got.endswith(t[-100:])
    assert no.read_nwchem_output(got)["partial_read"]
    monkeypatch.setattr(no, "_READ_CAP", 400_000)        # read when called, not when defined
    snap = no.snapshot_run(str(tmp_path))
    assert snap["log_file"] == "run_stdout.log" and snap["parse"].get("partial_read") is True


def test_skill_warns_about_stored_hessian_points():
    assert ".fdrst" in MD and ".drv.hess" in MD and "ONE deck that begins with `start`" in MD


def test_stderr_is_never_the_output(tmp_path):
    (tmp_path / "run_stderr.log").write_text("NWChem: mpirun noise\n")
    s = no.snapshot_run(str(tmp_path))
    assert s["log_file"] is None and "No NWChem output" in s["headline"]


# ── skill text and geometry check ──────────────────────────────────

MD = (Path(no.__file__).parent / "nwchem.md").read_text()


def test_every_self_contained_example_starts_and_restart_decks_have_no_geometry():
    blocks = [b for b in re.findall(r"(?:^    .*\n|^\s*\n)+", MD.split("## implementation")[1], re.M)
              if "geometry units" in b or "task " in b]
    assert len(blocks) >= 4
    for b in blocks:
        head = b.strip().splitlines()[0].strip()
        assert head.startswith(("start ", "restart ")), b
        if head.startswith("restart"):
            assert "geometry" not in b


def test_tce_example_sets_spin_in_scf_and_symmetry_together():
    tce = MD[MD.index("**Post-HF single point**"):MD.index("**Per-phase decks:**")]
    assert "geometry units angstrom noautosym" in tce and "nopen 2" in tce and "rohf" in tce
    assert "mult" in tce and "Abelian" in tce


def test_hints_are_text_nwchem_prints():
    seen = "".join(_text(p.name[:-7]) for p in FIX.glob("*.log.xz")).lower()
    for pat in ("calculation failed to converge", "failed to converge in maximum number of steps",
                "ccsd_energy_loc: maxiter exceeded", "there is an error in the input file"):
        assert pat in seen and any(pat == p for p, _ in no._NWCHEM_ERROR_HINTS)
    for dead in ("calculation not reached convergence", "geom_binvr", "nwchem input is incorrect",
                 "basis set is not defined"):
        assert not any(dead in p for p, _ in no._NWCHEM_ERROR_HINTS)


def test_restart_deck_without_geometry_is_accepted(tmp_path):
    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\nw\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n")
    opt = "start w\ngeometry units angstrom\n O 0 0 0.117\n H 0 0.757 -0.469\n H 0 -0.757 -0.469\nend\n"
    sp = "restart w\ndft\n xc b3lyp\nend\ntask dft freq\n"
    r = check_geometry_consistency(input_files={"a_freq.nw": sp, "opt.nw": opt}, structure_file=str(xyz))
    assert r["status"] == "ok"
    r = check_geometry_consistency(input_files={"freq.nw": sp}, structure_file=str(xyz))
    assert r["status"] == "skipped" and "restart" in r["reason"]
    bad = opt.replace(" H 0 -0.757 -0.469\n", "")
    r = check_geometry_consistency(input_files={"a_freq.nw": sp, "opt.nw": bad}, structure_file=str(xyz))
    assert r["status"] == "mismatch"


def test_residual_rotation_is_not_an_imaginary_mode():
    p = no.read_nwchem_output(_text("real_water") + "\n P.Frequency   -0.40   1.50   20.00\n")
    assert p["n_imaginary_freqs"] == 0 and 1.50 in p["lowest_real_freqs_cm1"]


def test_output_of_a_deck_not_in_the_folder_is_not_trusted(tmp_path):
    (tmp_path / "other.nw").write_text("start w\n")
    (tmp_path / "run_stdout.log").write_text("")
    s = _snap(tmp_path, "real_water", "job.out")
    assert s["convergence_status"] == "unknown" and "not in the folder" in s["log_note"]


def test_direct_ccsdt_side_results_are_not_levels(tmp_path):
    s = _snap(tmp_path, "v731_ccsd_ok")
    m = [e["method"] for e in s["parse"]["energies"]]
    assert m == ["HF", "MP2", "CCSD", "CCSD(T)"] and s["convergence_status"] == "converged"


def test_a_later_converged_ccsd_is_not_flagged(tmp_path):
    (tmp_path / "run_stdout.log").write_text(
        (_text("v731_ccsd_nc") + _text("v731_ccsd_ok").replace(no._BANNER, "x")))
    s = no.snapshot_run(str(tmp_path))
    assert s["parse"]["correlated_converged"] is True
    assert "converged" not in s["parse"]["last_energy"]


def test_mp2_inherits_spin_and_solvent_from_its_reference(tmp_path):
    e = _snap(tmp_path, "v731_mp2cosmo")["parse"]["last_energy"]
    assert e["method"] == "MP2" and e["spin_multiplicity"] == 1 and e["solvent"] == "dielectric 78.4"


def test_finished_without_an_optimization_outcome_is_unknown(tmp_path):
    (tmp_path / "run_stdout.log").write_text(_text("v731_b4opt").replace("Optimization converged", ""))
    s = no.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "unknown" and "without saying" in s["headline"]


@pytest.mark.parametrize("cmd", ["job", "/a folder/with space/job", "/a folder/with space/job.nw", "/a folder/with"])
def test_deck_spellings_that_are_not_another_deck(tmp_path, cmd):
    t = re.sub(r"(?m)^(\s*(?:input\s*=|argument\s+1\s*=)\s*)\S.*$", lambda m: m.group(1) + cmd, _text("real_water"))
    assert f"= {cmd}\n" in t
    (tmp_path / "job.nw").write_text("start w\n")
    (tmp_path / "run_stdout.log").write_text("")
    (tmp_path / "job.out").write_text(t)
    assert no.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


@pytest.mark.parametrize("rc,status", [("0", "converged"), ("timeout", "unknown"), ("1", "unknown")])
def test_download_order_is_settled_by_the_exit_code(tmp_path, rc, status):
    _executor_dir(tmp_path, _text("real_water"), "run_stdout.log", age=3)
    (tmp_path / "run_returncode.txt").write_text(rc)
    assert no.snapshot_run(str(tmp_path))["convergence_status"] == status


def test_verdict_precedes_the_levels_and_levels_are_capped(tmp_path, monkeypatch):
    s = _snap(tmp_path, "v731_ccsd_ok")
    keys, n = list(s), len(s["parse"]["energies"])
    assert max(map(keys.index, ("convergence_status", "headline", "log_error_hints", "log_note"))) < keys.index("parse")
    assert list(s["parse"])[0] == "last_energy" and n > 2 and "n_levels" not in s["parse"]
    monkeypatch.setattr(no, "_MAX_LEVELS", 2)
    c = no.snapshot_run(str(tmp_path))["parse"]
    assert c["energies"] == s["parse"]["energies"][-2:] and c["n_levels"] == n
    assert c["last_energy"] == s["parse"]["last_energy"] and no.snapshot_run(str(tmp_path))["scf_energy"] is not None
