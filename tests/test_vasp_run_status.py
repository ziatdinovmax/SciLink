"""A VASP run that did not finish must not read as converged, and advice must fit
what failed. vasprun.xml is written minimally but parsed by pymatgen for real."""
import pytest

pytest.importorskip("pymatgen")
from scilink.skills.periodic_dft.vasp import vasp_output as vo
from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes

DONE = " reached required accuracy - stopping structural energy minimisation\n"
FATAL = "|       ---->  I REFUSE TO CONTINUE WITH THIS SICK JOB ... BYE!!! <----       |\n"

_STRUCT = ('<structure{n}><crystal><varray name="basis"><v>3 0 0</v><v>0 3 0</v><v>0 0 3</v></varray>'
           '<varray name="rec_basis"><v>.33 0 0</v><v>0 .33 0</v><v>0 0 .33</v></varray></crystal>'
           '<varray name="positions"><v>0 0 0</v></varray></structure>')
_SC = '<scstep><energy><i name="e_fr_energy">-1.0</i><i name="e_wo_entrp">-1.0</i><i name="e_0_energy">-1.0</i></energy></scstep>'


def _write(d, ibrion=2, nsw=50, ediffg=-0.01, steps=3, nelm=60, scf=5, complete=True,
           force=(0, 0, 1.0), selective=None, isif=2):
    tags = (f'<i type="int" name="IBRION">{ibrion}</i><i type="int" name="NSW">{nsw}</i>'
            f'<i type="int" name="NELM">{nelm}</i><i type="int" name="ISIF">{isif}</i><i name="EDIFFG">{ediffg}</i><i name="EDIFF">1E-6</i>'
            '<i type="string" name="PREC">accura</i><i type="string" name="ALGO">Normal</i>')
    calc = (_SC * scf) + _STRUCT.format(n="") + (
        '<varray name="forces"><v>%g %g %g</v></varray><varray name="stress"><v>0 0 0</v><v>0 0 0</v><v>0 0 0</v></varray>'
        '<energy><i name="e_fr_energy">-1.0</i><i name="e_wo_entrp">-1.0</i><i name="e_0_energy">-1.0</i></energy>') % tuple(force)
    sel = f'<varray name="selective" type="logical"><v>{selective}</v></varray></structure>' if selective else '</structure>'
    xml = ('<?xml version="1.0"?><modeling><generator><i name="version" type="string">6.4.3</i></generator>'
           f'<incar>{tags}</incar><kpoints><generation param="Gamma"><v type="int" name="divisions">1 1 1</v>'
           '<v name="usershift">0 0 0</v><v name="genvec1">1 0 0</v><v name="genvec2">0 1 0</v><v name="genvec3">0 0 1</v>'
           '<v name="shift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>'
           '<varray name="weights"><v>1</v></varray></kpoints>'
           f'<parameters>{tags}</parameters><atominfo><atoms>1</atoms><types>1</types>'
           '<array name="atoms"><field>element</field><set><rc><c>H</c><c>1</c></rc></set></array>'
           '<array name="atomtypes"><field>x</field><set><rc><c>1</c><c>H</c><c>1.0</c><c>1.0</c><c>PAW_PBE H 15Jun2001</c></rc></set></array>'
           '</atominfo>' + _STRUCT.format(n=' name="initialpos"').replace('</structure>', sel)
           + f'<calculation>{calc}</calculation>' * steps
           + (_STRUCT.format(n=' name="finalpos"') + '</modeling>' if complete else '<calculation><scstep>'))
    (d / "vasprun.xml").write_text(xml.replace("><", ">\n<"))


def test_helper_is_parsed_and_a_finished_relaxation_is_converged(tmp_path):
    _write(tmp_path)
    (tmp_path / "OUTCAR").write_text(DONE)           # OUTCAR alone is enough
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "converged" and s["vasprun"]["n_ionic_steps"] == 3


def test_stdout_alone_is_also_evidence(tmp_path):
    _write(tmp_path)
    (tmp_path / "run_stdout.log").write_text(DONE)
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


def test_truncated_relaxation_is_not_converged(tmp_path):
    _write(tmp_path, complete=False)
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "not_converged" and s["vasprun"]["converged"] is False
    assert "incomplete" in s["headline"]


def test_complete_relaxation_without_evidence_is_not_converged(tmp_path):
    _write(tmp_path)
    (tmp_path / "OUTCAR").write_text(" vasp.6.4.3\n")
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "not_converged" and s["vasprun"]["converged_ionic"] is False


def test_zbrent_stop_on_a_complete_xml_is_failed(tmp_path):
    # the Pt-CO relaxation: the parser said converged: true on this
    _write(tmp_path)
    (tmp_path / "run_stdout.log").write_text(" ZBRENT: fatal error in bracketing\n" + FATAL)
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "failed" and s["vasprun"]["converged"] is False


def test_fatal_stop_overrides_accuracy_text_and_static_runs(tmp_path):
    _write(tmp_path, ibrion=-1, nsw=0, steps=1)
    (tmp_path / "run_stdout.log").write_text(FATAL)
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "failed"


def test_stale_vasp_out_does_not_fail_a_finished_run(tmp_path):
    _write(tmp_path)
    (tmp_path / "run_stdout.log").write_text(DONE)
    (tmp_path / "vasp.out").write_text(FATAL)
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


@pytest.mark.parametrize("kw", [dict(ibrion=-1, nsw=0, steps=1), dict(ibrion=5, nsw=1, steps=1),
                                dict(ibrion=6, nsw=5, steps=1), dict(ibrion=8, nsw=5, steps=1),
                                dict(ibrion=2, nsw=1, steps=0 + 1), dict(ibrion=2, ediffg=0.0)])
def test_exempt_runs_keep_their_status(tmp_path, kw):
    """No evidence asked for: same answer as pymatgen's own rule."""
    from pymatgen.io.vasp.outputs import Vasprun
    _write(tmp_path, **kw)
    vr = Vasprun(str(tmp_path / "vasprun.xml"), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
    got = vo.snapshot_run(str(tmp_path))["convergence_status"]
    assert got == ("converged" if vr.converged else "not_converged")


def test_scf_failure_advice_does_not_say_tighten_ediff(tmp_path):
    assert not any("EDIFF" in h for h in vo._classify_log_errors("number of steps (NELM)"))
    _write(tmp_path, ibrion=-1, nsw=0, steps=1, nelm=5, scf=5)
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "not_converged"
    assert "SCF" in s["headline"] and "ionic" not in s["headline"] and "smaller EDIFF" not in s["headline"]


def test_ionic_headline_is_about_the_ions(tmp_path):
    _write(tmp_path, nsw=3, steps=3)
    h = vo.snapshot_run(str(tmp_path))["headline"]
    assert "ionic relaxation" in h and "SCF" not in h


def _carry(ran, nxt, gen="IBRION = 2\nENCUT = 520\n"):
    return carry_phase_fixes(generated={"INCAR": gen}, ran={"INCAR": ran},
                             next_inputs={"INCAR": nxt})


def test_dipole_correction_reaches_the_next_phase():
    ran = "IBRION = 2\nENCUT = 520\nLDIPOL = .TRUE.\nIDIPOL = 3\nDIPOL = 0.5 0.5 0.5\n"
    inc = _carry(ran, "IBRION = 5\nENCUT = 520\n")["input_files"]["INCAR"]
    assert "LDIPOL = .TRUE." in inc and "IDIPOL = 3" in inc and "DIPOL = 0.5 0.5 0.5" in inc
    own = _carry(ran, "IBRION = 5\nENCUT = 520\nLDIPOL = .FALSE.\n")["input_files"]["INCAR"]
    assert "LDIPOL = .FALSE." in own and "LDIPOL = .TRUE." not in own


@pytest.mark.parametrize("ibrion", ["5", "6"])
def test_ncore_npar_are_not_added_to_finite_differences_but_kpar_is(ibrion):
    ran = "IBRION = 2\nENCUT = 520\nNCORE = 4\nNPAR = 2\nKPAR = 2\n"
    out = _carry(ran, f"IBRION = {ibrion}\nENCUT = 520\n")
    inc = out["input_files"]["INCAR"]
    assert "NCORE" not in inc and "NPAR" not in inc and "KPAR = 2" in inc
    assert any("finite-difference" in k for k in out["kept"])
    static = _carry(ran, "IBRION = -1\nENCUT = 520\n")["input_files"]["INCAR"]
    assert "NCORE = 4" in static                      # only finite differences are special


def test_ncore_change_is_kept_out_but_removal_carries():
    gen = "IBRION = 2\nNCORE = 4\n"
    nxt = "IBRION = 6\nNCORE = 4\n"
    changed = _carry("IBRION = 2\nNCORE = 8\n", nxt, gen)["input_files"]["INCAR"]
    assert "NCORE = 4" in changed
    removed = _carry("IBRION = 2\n", nxt, gen)["input_files"]["INCAR"]
    assert "NCORE" not in removed


BOX = (" -----------------------------------------------------------------------------\n"
       "|     EEEEEEE  RRRRRR   RRRRRR   OOOOOOO  RRRRRR      ###     ###     ###     |\n"
       "|     ZBRENT: fatal error in bracketing                                       |\n"
       "|      please rerun with smaller EDIFF, or copy CONTCAR                       |\n" + FATAL)


def test_no_log_at_all_small_forces_stay_converged(tmp_path):
    _write(tmp_path, force=(0, 0, 0.005))
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


def test_no_log_at_all_is_unknown_never_not_converged(tmp_path):
    _write(tmp_path)                                   # 1.0 eV/A, no logs
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "unknown" and s["vasprun"]["converged"] is None
    _write(tmp_path, ediffg=1e-4)                      # energy criterion: forces do not decide
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "unknown"


def test_frozen_components_do_not_count(tmp_path):
    _write(tmp_path, force=(0, 0, 1.0), selective="T T F")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"
    _write(tmp_path, force=(0, 0, 1.0), selective="T T T")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "unknown"


def test_outcar_decides_over_any_log(tmp_path):
    _write(tmp_path)
    (tmp_path / "OUTCAR").write_text(" vasp.6.4.3\n")
    (tmp_path / "vasp.out").write_text(DONE)           # an older run's log
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "not_converged"
    (tmp_path / "OUTCAR").unlink()
    (tmp_path / "run_stdout.log").write_text(" DAV:   1   -0.1E+01\n")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "not_converged"


def test_truncated_xml_is_not_converged_even_with_the_phrase(tmp_path):
    _write(tmp_path, complete=False)
    (tmp_path / "OUTCAR").write_text(DONE)             # only the open xml says otherwise
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "not_converged"


def test_damped_relaxation_ibrion3_needs_evidence(tmp_path):
    _write(tmp_path, ibrion=3)
    (tmp_path / "OUTCAR").write_text(" vasp.6.4.3\n")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "not_converged"


def test_ediffg_zero_runs_its_nsw_steps(tmp_path):
    _write(tmp_path, ediffg=0.0, nsw=3, steps=3)       # no criterion: no phrase is ever printed
    (tmp_path / "OUTCAR").write_text(" vasp.6.4.3\n")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


@pytest.mark.parametrize("name", ["vasp.out", "vasp.stdout"])
def test_box_in_an_older_log_when_stdout_is_launcher_text(tmp_path, name):
    _write(tmp_path)
    (tmp_path / "run_stdout.log").write_text("srun: job 1 queued\nLoading module vasp\n")
    (tmp_path / name).write_text(BOX)
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "failed"
    assert any("ZBRENT: fatal error in bracketing" in h and h.startswith("VASP stopped")
               for h in s["log_error_hints"])
    assert s["vasprun"]["converged"] is False
    assert s["vasprun"]["converged_ionic"] is not True
    assert s["vasprun"]["converged_electronic"] is not True


def test_box_in_outcar_only_and_outcar_gives_no_pattern_hints(tmp_path):
    _write(tmp_path)
    (tmp_path / "run_stdout.log").write_text(" DAV:   1   -0.1E+01\n")
    (tmp_path / "OUTCAR").write_text(" VERY BAD NEWS\n" + BOX)
    s = vo.snapshot_run(str(tmp_path))
    assert s["convergence_status"] == "failed"
    assert len(s["log_error_hints"]) == 1 and s["log_error_hints"][0].startswith("VASP stopped")


@pytest.mark.parametrize("nxt", ["IBRION = 5\nENCUT = 520\nIDIPOL = 1\n",
                                 "IBRION = 5\nENCUT = 520\nDIPOL = 0.2 0.2 0.2\n",
                                 "IBRION = 5\nENCUT = 520\nEFIELD = 0.1\n"])
def test_dipole_tags_carry_all_or_none(nxt):
    ran = "IBRION = 2\nENCUT = 520\nLDIPOL = .TRUE.\nIDIPOL = 3\nDIPOL = 0.5 0.5 0.5\n"
    out = _carry(ran, nxt)
    assert out["input_files"]["INCAR"] == nxt and out["carried"] == []
    assert any("dipole" in k for k in out["kept"])


def test_ibrion_with_trailing_text():
    inc = _carry("IBRION = 2\nENCUT = 520\nNCORE = 4\n",
                 "IBRION = 5 finite differences\nENCUT = 520\n")["input_files"]["INCAR"]
    assert "NCORE" not in inc
    seven = _carry("IBRION = 2\nENCUT = 520\nNCORE = 4\n",
                   "IBRION = 7\nENCUT = 520\n")["input_files"]["INCAR"]
    assert "NCORE = 4" in seven                         # DFPT left alone


def test_cell_relaxation_is_not_judged_by_forces_alone(tmp_path):
    _write(tmp_path, force=(0, 0, 0.005), isif=3)       # stress may still be large
    snap = vo.snapshot_run(str(tmp_path))
    assert snap["convergence_status"] == "unknown" and snap["vasprun"]["converged"] is None


@pytest.mark.parametrize("line", ["module load vasp.6.4.3\n", "srun /apps/vasp.6.4.3/bin/vasp_std > vasp.out\n"])
def test_launcher_text_naming_vasp_does_not_hide_the_real_log(tmp_path, line):
    _write(tmp_path)
    (tmp_path / "run_stdout.log").write_text(line)
    (tmp_path / "vasp.out").write_text(
        " running on 8 total cores\n vasp.6.4.3 19Mar24\n reached required accuracy - stopping structural energy minimisation\n")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"


def test_an_older_log_without_vasp_text_is_not_evidence(tmp_path):
    _write(tmp_path, force=(0, 0, 0.005))
    (tmp_path / "stdout").write_text("srun: hello\n")
    assert vo.snapshot_run(str(tmp_path))["convergence_status"] == "converged"
