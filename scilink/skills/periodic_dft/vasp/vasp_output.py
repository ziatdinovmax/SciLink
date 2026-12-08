"""VASP output snapshot parser.

Reads OUTCAR / vasprun.xml from a completed (or failed) VASP run and
produces a structured summary that simulate-mode critics hand to the LLM
when assessing the run. Discovered via the skill registry when the
``vasp`` skill is active and called through
:func:`scilink.skills._shared._registry.get_tool_function`.

All code paths return a dict with a ``status`` key; failures are reported
in the returned structure rather than raised, so callers can hand the
result to the LLM uniformly.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..._shared._spec import ToolSpec

logger = logging.getLogger(__name__)


# Common VASP error patterns surfaced via the stdout/stderr log so the
# summary can flag known failure modes even when vasprun.xml is missing
# or unparseable.
_VASP_ERROR_HINTS = [
    # the fatal wording only: healthy line-search relaxations print many routine
    # "ZBRENT: bracketing found / interpolating / can't locate minimum, use default step"
    ("ZBRENT: fatal",          # "fatal error in bracketing", "fatal internal in ..."
     "ionic optimization stuck — try IBRION=1 or tighten POTIM"),
    # "(NELM)" as in VASP's "... not achieved in the given number of steps (NELM)";
    # bare NELM also matches the INCAR echo and the routine NELMDL start-up warning
    ("(NELM)", "electronic SCF failed to converge — increase NELM, try ALGO=All or a better starting point"),
    ("VERY BAD NEWS", "fatal numerical failure — usually indicates a bad starting geometry or symmetry mismatch"),
    ("Therefore set LREAL=.FALSE.", "real-space projection unstable — set LREAL=.FALSE."),
    ("internal error in subroutine SGRCON", "symmetry detection failure — try ISYM=0 or perturb the structure slightly"),
    ("inverse of rotation matrix", "symmetry / lattice issue — try ISYM=0"),
    ("SBESSELITER", "SCF instability — try ALGO=Normal/All or smaller AMIX"),
    ("EDDDAV: Call to ZHEGV failed", "Davidson algorithm failed — try ALGO=All or increase NBANDS"),
    ("SGCC: nion", "ion mismatch between INCAR and POSCAR — check selective dynamics block"),
    ("WARNING: stress tensor not correct", "stress incomplete — usually because ISIF or NSW is wrong for what you're computing"),
]


def _classify_log_errors(log_text: str) -> List[str]:
    """Return human-readable hints matching known VASP error patterns.

    Args:
        log_text: Tail-read text of stdout / stderr / OUTCAR.

    Returns:
        List of ``"<pattern>: <hint>"`` strings for each pattern matched
        case-insensitively in ``log_text``.
    """
    hits: List[str] = []
    for pattern, hint in _VASP_ERROR_HINTS:
        if pattern.lower() in log_text.lower():
            hits.append(f"{pattern}: {hint}")
    return hits


def _read_first_existing(*paths: Path, max_chars: int = 80_000) -> Optional[str]:
    """Read the first existing path, returning at most ``max_chars`` of its tail.

    Used for stdout / stderr style logs where only the trailing region
    typically contains the failure signature.

    Args:
        *paths: Candidate file paths, tried in order.
        max_chars: Maximum number of characters to return; the tail of
            the file is preferred when the file exceeds this size.

    Returns:
        The file's text (tail-trimmed) for the first readable path, or
        ``None`` if none exist or all reads fail.
    """
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        try:
            text = p.read_text(errors="replace")
        except Exception as e:
            logger.warning(f"Could not read {p}: {e}")
            continue
        if len(text) > max_chars:
            return text[-max_chars:]
        return text
    return None


_FATAL_STOP = "I REFUSE TO CONTINUE"
_IONIC_DONE = "reached required accuracy"


def _file_contains(path: Path, needle: str) -> bool:
    """Whether a (possibly very large) text file contains ``needle``, line by line."""
    try:
        with open(path, errors="replace") as fh:
            return any(needle in line for line in fh)
    except OSError:
        return False


def _xml_is_complete(path: Path) -> bool:
    """Whether vasprun.xml was closed (a killed or running VASP leaves it open)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 4096))
            return b"</modeling>" in fh.read()
    except OSError:
        return False


def _needs_ionic_evidence(vr: Any) -> bool:
    """A relaxation (IBRION 1/2/3, NSW > 1, EDIFFG != 0) must say it finished.

    pymatgen's ``converged_ionic`` only compares the number of ionic steps with
    NSW, so any relaxation that stopped early passes it.
    """
    def get(key: str, default: Any) -> Any:
        for src in (vr.incar, vr.parameters):
            if src and src.get(key) is not None:
                return src[key]
        return default
    try:
        return (int(get("IBRION", -1)) in (1, 2, 3) and int(get("NSW", 0)) > 1
                and float(get("EDIFFG", -0.01)) != 0.0)
    except (TypeError, ValueError):
        return False


# Written by VASP itself, so a log holding one is the engine's output and not only a
# launcher's (module messages, srun/mpirun text).
_VASP_TEXT = re.compile(r"^\s*vasp\.\d|^\s*(DAV|RMM|DMP|CGA|SDA):|\bF=|POSCAR found|"
                        r"entering main loop|REFUSE TO CONTINUE|" + _IONIC_DONE, re.M)
_OLDER_LOGS = ("vasp.out", "vasp.stdout", "stdout", "stdout.log")


def _engine_logs(run_dir: Path) -> List[str]:
    """Text (tails) of the log(s) holding VASP's own stdout: the executor's
    run_stdout.log, or older-style logs only when that one holds no VASP output
    (a command that redirects VASP itself). An older log never overrides it."""
    own = _read_first_existing(run_dir / "run_stdout.log") or ""
    if _VASP_TEXT.search(own):
        return [own]
    return [t for t in (_read_first_existing(run_dir / n) for n in _OLDER_LOGS)
            if t and _VASP_TEXT.search(t)]


def _ionic_evidence(run_dir: Path) -> Optional[bool]:
    """Whether VASP says the relaxation finished: OUTCAR if it exists, else the
    engine's stdout. None when there is neither (nothing to judge by).

    VASP rewrites OUTCAR when it starts; a run that dies before starting can
    leave an earlier run's OUTCAR, which this cannot tell apart.
    """
    outcar = run_dir / "OUTCAR"
    if outcar.is_file() and outcar.stat().st_size:
        return _file_contains(outcar, _IONIC_DONE)
    logs = _engine_logs(run_dir)
    return any(_IONIC_DONE in t for t in logs) if logs else None


def _fatal_message(text: str) -> Optional[str]:
    """The words of VASP's last fatal-error box in ``text``, or None."""
    lines = text.splitlines()
    end = max((i for i, ln in enumerate(lines) if _FATAL_STOP in ln), default=None)
    if end is None:
        return None
    words: List[str] = []
    for ln in reversed(lines[max(0, end - 40):end]):
        body = ln.strip()
        if body.startswith("-----"):
            break                                    # the box's top border
        body = body.strip("|").strip()
        if any(c.islower() for c in body):           # skip the ASCII banner
            words.append(body)
    return " ".join(reversed(words)) or "fatal error (no message in the log)"


def _correct_convergence(summary: Dict[str, Any], run_dir: Path) -> None:
    """Correct pymatgen's ``converged`` flags where the run did not finish.

    False where the files say so (xml not closed; VASP's log without "reached
    required accuracy"). With no log at all, the final forces decide, else the
    flags are None: missing evidence is not failure.
    """
    summary["xml_complete"] = _xml_is_complete(run_dir / "vasprun.xml")
    needs = summary.pop("_needs_ionic_evidence", False)
    forces_ok = summary.pop("_forces_below_ediffg", None)
    if needs and summary.get("converged_ionic"):
        finished = _ionic_evidence(run_dir)
        if finished is False:
            summary["converged_ionic"] = False
            summary["converged"] = False
        elif finished is None and not forces_ok and summary.get("converged"):
            summary["converged_ionic"] = None
            summary["converged"] = None
    if not summary["xml_complete"]:
        summary["converged"] = False


def _forces_below_ediffg(vr: Any) -> Optional[bool]:
    """Final max force against |EDIFFG| (EDIFFG < 0 only); frozen components do not
    count. None when it cannot be judged, which includes a cell relaxation
    (ISIF >= 3): its stress must be small too, and forces say nothing about it."""
    try:
        import numpy as np
        if int(vr.parameters.get("ISIF", vr.incar.get("ISIF", 2))) >= 3:
            return None
        ediffg = float(vr.parameters.get("EDIFFG", vr.incar.get("EDIFFG")))
        if ediffg >= 0:
            return None
        f = np.array(vr.ionic_steps[-1]["forces"], dtype=float)
        free = vr.initial_structure.site_properties.get("selective_dynamics")
        if free is not None:
            f = np.where(np.array(free, dtype=bool), f, 0.0)
        return bool(np.linalg.norm(f, axis=1).max() <= abs(ediffg))
    except Exception:
        return None


def _summarize_vasprun(vasprun_path: Path) -> Dict[str, Any]:
    """Parse ``vasprun.xml`` and extract convergence + energetics.

    Args:
        vasprun_path: Path to a vasprun.xml file.

    Returns:
        A dict containing some subset of: ``converged_electronic``,
        ``converged_ionic``, ``converged``, ``final_energy``,
        ``n_ionic_steps``, ``n_electronic_steps_last_ionic``,
        ``max_force_eV_per_A``, ``incar_snapshot``. On parse failure
        returns ``{"error": "..."}``. Partial parse failures populate
        the available fields and surface the missing ones under
        per-field ``*_error`` keys.
    """
    try:
        from pymatgen.io.vasp.outputs import Vasprun
    except ImportError as e:
        return {"error": f"pymatgen not available: {e}"}

    try:
        vr = Vasprun(
            str(vasprun_path),
            parse_dos=False,
            parse_eigen=False,
            parse_potcar_file=False,
            exception_on_bad_xml=False,
        )
    except Exception as e:
        return {"error": f"vasprun.xml parse failed: {e}"}

    out: Dict[str, Any] = {}
    try:
        out["converged_electronic"] = bool(vr.converged_electronic)
        out["converged_ionic"] = bool(vr.converged_ionic)
        out["converged"] = bool(vr.converged)
    except Exception as e:
        out["convergence_check_error"] = str(e)

    out["_needs_ionic_evidence"] = _needs_ionic_evidence(vr)
    out["_forces_below_ediffg"] = _forces_below_ediffg(vr)

    try:
        out["final_energy"] = float(vr.final_energy)
    except Exception:
        out["final_energy"] = None

    try:
        out["n_ionic_steps"] = len(vr.ionic_steps)
        if vr.ionic_steps:
            last = vr.ionic_steps[-1]
            scs = last.get("electronic_steps", []) if isinstance(last, dict) else []
            out["n_electronic_steps_last_ionic"] = len(scs)
        else:
            out["n_electronic_steps_last_ionic"] = 0
    except Exception as e:
        out["ionic_step_error"] = str(e)

    try:
        if vr.ionic_steps:
            forces = vr.ionic_steps[-1].get("forces")
            if forces is not None:
                import numpy as np
                f = np.asarray(forces)
                out["max_force_eV_per_A"] = float(np.linalg.norm(f, axis=1).max())
    except Exception as e:
        out["force_check_error"] = str(e)

    try:
        params = vr.incar.as_dict() if vr.incar else {}
        keys = ["IBRION", "NSW", "ISIF", "EDIFF", "EDIFFG", "ENCUT",
                "ISMEAR", "SIGMA", "ALGO", "PREC", "NELM", "ISYM",
                "LREAL", "ISPIN"]
        out["incar_snapshot"] = {k: params[k] for k in keys if k in params}
    except Exception as e:
        out["incar_snapshot_error"] = str(e)

    return out


def _not_converged_headline(vr: Dict[str, Any]) -> str:
    """Name what did not converge, with advice for that."""
    parts = ["Run did NOT converge."]
    if not vr.get("xml_complete", True):
        parts.append("vasprun.xml is incomplete: the run was stopped or killed, "
                     "or is still in progress.")
    if vr.get("converged_electronic") is False:
        parts.append("The electronic SCF did not reach EDIFF within NELM: raise NELM, "
                     "or try ALGO=All or a better starting point.")
    if vr.get("converged_ionic") is False:
        parts.append("The ionic relaxation did not finish: continue from CONTCAR, raise "
                     "NSW, or change the optimizer (IBRION/POTIM); if forces are noisy, "
                     "a smaller EDIFF.")
    return " ".join(parts)


def snapshot_run(output_dir: str) -> Dict[str, Any]:
    """Summarize a VASP run directory into a structured snapshot.

    Inspects the directory for ``vasprun.xml`` (preferred, structured
    parse via pymatgen) and falls back to OUTCAR / OSZICAR / stdout /
    stderr tail-matching for known VASP error patterns when the
    structured output is missing or unparseable.

    Args:
        output_dir: Path to the directory containing the VASP run's
            output files.

    Returns:
        A dict with fields:

            status              ``"ok"`` or ``"error"``
            output_directory    The directory inspected
            files_found         List of recognized output files present
            vasprun             Dict from :func:`_summarize_vasprun`
                                when ``vasprun.xml`` was parseable;
                                ``None`` otherwise
            log_error_hints     List of ``"<pattern>: <hint>"`` strings
                                matched in log files
            convergence_status  One of ``"converged"``, ``"not_converged"``,
                                ``"failed"``, ``"unknown"``
            headline            One-sentence top-line assessment for
                                quick LLM consumption
    """
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return {"status": "error", "message": f"Directory not found: {output_dir}"}
    if not out_dir.is_dir():
        return {"status": "error", "message": f"Not a directory: {output_dir}"}

    summary: Dict[str, Any] = {
        "status": "ok",
        "output_directory": str(out_dir),
        "files_found": [],
        "vasprun": None,
        "log_error_hints": [],
        "convergence_status": "unknown",
    }

    candidates = ["vasprun.xml", "OUTCAR", "OSZICAR", "CONTCAR",
                  "run_stdout.log", "run_stderr.log",
                  "vasp.out", "vasp.stdout", "stdout", "stdout.log", "stderr",
                  "stderr.log"]
    for name in candidates:
        if (out_dir / name).exists():
            summary["files_found"].append(name)

    vasprun_path = out_dir / "vasprun.xml"
    if vasprun_path.exists():
        vr_summary = _summarize_vasprun(vasprun_path)
        summary["vasprun"] = vr_summary
        if "error" not in vr_summary:
            _correct_convergence(vr_summary, out_dir)
            converged = vr_summary.get("converged")
            if converged is True:
                summary["convergence_status"] = "converged"
            elif converged is False:
                summary["convergence_status"] = "not_converged"

    # SciLink's executors (LocalExecutor, ClusterExecutor) capture the engine's
    # output as run_stdout.log / run_stderr.log; VASP prints its fatal errors
    # there, not in OUTCAR. Read both, plus the first older-style log (a run
    # command may redirect VASP into vasp.out itself, leaving run_stdout.log
    # empty). OUTCAR is the last resort only.
    logs = [t for t in (_read_first_existing(out_dir / n)
                        for n in ("run_stdout.log", "run_stderr.log")) if t and t.strip()]
    legacy = _read_first_existing(
        out_dir / "vasp.out",
        out_dir / "vasp.stdout",
        out_dir / "stdout",
        out_dir / "stdout.log",
        out_dir / "stderr",
        out_dir / "stderr.log",
    )
    if legacy:
        logs.append(legacy)
    log_text = "\n".join(logs) or _read_first_existing(out_dir / "OUTCAR")
    if log_text:
        summary["log_error_hints"] = _classify_log_errors(log_text)
        if summary["convergence_status"] == "unknown" and summary["log_error_hints"]:
            summary["convergence_status"] = "failed"

    # VASP's fatal box: the run was stopped, whatever vasprun.xml says. OUTCAR is
    # searched for the box only (its INCAR echo would match the pattern hints).
    sources = _engine_logs(out_dir) + [_read_first_existing(out_dir / "OUTCAR") or ""]
    fatal = next((m for m in map(_fatal_message, sources) if m), None)
    if fatal:
        summary["convergence_status"] = "failed"
        summary["log_error_hints"].insert(0, f"VASP stopped: {fatal}")
        vr_summary = summary["vasprun"]
        if isinstance(vr_summary, dict) and "error" not in vr_summary:
            vr_summary["converged"] = False
            for key in ("converged_electronic", "converged_ionic"):
                if vr_summary.get(key):
                    vr_summary[key] = None            # not known for a stopped run

    if summary["convergence_status"] == "converged":
        summary["headline"] = "Run converged successfully."
    elif summary["convergence_status"] == "not_converged":
        summary["headline"] = _not_converged_headline(summary["vasprun"])
    elif summary["convergence_status"] == "failed":
        summary["headline"] = (
            "Run appears to have failed (errors found in the log). "
            "See log_error_hints for known patterns."
        )
    else:
        summary["headline"] = (
            "Convergence status could not be determined from the available "
            "outputs. The run may still be in progress, or critical files "
            "(vasprun.xml, OUTCAR) may be missing."
        )

    return summary


TOOL_SPEC = ToolSpec(
    name="snapshot_run",
    description=(
        "Read a VASP run directory and return a structured snapshot of "
        "convergence status, energetics, and any matched error patterns. "
        "Discovered and dispatched when the ``vasp`` skill is active."
    ),
    parameters={
        "output_dir": {
            "type": "string",
            "description": (
                "Absolute path to the directory containing the VASP run's "
                "output files (vasprun.xml, OUTCAR, OSZICAR, stdout, "
                "stderr)."
            ),
        },
    },
    required=["output_dir"],
    signature="snapshot_run(output_dir: str) -> dict",
    import_line="from scilink.skills.periodic_dft.vasp.vasp_output import snapshot_run",
    agents=["simulation"],
    returns=(
        "dict with status, files_found, vasprun (convergence + energetics), "
        "log_error_hints (matched VASP failure patterns), "
        "convergence_status, and a one-line headline."
    ),
)
