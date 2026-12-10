"""NWChem output snapshot reader.

Reads a completed (or failed) NWChem molecular-QC run and produces a
structured summary that simulate-mode critics hand to the LLM when assessing
the run. Discovered via the skill registry when the ``nwchem`` skill is
active and called through
:func:`scilink.skills._shared._registry.get_tool_function`.

The output is read directly from NWChem's text. cclib is not used: it cannot
parse common NWChem decks (a second basis in one deck, degenerate symmetry
labels, no title), and it reports one energy without saying which task it
belongs to.

All code paths return a dict with a ``status`` key; failures are reported in
the returned structure rather than raised, so callers can hand the result to
the LLM uniformly.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..._shared._spec import ToolSpec

logger = logging.getLogger(__name__)

_HARTREE_EV = 27.211386245988

# Failure text NWChem really prints (7.2.3 and 7.3.1 outputs). The closing line
# "... calculations not reaching convergence criteria" is left out on purpose: it
# follows SCF, geometry and coupled-cluster failures alike.
_NWCHEM_ERROR_HINTS = [
    ("calculation failed to converge",
     "an SCF did not converge — raise iterations, try another initial guess, "
     "or add diffuse functions for anions"),
    ("failed to converge in maximum number of steps",
     "the geometry optimization ran out of steps — continue from the last "
     "geometry or raise driver maxiter"),
    ("ccsd_energy_loc: maxiter exceeded",
     "coupled-cluster amplitudes did not converge — raise tce maxiter"),
    ("there is an error in the input file",
     "deck error — see the quoted message and input line"),
    ("there is an error in the specified basis set",
     "basis missing or misspelled — check the name and that it covers every element"),
    ("non-abelian symmetry not permitted",
     "TCE needs an Abelian group — use `geometry ... noautosym`"),
    ("no. of closed-shell electrons is not even",
     "electron count does not match the spin — set charge and the scf/dft spin"),
    ("input error at line",
     "deck error — see the quoted line"),
    ("an error occurred in the runtime database",
     "a directive refers to a database entry that is not there"),
]

_MODULE_RE = re.compile(r"^\s{8,}NWChem (.+?)\s*$")
_ENERGY_RE = re.compile(r"^\s*Total (DFT|SCF) energy\s*=\s*(-?\d+\.\d+)")
_BASIS_HEAD_RE = re.compile(r'Summary of "ao basis"')
_BASIS_ROW_RE = re.compile(r"^\s*\S+\s{2,}(\S.*?)\s{2,}\d+\s+\d+\s+\d+[spdfghi]")
_FATAL_RE = re.compile(
    r"-{60,}[ \t]*\n[ \t]*(\S.*?)[ \t]+-?\d+[ \t]*\n[ \t]*-{60,}[ \t]*\n[ \t]*-{60,}[ \t]*\n"
    r"[ \t]*current input line[ \t]*:[ \t]*\n[ \t]*(.*?)[ \t]*\n")
# Projected translations/rotations print as ~0.00; a smaller magnitude is not a mode.
_ZERO_MODE_CM1 = 1.0


def _classify_log_errors(log_text: str) -> List[str]:
    """Return human-readable hints matching known NWChem error patterns."""
    low = log_text.lower()
    return [f"{pattern}: {hint}" for pattern, hint in _NWCHEM_ERROR_HINTS if pattern in low]


_PREFERRED_LOGS = ("run_stdout.log", "stdout", "stdout.log", "nwchem.out")
_EXECUTOR_FILES = ("run_stdout.log", "run_stderr.log", "run_returncode.txt")
_BANNER = "Northwest Computational Chemistry Package (NWChem)"
_READ_CAP = 40_000_000          # characters; a longer log keeps its head and tail
_HEAD = 1_000_000
_MAX_LEVELS = 12              # energies listed; a scan has dozens and must not crowd the prompt


def _read_text(path: Path, cap: Optional[int] = None) -> str:
    """The file's text. Beyond ``cap`` bytes (default ``_READ_CAP``, read at call
    time) the middle is dropped."""
    cap = _READ_CAP if cap is None else cap
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size <= cap:
                return fh.read().decode(errors="replace")
            head = fh.read(min(_HEAD, cap // 2))
            fh.seek(size - (cap - len(head)))
            return (head.decode(errors="replace") + "\n[middle of the log not read]\n"
                    + fh.read().decode(errors="replace"))
    except Exception as e:  # pragma: no cover - unreadable file
        logger.warning("Could not read %s: %s", path, e)
        return ""


def _has_banner(path: Path) -> bool:
    """NWChem's program banner near the start or the end of the file (launcher
    text that only names NWChem does not count)."""
    return _BANNER in _read_text(path, cap=2 * _HEAD)


def find_logs(out_dir: Path) -> List[Path]:
    """Recognized output files, best candidate first (the run log, then newest)."""
    first = [out_dir / n for n in _PREFERRED_LOGS if (out_dir / n).is_file()]
    rest = [p for pat in ("*.out", "*.nwo", "*.log") for p in out_dir.glob(pat)
            if p.is_file() and p not in first and p.name != "run_stderr.log"]
    rest.sort(key=lambda p: (-p.stat().st_mtime, p.name))
    err = out_dir / "run_stderr.log"
    return first + rest + ([err] if err.is_file() else [])


def _doubt(out_dir: Path, log: Path) -> str:
    """Why ``log`` may not be the current executor run's output ("" if no reason).

    Only a reason to doubt, never to discard: file times say nothing certain (a
    download that does not keep them rewrites them in any order). pick_log ranks
    by time only among files the run's own log does not cover.
    """
    if log.name == "run_stdout.log" or not any((out_dir / n).is_file() for n in _EXECUTOR_FILES):
        return ""
    decks = {p.name: p.stat().st_mtime for p in out_dir.glob("*.nw")}
    if not decks:
        return ""
    newest = max(decks.values())
    # the deck of the LAST run in the log: an appended log (>>) holds several, and
    # the reader judges the last one
    text = _read_text(log)
    text = text[text.rindex(_BANNER):] if _BANNER in text else text[:2 * _HEAD]
    m = re.search(r"^\s*(?:input\s*=|argument\s+1\s*=)\s*(\S.*?)\s*$", text, re.M)
    own = Path(m.group(1)).name if m else None
    if own and not own.endswith(".nw"):
        own = None                          # a name cut short or not a deck: proves nothing
    if own and own not in decks:
        return f"it is the output of {own}, which is not in the folder"
    if own and decks[own] < newest - 1.0:
        return f"it is the output of {own}, and a deck in the folder is newer"
    if log.stat().st_mtime < (decks[own] if own else newest) - 1.0:
        # a cluster download can rewrite the deck after the output; a run that
        # exited 0 wrote its output, one that did not may have left an old one
        rc = out_dir / "run_returncode.txt"
        if not (rc.is_file() and _read_text(rc, 100).strip() == "0"):
            return "it is older than its deck"
    return ""


def pick_log(out_dir: Path) -> Dict[str, Any]:
    """The log to read: ``{"path", "note", "doubt"}``.

    An empty ``run_stdout.log`` (the run command redirected NWChem's output, e.g.
    ``nwchem job.nw > job.out``), or one holding only launcher text, is passed
    over for the newest other file with NWChem's banner. ``doubt`` is set when that file
    may belong to an earlier run or step.
    """
    logs = [p for p in find_logs(out_dir) if p.name != "run_stderr.log"
            and p.stat().st_size and _read_text(p, 4096).strip()]
    banner = [p for p in logs if _has_banner(p)]
    # The run's own log first. Otherwise the newest file with NWChem's banner: a
    # fixed name (nwchem.out) left from an earlier step must not win over a newer
    # redirected output. Equal times keep find_logs' order.
    own_log = [p for p in banner if p.name == "run_stdout.log"]
    if not own_log:
        banner.sort(key=lambda p: -p.stat().st_mtime)      # stable: equal times keep that order
    path = (own_log or banner or [None])[0]
    note = ""
    if path is None:
        # no banner anywhere: only the run's own log may be read
        path = next((p for p in logs if p.name == "run_stdout.log"), logs[0] if logs else None)
        return {"path": path, "note": "", "doubt": _doubt(out_dir, path) if path else ""}
    doubt = _doubt(out_dir, path)
    if path.name != "run_stdout.log" and (out_dir / "run_stdout.log").is_file():
        note = f"read {path.name}: run_stdout.log holds no NWChem output"
    if doubt:
        note = f"{note + '; ' if note else ''}{path.name} may not be this run's: {doubt}"
    return {"path": path, "note": note, "doubt": doubt}


def _other_outputs(out_dir: Path, read: Path) -> List[str]:
    """One line for each other NWChem output in the folder."""
    out = []
    for p in find_logs(out_dir):
        if p == read or p.name == "run_stderr.log" or not p.stat().st_size or not _has_banner(p):
            continue
        tail = _read_text(p, 400_000)
        how = ("finished" if "Total times  cpu:" in tail else
               "failed" if "current input line" in tail else "unfinished")
        out.append(f"{p.name}: {how}")
        if len(out) == 5:
            break
    return out


_METHOD_OK = re.compile(r"^[A-Z][A-Z0-9()+\-]*$")


def _correlated(line: str) -> Optional[Tuple[str, float]]:
    m = (re.match(r"^\s*(\S+) total energy / hartree\s*=\s*(-?\d+\.\d+)", line)
         or re.match(r"^\s*Total (\S+) energy:?\s+(-?\d+\.\d+)", line))
    # CCSD[T]/CCSD+T(CCSD) and spin-component-scaled lines are side results
    if (not m or not _METHOD_OK.match(m.group(1)) or m.group(1) in ("SCF", "DFT")
            or m.group(1).startswith("SCS") or "+" in m.group(1)):
        return None
    return m.group(1), float(m.group(2))


def read_nwchem_output(text: str) -> Dict[str, Any]:
    """Facts from an NWChem output: energies by level, optimization and SCF
    outcome, frequencies, thermochemistry, errors.

    Only the LAST run in the text is read (a log may hold several, e.g. with
    ``>>``). ``energies`` holds the last energy of each level (geometry, method,
    basis, charge, spin, solvent, dispersion) in order of appearance, with
    ``n_values`` energies seen at that level, so an optimization leaves one entry.
    Displaced points of a numerical Hessian are left out.
    """
    n_runs = text.count(_BANNER)
    if n_runs:
        text = text[text.rindex(_BANNER):]
    energies: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    xc = basis = module = ""
    charge: Optional[float] = None
    spin: Any = None                 # of the SCF/DFT about to run
    tce_spin: Optional[str] = None
    alpha: Optional[int] = None
    wfn: Optional[str] = None
    solvent: Optional[str] = None    # pending, for the next SCF/DFT energy
    disp = repeat = False
    geom = 0                         # geometry directives seen
    formula = ""
    xyz: Optional[List[str]] = None

    def keep(e: Dict[str, Any]) -> Dict[str, Any]:
        key = (geom,) + tuple(e.get(k) for k in (
            "method", "basis", "charge", "spin_multiplicity", "wavefunction",
            "solvent", "dispersion"))
        old = energies.pop(key, None)
        e["n_values"] = (old["n_values"] if old else 0) + 1
        energies[key] = e
        return e

    xc_lines: Optional[List[str]] = None
    basis_rows: Optional[List[str]] = None
    scf_failed_here = False
    last_scf_failed: Optional[bool] = None
    opt: Optional[str] = None        # None | running | converged | failed
    freqs: List[float] = []
    ref: Dict[str, float] = {}       # reference energies of the current Hessian
    seen_in_hessian: set = set()
    in_hessian = numerical = resumed = False
    thermo: Dict[str, float] = {}
    last: Optional[Dict[str, Any]] = None
    last_scf: Optional[Dict[str, Any]] = None
    corr_failed = any_corr_failed = False

    for line in text.splitlines():
        s = line.strip()
        m = _MODULE_RE.match(line)
        if m:
            name = m.group(1)
            if name == "Input Module":
                in_hessian, solvent = False, None
            if name == "Geometry Optimization":
                opt = "running"
            elif name.startswith("Nuclear Hessian"):
                in_hessian, numerical, resumed = True, False, False
                freqs, ref, seen_in_hessian, thermo = [], {}, set(), {}
            elif name.startswith("Finite-difference Hessian"):
                numerical = True
            elif name in ("DFT Module", "SCF Module"):
                disp, repeat, spin, alpha, wfn = False, False, None, None, None
                # every correlated run starts from a new reference (the direct CCSD
                # module prints no header of its own)
                corr_failed, tce_spin = False, None
            if not name.endswith("Gradient Module"):
                module = name
        if "gen_hess restart" in line:
            resumed = True
        if 'Geometry "' in line and module == "Input Module":
            geom += 1
        if s == "XYZ format geometry":
            xyz = []
            continue
        if xyz is not None:
            t = s.split()
            if len(t) == 4 and re.match(r"-?\d+\.\d+$", t[1]):
                el = re.match(r"[A-Za-z]{1,2}", t[0])
                xyz.append(el.group(0).capitalize() if el else "?")
            elif xyz:
                formula = "".join(f"{k}{xyz.count(k) if xyz.count(k) > 1 else ''}"
                                  for k in sorted(set(xyz)))
                xyz = None
        if _BASIS_HEAD_RE.search(line):
            basis_rows = []
            continue
        if basis_rows is not None:
            r = _BASIS_ROW_RE.match(line)
            if r:
                if r.group(1) not in basis_rows:
                    basis_rows.append(r.group(1))
                continue
            if basis_rows and not s:
                basis, basis_rows = "/".join(basis_rows), None
        if s == "XC Information":
            xc_lines = []
            continue
        if xc_lines is not None:
            if s == "Grid Information" or len(xc_lines) > 8:
                xc, xc_lines = re.sub(r" Method XC (Potential|Functional)", "", " + ".join(xc_lines)), None
            elif s and not s.startswith("---"):
                xc_lines.append(re.sub(r"\s+", " ", s))
            continue
        if "Calculation failed to converge" in line:
            scf_failed_here = True
            continue
        if "already converged" in line:
            repeat = True            # no settings are printed: the previous energy again
            continue
        m = re.match(r"dielec:\s+([\d.]+)", s)
        if m:
            solvent = f"dielectric {float(m.group(1)):g}" + (" SMD" if solvent and "SMD" in solvent else "")
            continue
        if s.startswith("dielecinf:") and solvent and "SMD" not in solvent:
            solvent += " SMD"
            continue
        if s == "Dispersion Parameters":
            disp = True
            continue
        m = _ENERGY_RE.match(line)
        if m:
            e = float(m.group(2))
            kind = m.group(1)
            if in_hessian and numerical and (resumed or kind in seen_in_hessian):
                scf_failed_here, solvent = False, None
                continue              # a displaced point
            if in_hessian:
                seen_in_hessian.add(kind)
                ref.setdefault("scf", e)
            if repeat and last_scf is not None and abs(last_scf["energy_hartree"] - e) < 1e-8:
                last_scf["n_values"] += 1
                last, solvent, repeat = last_scf, None, False
                continue
            entry: Dict[str, Any] = {
                "method": (xc or "DFT") if kind == "DFT" else "HF", "basis": basis,
                "energy_hartree": e, "scf_converged": not scf_failed_here}
            if formula:
                entry["formula"] = formula
            if charge is not None:
                entry["charge"] = charge
            if spin is not None:
                entry["spin_multiplicity"] = spin
            if kind == "SCF" and wfn:
                entry["wavefunction"] = wfn
            if solvent:
                entry["solvent"], entry["solvated"] = solvent, True
            if disp:
                entry["dispersion"] = True
            last = last_scf = keep(entry)
            last_scf_failed, scf_failed_here, solvent, repeat = scf_failed_here, False, None, False
            continue
        corr = _correlated(line)
        if corr:
            if in_hessian and numerical and (resumed or corr[0] in seen_in_hessian):
                continue
            if in_hessian:
                seen_in_hessian.add(corr[0])
                ref["correlated"] = corr[1]
            entry = {"method": corr[0], "basis": basis, "energy_hartree": corr[1], "correlated": True}
            if formula:
                entry["formula"] = formula
            if charge is not None:
                entry["charge"] = charge
            sp = tce_spin or (last_scf or {}).get("spin_multiplicity")
            if sp is not None:
                entry["spin_multiplicity"] = sp
            if last_scf and last_scf.get("solvent"):
                entry["solvent"], entry["solvated"] = last_scf["solvent"], True
            if corr_failed:
                entry["converged"] = False
            last = keep(entry)
            continue
        m = re.match(r"Charge\s+:\s+(-?\d+)$", s) or re.match(r"charge\s+=\s+(-?[\d.]+)$", s)
        if m:
            charge = float(m.group(1))
            continue
        m = re.match(r"Spin multiplicity\s*:\s+(\S+)$", s)
        if m:
            if m.group(1).isdigit():
                spin = int(m.group(1))
            else:
                tce_spin = m.group(1)
            continue
        if module == "SCF Module":
            m = re.match(r"wavefunction\s+=\s+(\w+)$", s)
            if m:
                wfn = m.group(1)
                continue
            m = re.match(r"(open shells|alpha electrons|beta  electrons)\s+=\s+(\d+)$", s)
            if m:
                n = int(m.group(2))
                if m.group(1) == "open shells":
                    spin = n + 1
                elif m.group(1).startswith("alpha"):
                    alpha = n
                elif alpha is not None:
                    spin = alpha - n + 1
                continue
        if "ccsd_energy_loc: maxiter exceeded" in line or "****maximum iterations exceeded****" in line:
            corr_failed = any_corr_failed = True
        elif s == "Optimization converged" or re.match(r"-+ Converged geometry -+$", s):
            opt = "converged"
        elif (s.startswith("Failed to converge in maximum number of steps")
              or s.startswith("maximum number of geometry optimization iterations exceeded")):
            opt = "failed"
        elif s.startswith("P.Frequency"):
            for tok in s.split()[1:]:
                try:
                    v = float(tok)
                except ValueError:
                    continue
                if abs(v) >= _ZERO_MODE_CM1:
                    freqs.append(v)
        else:
            t = re.match(r"Temperature\s+=\s*([\d.]+)K$", s)
            if t:
                thermo["temperature_K"] = float(t.group(1))
            t = re.match(r"(Zero-Point correction to Energy|Thermal correction to Enthalpy)"
                         r"\s*=.*\(\s*(-?[\d.]+) au\)", s)
            if t:
                key = "zpe_hartree" if t.group(1).startswith("Zero") else "enthalpy_correction_hartree"
                thermo[key] = float(t.group(2))
            t = re.match(r"Total Entropy\s*=\s*([\d.]+) cal/mol-K", s)
            if t:
                thermo["entropy_cal_mol_K"] = float(t.group(1))

    out: Dict[str, Any] = {
        "last_energy": last,
        "energies": list(energies.values()),
        "optimization": opt,
        "last_scf_converged": (None if last_scf_failed is None else not last_scf_failed),
        "finished": "Total times  cpu:" in text,
    }
    if n_runs > 1:
        out["earlier_runs_in_log"] = n_runs - 1
    if "[middle of the log not read]" in text:
        out["partial_read"] = True
    if scf_failed_here:
        out["last_scf_converged"] = False
    if any_corr_failed:
        out["correlated_converged"] = not corr_failed
    if freqs:
        imag = [f for f in freqs if f < 0]
        out["n_imaginary_freqs"] = len(imag)
        out["imaginary_freqs_cm1"] = imag
        out["lowest_real_freqs_cm1"] = sorted(f for f in freqs if f > 0)[:3]
    if resumed:
        out["hessian_resumed"] = True
    if thermo:
        out["thermo"] = thermo
        e0 = ref.get("correlated", ref.get("scf"))
        h = thermo.get("enthalpy_correction_hartree")
        if resumed:
            out["thermo_note"] = ("the numerical Hessian resumed stored points (.fdrst): its "
                                  "reference energy is not in this output and the stored points "
                                  "may be from another deck; no enthalpy or free energy given")
        elif e0 is not None and h is not None:
            out["enthalpy_hartree"] = e0 + h
            if "entropy_cal_mol_K" in thermo and "temperature_K" in thermo:
                out["free_energy_hartree"] = (
                    e0 + h - thermo["temperature_K"]
                    * thermo["entropy_cal_mol_K"] / 1000.0 / 627.509474)
    fatal = _FATAL_RE.findall(text)
    if fatal:
        msg, where = fatal[-1]
        out["error"] = re.sub(r"\s+", " ", msg) + (f" (input line {where})" if where else "")
    else:
        for ln in text.splitlines():
            if "There is an error in" in ln or "input error at line" in ln:
                out["error"] = re.sub(r"\s+", " ", ln.strip())
                break
    ignored = sorted(set(re.findall(r"!! warning: (.+ failed)", text)))
    if ignored:
        out["ignored_failures"] = ignored
    return out


def _judge(p: Dict[str, Any]) -> Tuple[str, str]:
    """(convergence_status, headline) for the facts read. A failure outranks any
    energy that was printed."""
    if p.get("optimization") == "failed":
        return "not_converged", ("Optimization did NOT converge — check the geometry, increase "
                                 "iterations, or revisit the method/basis.")
    if p.get("last_scf_converged") is False:
        return "not_converged", ("The last SCF did NOT converge; the energy printed after it is "
                                 "not a result.")
    if p.get("correlated_converged") is False:
        return "not_converged", ("The correlated calculation did NOT converge; only its reference "
                                 "energy is available.")
    if p.get("error"):
        return "failed", f"NWChem stopped with an error: {p['error']}"
    if p.get("hessian_resumed"):
        return "unknown", ("The numerical Hessian resumed points stored by an earlier run (.fdrst), "
                           "which may be from another deck; its frequencies cannot be vouched for.")
    if p.get("optimization") == "running" and p.get("finished"):
        return "unknown", "The run ended without saying whether the optimization converged."
    if not p.get("energies"):
        return "unknown", ("No energy and no known error in the output. The run may still be in "
                           "progress or the log may be incomplete.")
    if not p.get("finished"):
        return "unknown", ("The output stops before NWChem's closing line: the run was cut short "
                           "or is still going. Values read so far may not be final.")
    head = "Run completed; SCF/geometry converged."
    if p.get("ignored_failures"):
        head = ("Run completed, and the last SCF/geometry converged, but an earlier step failed "
                f"and was ignored by the deck: {'; '.join(p['ignored_failures'])}.")
    n = p.get("n_imaginary_freqs")
    if n:
        modes = ", ".join(f"{f:.0f}" for f in p["imaginary_freqs_cm1"])
        head += (f" {n} imaginary mode{'s' if n > 1 else ''} ({modes} cm-1): expected for a "
                 "transition state (one), not for a minimum.")
    return "converged", head


def snapshot_run(output_dir: str) -> Dict[str, Any]:
    """Summarize an NWChem run directory into a structured snapshot.

    Reads the run's NWChem output (``run_stdout.log``, or a redirected
    ``*.out`` / ``*.nwo`` / ``*.log``) for convergence and energetics, and
    matches it against known NWChem failure text.

    Args:
        output_dir: Path to the directory containing the run's output files.

    Returns:
        A dict with fields:

            status              ``"ok"`` or ``"error"``
            output_directory    The directory inspected
            files_found         List of recognized output files present
            log_file            The file that was read (``None`` if none)
            log_note            Why that file, whether it may be an earlier
                                run's, and which other outputs are in the folder
            parse               Dict from :func:`read_nwchem_output` (last energy
                                of each level, optimization and SCF
                                outcome, frequencies, thermochemistry), plus
                                ``converged`` and ``scf_energy_eV``; ``None``
                                when no log was found
            scf_energy          Last SCF/DFT energy (eV)
            free_energy         Free energy at the frequency level (Hartree)
            imaginary_freqs     Imaginary-mode count (``None``: no frequencies)
            converged           Optimization convergence (``None``: none run)
            log_error_hints     List of ``"<pattern>: <hint>"`` strings
            convergence_status  ``"converged"`` / ``"not_converged"`` /
                                ``"failed"`` / ``"unknown"``
            headline            One-sentence top-line assessment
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
        "log_file": None,
        "log_note": "",
        # the verdict comes before the long "parse": the critic prompt cuts the end
        "convergence_status": "unknown",
        "headline": "",
        "log_error_hints": [],
        "scf_energy": None,
        "free_energy": None,
        "imaginary_freqs": None,
        "converged": None,
        "parse": None,
    }
    summary["files_found"] = sorted(p.name for p in find_logs(out_dir))
    chosen = pick_log(out_dir)
    log_path, summary["log_note"] = chosen["path"], chosen["note"]
    if log_path is None:
        summary["headline"] = (
            "No NWChem output found in the directory. The run may not have "
            "started, or output files use an unexpected name."
        )
        return summary

    summary["log_file"] = log_path.name
    others = _other_outputs(out_dir, log_path)
    if others:
        summary["log_note"] = "; ".join(filter(None, [
            summary["log_note"], "other NWChem outputs here: " + ", ".join(others)]))
    text = _read_text(log_path)
    parsed = read_nwchem_output(text)
    text = text[text.rindex(_BANNER):] if _BANNER in text else text
    scf = [e for e in parsed["energies"] if not e.get("correlated")]
    if scf:
        parsed["scf_energy_eV"] = scf[-1]["energy_hartree"] * _HARTREE_EV
    parsed["converged"] = {None: None, "converged": True}.get(parsed["optimization"], False)
    summary["parse"] = parsed
    summary["scf_energy"] = parsed.get("scf_energy_eV")
    summary["free_energy"] = parsed.get("free_energy_hartree")
    summary["imaginary_freqs"] = parsed.get("n_imaginary_freqs")
    summary["converged"] = parsed["converged"]
    summary["log_error_hints"] = _classify_log_errors(text)
    summary["convergence_status"], summary["headline"] = _judge(parsed)
    if summary["convergence_status"] == "unknown" and not parsed["energies"] and summary["log_error_hints"]:
        summary["convergence_status"] = "failed"
        summary["headline"] = "Run appears to have failed (see log_error_hints)."
    if chosen["doubt"]:
        summary["convergence_status"] = "unknown"
        summary["headline"] = (f"Cannot tell whether {log_path.name} is this run's output "
                               f"({chosen['doubt']}). It says: {summary['headline']}")
    if len(parsed["energies"]) > _MAX_LEVELS:          # after everything that reads them
        parsed["n_levels"] = len(parsed["energies"])
        parsed["energies"] = parsed["energies"][-_MAX_LEVELS:]
    # the long list last: a snapshot over the critic's budget is cut from its end,
    # and the scalar facts (thermochemistry, errors, frequencies) must survive
    parsed["energies"] = parsed.pop("energies")
    return summary


TOOL_SPEC = ToolSpec(
    name="snapshot_run",
    description=(
        "Read an NWChem run directory and return a structured snapshot of "
        "convergence status, energetics (SCF energy, enthalpy, free energy), "
        "imaginary-frequency count, and any matched error patterns. Discovered and dispatched when the ``nwchem`` skill is "
        "active."
    ),
    parameters={
        "output_dir": {
            "type": "string",
            "description": (
                "Absolute path to the directory containing the NWChem run's "
                "output files (*.out / *.nwo / *.log / stdout)."
            ),
        },
    },
    required=["output_dir"],
    signature="snapshot_run(output_dir: str) -> dict",
    import_line="from scilink.skills.molecular_qc.nwchem.nwchem_output import snapshot_run",
    agents=["simulation"],
    returns=(
        "dict with status, files_found, log_file, parse (convergence + energetics), "
        "convenience aliases (scf_energy, free_energy, imaginary_freqs, "
        "converged), log_error_hints, convergence_status, and a one-line "
        "headline."
    ),
)
