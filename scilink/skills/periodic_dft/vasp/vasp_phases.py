"""VASP hook for chained phases: carry the critic's fixes to the next phase.

All phases of a campaign are generated up front. When the critic fixes the
first phase (e.g. raises ENCUT for the relaxation), the next phase still holds
its generated deck. This hook carries the SHARED part of such a fix forward
(ENCUT, functional, smearing, spin, ...), leaving what defines each phase
(IBRION, ISIF, NSW, POTIM, ...) as that phase generated it. Other files carry
over only where the two phases began with identical copies (e.g. KPOINTS).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ..._shared._spec import ToolSpec

# INCAR tags that define what a phase does: never carried from one phase to the next.
PHASE_TAGS = {
    "IBRION", "ISIF", "NSW", "POTIM", "NFREE", "EDIFFG", "IOPT", "ISTART", "ICHARG",
    "LCHARG", "LWAVE", "LORBIT", "NEDOS", "LVHAR", "LVTOT", "LELF", "LOPTICS",
    "LEPSILON", "LCALCEPS", "LATTICE_CONSTRAINTS", "SYSTEM", "IMAGES", "SPRING",
    "SMASS", "TEBEG", "TEEND", "MDALGO", "EFIELD",
    "NWRITE", "LREAL_COMPAT",
}

# A finite-difference deck (IBRION 5/6) can stop with these set, so a fix to another
# phase never adds or changes them there; a removal still carries.
_NOT_INTO_FINITE_DIFFERENCES = {"NCORE", "NPAR"}

# The dipole correction describes the slab and works as one setting: carried whole or
# not at all (IDIPOL without LDIPOL, or a centre without a direction, is another setup).
_DIPOLE = ("DIPOL", "IDIPOL", "LDIPOL")


def _ibrion(tags: Dict[str, Tuple[str, str]]) -> Optional[int]:
    """IBRION as VASP reads it: the first token (``5 finite differences`` is 5)."""
    try:
        return int(tags["IBRION"][0].split()[0])
    except (KeyError, IndexError, ValueError):
        return None


_TAG = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _statements(incar: str) -> List[List[str]]:
    """INCAR as lines of statements (``A = 1; B = 2`` is one line, two statements);
    a trailing comment is kept as the line's last part."""
    out = []
    for raw in incar.splitlines():
        cut = min((i for i in (raw.find("#"), raw.find("!")) if i >= 0), default=-1)
        body, sep, comment = (raw[:cut], raw[cut], raw[cut + 1:]) if cut >= 0 else (raw, "", "")
        parts = body.split(";")
        if sep:
            parts.append(sep + comment)
        out.append(parts)
    return out


def _render(lines: List[List[str]]) -> str:
    rendered = []
    for parts in lines:
        stmts = [p.strip() for p in parts if p.strip() and not p.lstrip().startswith(("#", "!"))]
        comments = [p for p in parts if p.lstrip().startswith(("#", "!"))]
        if stmts or comments:
            rendered.append("; ".join(stmts) + ((" " if stmts else "") + comments[0].strip() if comments else ""))
    return "\n".join(rendered).rstrip("\n") + "\n"


def _tags(incar: str) -> Dict[str, Tuple[str, str]]:
    """{TAG: (value, original key spelling)} -- comments stripped, ``;`` split."""
    out: Dict[str, Tuple[str, str]] = {}
    for parts in _statements(incar):
        for part in parts:
            m = _TAG.match(part)
            if m and not part.lstrip().startswith(("#", "!")):
                out[m.group(1).upper()] = (" ".join(m.group(2).split()), m.group(1))
    return out


_TRUE, _FALSE = {"T", "TRUE", ".TRUE.", ".T."}, {"F", "FALSE", ".FALSE.", ".F."}


def _same(a: Optional[str], b: Optional[str]) -> bool:
    """Whether two INCAR values mean the same: ``400`` = ``400.0`` = ``4E2``,
    ``.TRUE.`` = ``T``, case ignored; anything else compared as text, token by token."""
    if a is None or b is None:
        return a is b
    ta, tb = a.upper().split(), b.upper().split()
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        if (x in _TRUE and y in _TRUE) or (x in _FALSE and y in _FALSE):
            continue
        try:
            if float(x.replace("D", "E")) == float(y.replace("D", "E")):
                continue
        except ValueError:
            pass
        return False
    return True


def _set_tag(incar: str, key: str, value: Optional[str]) -> str:
    """Set ``key`` (or drop it when ``value`` is None) in every statement that holds
    it, keeping the other statements on a shared line; append when absent."""
    lines, done = _statements(incar), False
    for parts in lines:
        for i, part in enumerate(parts):
            m = _TAG.match(part)
            if m and m.group(1).upper() == key and not part.lstrip().startswith(("#", "!")):
                parts[i] = "" if (value is None or done) else f"{key} = {value}"
                done = done or value is not None
    if value is not None and not done:
        lines.append([f"{key} = {value}"])
    return _render(lines)


def carry_phase_fixes(generated: Dict[str, str], ran: Dict[str, str],
                      next_inputs: Dict[str, str]) -> Dict[str, Any]:
    """Apply to ``next_inputs`` the shared part of how a phase's deck changed
    between ``generated`` and what it last ``ran``.

    A change carries only where the next phase holds what this phase was
    GENERATED with (the same tag value, or an identical file): a value the next
    phase was generated with on purpose (a tighter EDIFF for a frequency run,
    tetrahedron smearing for a DOS) is its own and stays. NCORE/NPAR are never
    added to or changed in a finite-difference deck (IBRION 5/6), only removed.
    LDIPOL/IDIPOL/DIPOL carry together or not at all: not where the next phase
    has its own value for any of them, or an EFIELD.

    Returns ``{"input_files": <next phase's files>, "carried": [...], "kept": [...]}``
    where ``carried`` describes each change applied and ``kept`` each change
    left out (phase-defining tags, the next phase's own values, files the
    phases did not share).
    """
    nxt = dict(next_inputs or {})
    carried: List[str] = []
    kept: List[str] = []
    for name, old in (generated or {}).items():
        new = (ran or {}).get(name)
        if new is None or new == old:
            continue
        if name.upper() == "INCAR" and "INCAR" in nxt:
            g, r, n = _tags(old), _tags(new), _tags(nxt["INCAR"])
            value = lambda tags, k: tags.get(k, (None,))[0]
            dipole_ok = ("EFIELD" not in n
                         and all(_same(value(n, k), value(g, k)) for k in _DIPOLE))
            for key in sorted(set(g) | set(r)):
                before = g.get(key, (None,))[0]
                after = r.get(key, (None,))[0]
                if _same(before, after):
                    continue
                if key in PHASE_TAGS:
                    kept.append(f"INCAR {key} (phase-defining)")
                    continue
                if key == "DIPOL" and after is None and "IDIPOL" in r:
                    kept.append("INCAR DIPOL (the correction is still on: its centre stays)")
                    continue
                if key in _DIPOLE and not dipole_ok:
                    kept.append(f"INCAR {key} (the next phase's own dipole setting)")
                    continue
                if not _same(n.get(key, (None,))[0], before):
                    kept.append(f"INCAR {key} (the next phase's own value)")
                    continue
                if (key in _NOT_INTO_FINITE_DIFFERENCES and after is not None
                        and _ibrion(n) in (5, 6)):
                    kept.append(f"INCAR {key} (not for a finite-difference run)")
                    continue
                nxt["INCAR"] = _set_tag(nxt["INCAR"], key, after)
                carried.append(f"INCAR {key} removed" if after is None else
                               f"INCAR {key} {before if before is not None else '(unset)'} -> {after}")
        elif name in nxt and nxt[name] == old:
            nxt[name] = new          # the phases began with the same file: keep them the same
            carried.append(f"{name} (as fixed)")
        else:
            kept.append(f"{name} (not shared with the next phase)")
    if any(" IDIPOL " in c or " LDIPOL " in c for c in carried):
        from .vasp_dipole import complete_inputs      # it needs a centre there too
        nxt, added = complete_inputs(nxt, structure=(ran or {}).get("POSCAR"))
        carried += added
    return {"input_files": nxt, "carried": carried, "kept": kept}


TOOL_SPECS = [
    ToolSpec(
        name="carry_phase_fixes",
        description=(
            "Carry the shared part of a critic's fix to one phase of a chained VASP "
            "run (relax -> property) into the next phase's deck: changed INCAR tags "
            "except phase-defining ones (IBRION, ISIF, NSW, POTIM, ...), and files "
            "both phases began with identical copies of (e.g. KPOINTS)."
        ),
        parameters={
            "generated": {"type": "object", "description": "The phase's deck as generated {filename: contents}."},
            "ran": {"type": "object", "description": "The same files as the phase last ran them."},
            "next_inputs": {"type": "object", "description": "The next phase's deck {filename: contents}."},
        },
        required=["generated", "ran", "next_inputs"],
        signature="carry_phase_fixes(generated: dict, ran: dict, next_inputs: dict) -> dict",
        import_line="from scilink.skills.periodic_dft.vasp.vasp_phases import carry_phase_fixes",
        agents=["simulation"],
        returns="dict with input_files (the next phase's deck), carried and kept (descriptions).",
    ),
]
