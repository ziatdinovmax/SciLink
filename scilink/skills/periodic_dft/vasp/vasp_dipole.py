"""VASP hook: give a dipole-corrected deck the centre it needs.

IDIPOL / LDIPOL use the centre DIPOL. Left out, VASP guesses it from the charge
density, which its manual calls reliable for orthorhombic cells. On a hexagonal
Pt(111) + CO slab every run without DIPOL lost the SCF (energies jumping by
10^2 - 10^5 eV), and the same deck with the slab's centre of mass ran cleanly.
A value the deck already sets is never changed.
"""
from __future__ import annotations

from io import StringIO
from typing import Any, Dict, List, Optional, Tuple

from ..._shared._spec import ToolSpec
from .vasp_phases import _tags

_MIN_VACUUM_A = 5.0      # without a gap along the axis there is no slab centre
_MIN_CLEARANCE_A = 2.0   # the correction's jump (half a cell from DIPOL) stays this far from atoms


def _centre(frac, masses, length_A: float) -> Optional[float]:
    """Centre of mass along one lattice vector (fractional, 0-1), unwrapped at the
    largest empty gap so a slab across the cell boundary is whole. The jump sits
    half a cell from the centre: if that would fall on or near atoms (a thick
    light layer on a heavy slab), the centre is taken from the middle of the gap
    instead. None when no gap is wide enough to be vacuum."""
    import numpy as np
    f = np.mod(np.asarray(frac, dtype=float), 1.0)
    order = np.sort(f)
    gaps = np.append(np.diff(order), order[0] + 1.0 - order[-1])
    k = int(gaps.argmax())
    if gaps[k] * length_A < _MIN_VACUUM_A:
        return None
    start = order[(k + 1) % len(order)]
    unwrapped = np.mod(f - start, 1.0)
    com = float(np.average(unwrapped, weights=masses))
    top = float(unwrapped.max())                  # atoms fill 0..top, vacuum top..1
    margin = _MIN_CLEARANCE_A / length_A
    if not top + margin <= com + 0.5 <= 1.0 - margin:
        com = (top + 1.0) / 2.0 - 0.5
    return float(np.mod(start + com, 1.0))


def complete_inputs(input_files: Dict[str, str],
                    structure: Optional[str] = None) -> Tuple[Dict[str, str], List[str]]:
    """Add ``DIPOL`` (fractional centre of mass) to an INCAR that sets IDIPOL 1-4
    without it.

    Args:
        input_files: the deck, ``{filename: contents}``.
        structure: POSCAR text for a deck that has none of its own (a later phase).

    Returns:
        ``(files, added)``: the deck (unchanged when nothing applies) and one line
        per addition.
    """
    incar, poscar = input_files.get("INCAR"), input_files.get("POSCAR") or structure
    if not incar or not poscar:
        return input_files, []
    tags = _tags(incar)
    if "DIPOL" in tags or "IDIPOL" not in tags:
        return input_files, []
    try:
        axis = int(tags["IDIPOL"][0].split()[0])
    except (ValueError, IndexError):
        return input_files, []
    if axis not in (1, 2, 3, 4):
        return input_files, []

    import numpy as np
    from ase.io import read
    atoms = read(StringIO(poscar), format="vasp")
    frac = atoms.get_scaled_positions(wrap=True)
    cell = np.asarray(atoms.cell)
    recip = np.linalg.inv(cell).T
    centre = [0.5, 0.5, 0.5]
    for i in (range(3) if axis == 4 else [axis - 1]):
        spacing = 1.0 / np.linalg.norm(recip[i])           # height along the plane normal
        c = _centre(frac[:, i], atoms.get_masses(), spacing)
        if c is None:
            return input_files, []
        centre[i] = c
    line = "DIPOL = " + " ".join(f"{c:.4f}" for c in centre)
    files = dict(input_files)
    # first, so a continued ("\\") last line cannot swallow it
    files["INCAR"] = f"{line}   # added by SciLink: centre of the atoms, fractional\n" + incar
    return files, [f"added INCAR {line} (the correction is on and no centre was given)"]


TOOL_SPECS = [
    ToolSpec(
        name="complete_inputs",
        description=(
            "Fill in a setting a VASP deck needs and can be computed exactly: DIPOL "
            "(the slab's fractional centre of mass) when IDIPOL is set without it."
        ),
        parameters={
            "input_files": {"type": "object", "description": "The deck {filename: contents}."},
            "structure": {"type": "string", "description": "POSCAR text, if the deck has none."},
        },
        required=["input_files"],
        signature="complete_inputs(input_files: dict, structure: str = None) -> tuple",
        import_line="from scilink.skills.periodic_dft.vasp.vasp_dipole import complete_inputs",
        agents=["simulation"],
        returns="(files, added): the deck and a description of each addition.",
    ),
]
