"""Build an OpenFF Interchange (the engine-neutral parameterized system) from a
packed box of component molecules.

This is the OpenFF force-field backend's load-bearing callable: given the
per-component chemistry (SMILES + counts, in coordinate-file order) and the
packed coordinates, it parameterizes the system with a SMIRNOFF force field
(its own library charges where it has them, e.g. water; NAGL otherwise) and
serializes an Interchange. An MD engine's ``write_md_inputs`` then exports it natively (``to_lammps`` / ``to_gromacs`` / ``to_openmm``).

NAGL (OpenFF's graph-net AM1-BCC surrogate) charges the species the force field
has no charges for, so this path needs no AmberTools/OpenEye.

Heavy deps (openff-toolkit, openff-interchange, openff-nagl) are imported lazily
and gated behind the ``scilink[ff]`` extra.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from ..._shared._spec import ToolSpec

_FF_EXTRA_HINT = (
    "OpenFF force-field parameterization requires the OpenFF stack, which is "
    "conda-forge only (not pip):  conda install -c conda-forge openff-toolkit "
    "openff-interchange openff-nagl openff-nagl-models parmed rdkit"
)

# OpenFF's released NAGL AM1-BCC surrogate model — partial charges without QM.
_DEFAULT_NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"

# vdW supplement for metal cations Sage does not cover (auto-included). See the
# file header for provenance; the completeness gate backstops anything not here.
_ION_VDW_OFFXML = os.path.join(os.path.dirname(__file__), "metal_ion_vdw.offxml")


def _read_coordinates(coordinates_file: str):
    """Return (positions_angstrom, box_lengths_angstrom_or_None, n_atoms) from a
    structure file, via ASE (handles extxyz / pdb / ...)."""
    from ase.io import read as ase_read
    atoms = ase_read(coordinates_file)
    pos = atoms.get_positions()  # Angstrom
    box = None
    if bool(atoms.pbc.all()) and atoms.cell.rank == 3:
        import numpy as np
        cell = np.asarray(atoms.cell)
        edge = np.diag(cell)
        # relative to the box: rounding noise passes, a 0.1 degree tilt does not
        if edge.min() <= 0 or abs(cell - np.diag(edge)).max() > 5e-4 * edge.min():
            # taking only the lengths would change the volume and the periodic
            # images without a word
            raise ValueError(
                f"build_interchange: the cell of {coordinates_file} is not an "
                "axis-aligned orthorhombic box (a along x, b along y, c along z); "
                f"got lengths {atoms.cell.lengths().round(3).tolist()} and angles "
                f"{atoms.cell.angles().round(2).tolist()}. Rebuild the structure in "
                "an orthorhombic cell."
            )
        box = np.diag(cell).tolist()  # orthorhombic lengths, Angstrom
    return pos, box, atoms.get_chemical_symbols()


# Valence electrons of the p-block by atomic number (He excluded).
_P_BLOCK = {z: v for first, width in ((5, 6), (13, 6), (31, 6), (49, 6), (81, 6))
            for z, v in zip(range(first, first + width), range(3, 9))}


def _refuse_hypervalent(mol, name: str) -> None:
    """Refuse a molecule with a main-group centre of steric number above 4.

    A SMIRNOFF harmonic angle holds ONE equilibrium value per SMIRKS. A centre
    with more than four electron domains (neighbours + lone pairs: PF6-, PF5,
    SF4, ...) needs at least two values between identical ligands (90 and 180
    degrees in an octahedron), so it relaxes to a wrong shape while the run looks
    normal (PF6- becomes a trigonal prism). Judged from the molecular graph, so
    the input geometry does not matter.
    """
    for atom in mol.atoms:
        valence = _P_BLOCK.get(atom.atomic_number)
        bonds = list(atom.bonds)
        if valence is None or not bonds:
            continue
        free = valence - int(atom.formal_charge.m) - sum(b.bond_order for b in bonds)
        steric = len(bonds) + max(0.0, free / 2.0)
        if steric > 4:
            raise ValueError(
                f"build_interchange: {name!r} ({mol.to_smiles(explicit_hydrogens=False)}) "
                f"has a {atom.symbol} centre with {len(bonds)} neighbours and "
                f"{max(0.0, free / 2.0):g} lone pair(s). SMIRNOFF angles hold one "
                "value per angle type and cannot describe the shape of such a centre "
                "(PF6- becomes a trigonal prism instead of an octahedron), so a run "
                "would look normal and be wrong. Use a machine-learning potential or a "
                "force field made for this species. Do not set every angle to 90 "
                "degrees: that does not restore the shape either."
            )


# A drawn bond longer than this many times the sum of covalent radii means the
# SMILES atom is not the coordinate atom at that position (a stretched but intact
# molecule stays well below it).
_MAX_BOND_RATIO = 1.5


def _check_atom_order(name: str, mol, count: int, first: int, symbols, positions,
                      box) -> None:
    """Refuse a component whose SMILES atom order is not the coordinate order.

    The topology is laid on the coordinates BY POSITION, so each molecule's atoms
    must be listed as the SMILES lists them (the atoms it writes, in order -- an
    explicit [H] counts as written -- then the implicit hydrogens). A mismatch puts bonds and charges on the wrong atoms silently.
    """
    import numpy as np
    from ase.data import atomic_numbers, covalent_radii
    n = mol.n_atoms
    want = [a.symbol for a in mol.atoms]
    for k in range(count):
        got = list(symbols[first + k * n: first + (k + 1) * n])
        if got != want:
            raise ValueError(
                f"build_interchange: {name!r} molecule {k + 1} of {count} (atoms "
                f"{first + k * n + 1}-{first + (k + 1) * n} of the coordinate file) "
                f"lists {' '.join(got)}, but its SMILES order is {' '.join(want)}. "
                "List the atoms of each molecule in the SMILES order, or rewrite the "
                "SMILES so its order matches the coordinates."
            )
    if not count or not mol.n_bonds:
        return
    xyz = np.asarray(positions)[first: first + count * n].reshape(count, n, 3)
    i = np.array([b.atom1_index for b in mol.bonds])
    j = np.array([b.atom2_index for b in mol.bonds])
    d = xyz[:, i] - xyz[:, j]
    if box is not None:
        d -= np.asarray(box) * np.round(d / np.asarray(box))
    r = np.array([covalent_radii[atomic_numbers[el]] for el in want])
    ratio = np.linalg.norm(d, axis=2) / (r[i] + r[j])
    if ratio.max() > _MAX_BOND_RATIO:
        k, b = np.unravel_index(ratio.argmax(), ratio.shape)
        raise ValueError(
            f"build_interchange: {name!r} molecule {k + 1} of {count}: the SMILES bond "
            f"{want[i[b]]}{i[b] + 1}-{want[j[b]]}{j[b] + 1} is "
            f"{np.linalg.norm(d[k, b]):.2f} A long in the coordinates. The elements "
            "agree but the atoms are not in SMILES order (or the molecule is broken). "
            "List the atoms of each molecule in the SMILES order."
        )


def _has_library_charges(ff, mol) -> bool:
    """Whether the force field's own LibraryCharges cover every atom of ``mol``."""
    if "LibraryCharges" not in ff.registered_parameter_handlers:
        return False
    matches = ff["LibraryCharges"].find_matches(mol.to_topology())
    return {i for key in matches for i in key} >= set(range(mol.n_atoms))


def _assert_fully_parameterized(interchange, n_atoms: int,
                                atom_provenance: List[tuple]) -> None:
    """Raise if any atom lacks a Lennard-Jones (vdW) term.

    A missing vdW term is the silent failure mode of ``create_interchange`` for
    chemistry the force field does not cover (notably divalent metal cations):
    the call succeeds but the atom is a zero-repulsion point charge. We treat an
    atom as parameterized only if it maps to a vdW potential with positive sigma.
    ``atom_provenance`` is the per-atom ``(component_name, element)`` list in
    topology order, used to name offenders.
    """
    vdw = interchange.collections.get("vdW")
    covered = set()
    if vdw is not None:
        for tkey, pkey in vdw.key_map.items():
            sigma = vdw.potentials[pkey].parameters.get("sigma")
            if sigma is not None and float(sigma.m) > 0:
                covered.update(tkey.atom_indices)

    missing = [i for i in range(n_atoms) if i not in covered]
    if not missing:
        return

    # Summarize offenders by (component, element) rather than dumping indices.
    offenders = sorted({atom_provenance[i] for i in missing
                        if i < len(atom_provenance)})
    detail = ", ".join(f"{comp} ({el})" for comp, el in offenders) or "unknown atoms"
    raise ValueError(
        f"build_interchange: {len(missing)} atom(s) received no Lennard-Jones "
        f"parameters and would be unphysical point charges: {detail}. The force "
        "field does not cover this chemistry (commonly a divalent/transition-"
        "metal cation). Add its vdW to the ion supplement "
        "(force_field/openff/metal_ion_vdw.offxml), pass a force field that "
        "covers it via extra_force_fields, or use a backend (e.g. amber) that does."
    )


def build_interchange(components: List[Dict[str, Any]],
                      coordinates_file: str,
                      working_dir: str = ".",
                      force_field: str = "openff-2.2.0.offxml",
                      extra_force_fields: List[str] | None = None,
                      nagl_model: str = _DEFAULT_NAGL_MODEL) -> Dict[str, Any]:
    """Parameterize a packed box into a serialized OpenFF Interchange.

    Parameters
    ----------
    components:
        Per-species ``{"name", "smiles", "count"}`` in the SAME order the species
        appear in ``coordinates_file`` (load-bearing — the topology aligns
        atom-by-atom with the coordinates).
    coordinates_file:
        Packed-box coordinates (e.g. ``.extxyz``) with cell + PBC.
    working_dir:
        Directory to write the serialized Interchange JSON into.
    force_field, extra_force_fields:
        SMIRNOFF force-field file(s). ``force_field`` is the base (Sage); pass
        e.g. a water/ion model via ``extra_force_fields`` when needed.
    nagl_model:
        NAGL model file, for the species the force field has no charges for.

    Returns
    -------
    dict with ``interchange_path`` (serialized Interchange JSON), ``n_atoms``,
    ``total_charge``, ``warnings``.
    """
    try:
        from openff.toolkit import ForceField, Molecule, Topology
        from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
        from openff.units import unit
    except ImportError as e:
        raise ImportError(f"{_FF_EXTRA_HINT}\n(original error: {e})") from e

    if not components:
        raise ValueError("build_interchange: no components supplied")

    # Base Sage + the bundled metal-ion vdW supplement (adds parameters for
    # cations Sage lacks; matches nothing in an organic-only system) + caller
    # extras (e.g. a water model).
    ff_files = [force_field, _ION_VDW_OFFXML] + list(extra_force_fields or [])
    ff = ForceField(*ff_files)

    positions, box, symbols = _read_coordinates(coordinates_file)
    n_coords = len(symbols)
    warnings: List[str] = []
    nagl = None
    species = []          # (name, mol, count) in coordinate-file order
    charged_unique = []   # preset-charge Molecules (for charge_from_molecules)
    molecules_in_order = []  # count copies per component, in coordinate-file order
    atom_provenance = []  # per-atom (component_name, element) in topology order
    total_charge = 0.0
    for comp in components:
        smiles, count = comp["smiles"], int(comp["count"])
        name = comp.get("name", smiles)
        mol = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
        _refuse_hypervalent(mol, name)
        if _has_library_charges(ff, mol):
            # charge_from_molecules overrides the force field, so a species listed
            # there loses its own charges (water became NAGL-charged, -0.785
            # instead of TIP3P's -0.834). Leave these to the force field.
            pass
        elif mol.n_atoms == 1:
            # Monatomic ion the force field has no charge for: the charge IS the
            # formal charge. NAGL (a graph-net AM1-BCC surrogate for organics)
            # cannot run on a lone metal/ion atom and would reject the element.
            mol.partial_charges = unit.Quantity(
                [float(mol.total_charge.m)], unit.elementary_charge)
            charged_unique.append(mol)
        else:
            if sorted(a.symbol for a in mol.atoms) == ["H", "H", "O"]:
                warnings.append(
                    f"{name!r}: the force field ({', '.join(map(os.path.basename, ff_files))}) "
                    "has no water charges, so water is charged with NAGL, which is not "
                    "a water model (density several percent low). Add a water model "
                    "via extra_force_fields, e.g. tip3p.offxml.")
            nagl = nagl or NAGLToolkitWrapper()
            mol.assign_partial_charges(nagl_model, toolkit_registry=nagl)
            charged_unique.append(mol)
        species.append((name, mol, count))
        total_charge += float(mol.total_charge.m) * count
        elements = [atom.symbol for atom in mol.atoms]
        for _ in range(count):
            molecules_in_order.append(Molecule(mol))
            atom_provenance.extend((name, el) for el in elements)

    topology = Topology.from_molecules(molecules_in_order)

    if topology.n_atoms != n_coords:
        raise ValueError(
            f"build_interchange: topology has {topology.n_atoms} atoms but "
            f"{coordinates_file} has {n_coords}. The components manifest "
            "(SMILES/counts/order) must match the packed coordinates exactly."
        )
    if box is None:
        raise ValueError(
            f"build_interchange: {coordinates_file} has no periodic cell; a "
            "periodic box is required (LAMMPS/GROMACS electrostatics use PME)."
        )
    first = 0
    for name, mol, count in species:
        _check_atom_order(name, mol, count, first, symbols, positions, box)
        first += mol.n_atoms * count
    topology.box_vectors = unit.Quantity(
        [[box[0], 0, 0], [0, box[1], 0], [0, 0, box[2]]], unit.angstrom
    )

    interchange = ff.create_interchange(topology, charge_from_molecules=charged_unique)
    interchange.positions = unit.Quantity(positions, unit.angstrom)

    # Completeness gate: create_interchange silently leaves unsupported atoms
    # (e.g. a divalent metal Sage has no vdW for) with NO Lennard-Jones term —
    # a zero-repulsion point charge that collapses into its neighbours. Refuse to
    # emit such a system; name the offending species so the fix is actionable
    # (add its parameters to the ion supplement, or use a backend that covers it).
    _assert_fully_parameterized(interchange, topology.n_atoms, atom_provenance)

    if abs(total_charge) > 0.01:
        warnings.append(
            f"The system carries a net charge of {total_charge:+g} e (from the "
            "manifest's formal charges); a periodic electrostatics solver adds a "
            "neutralizing background. Check the ion counts if this is not intended.")

    os.makedirs(working_dir, exist_ok=True)
    out = os.path.join(working_dir, "system_interchange.json")
    # OpenFF Interchange (>=0.5, pydantic v2) serializes via model_dump_json;
    # the engine writer reloads with Interchange.model_validate_json. Both run in
    # the same [ff] env, so the round-trip is version-safe.
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(interchange.model_dump_json())

    return {
        "interchange_path": out,
        "n_atoms": int(topology.n_atoms),
        "total_charge": round(total_charge, 4),
        "warnings": warnings,
    }


TOOL_SPEC = ToolSpec(
    name="build_interchange",
    description=(
        "Parameterize a packed box of component molecules (SMILES + counts, in "
        "coordinate order) with a SMIRNOFF force field (its own charges where it "
        "has them, e.g. water; NAGL otherwise), and serialize an engine-neutral "
        "OpenFF Interchange. The MD engine then exports it natively via "
        "write_md_inputs. Refuses hypervalent species (PF6-, ...), atoms not in "
        "SMILES order, and non-orthorhombic cells."
    ),
    parameters={
        "components": {"type": "list",
                       "description": ("[{name, smiles, count}] in coordinate-file order; the "
                                       "atoms of each molecule in the SMILES order")},
        "coordinates_file": {"type": "string",
                             "description": ("packed-box coordinates (extxyz/pdb), axis-aligned "
                                             "orthorhombic cell + PBC")},
        "working_dir": {"type": "string", "description": "where to write the Interchange JSON"},
        "force_field": {"type": "string", "description": "base SMIRNOFF .offxml (default Sage)"},
        "extra_force_fields": {"type": "list",
                               "description": "additional .offxml (e.g. another water model)"},
        "nagl_model": {"type": "string",
                       "description": ("NAGL graph-net charge model for species the force "
                                       "field has no charges for "
                                       "(default openff-gnn-am1bcc-1.0.0.pt); "
                                       "one released model today")},
    },
    required=["components", "coordinates_file"],
    signature=("build_interchange(components, coordinates_file, working_dir='.', "
               "force_field='openff-2.2.0.offxml', extra_force_fields=None, "
               "nagl_model='openff-gnn-am1bcc-1.0.0.pt') -> dict"),
    import_line="from scilink.skills.force_field.openff.build_interchange import build_interchange",
    agents=["simulation"],
    returns="dict with interchange_path, n_atoms, total_charge, warnings",
)
