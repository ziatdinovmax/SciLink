---
description: OpenFF (SMIRNOFF) force-field parameterization for small organic molecules, solvents, ions, and electrolytes — produces an engine-neutral OpenFF Interchange (exports natively to LAMMPS / GROMACS / OpenMM). Charges from NAGL (no AmberTools / OpenEye needed).
---
## Overview

Parameterize a system of **SMILES-defined molecules** with an OpenFF SMIRNOFF
force field (the Sage line, `openff-2.x.offxml`) and emit an engine-neutral
**OpenFF Interchange** — the canonical parameterized system that exports natively
to LAMMPS, GROMACS, and OpenMM. This is the preferred backend for small organic
molecules, solvents, ions, and **liquid electrolytes** (carbonates, glymes,
Li/Na salts), where the chemistry is well-defined by SMILES.

Use OpenFF when the components are small molecules / ions with clear SMILES. For
**proteins, nucleic acids, and lipids** prefer the `amber` backend (ff19SB /
GAFF via tleap). OpenFF does not describe **metals, oxides, or reactive
systems** — those are not classical small-molecule force fields.

Charges: a species the force field has its own charges for (water, the common
monovalent ions) keeps them; the rest come from **NAGL** (OpenFF's graph-net
AM1-BCC surrogate), so this path needs no AmberTools or OpenEye.

## Planning

1. **Components.** Identify each species and its count as SMILES — e.g. water
   `O`, Na⁺ `[Na+]`, Cl⁻ `[Cl-]`, ethylene carbonate `C1COC(=O)O1`, TFSI⁻
   `FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F`. The component **order and counts, and
   the atom order inside each molecule, must match the packed coordinate file
   exactly** (the parameterized topology aligns atom-by-atom with the coordinates:
   the atoms the SMILES writes, in order — an explicit `[H]` counts as written — then
   the implicit hydrogens). A mismatch is refused.
   **Hypervalent centres are refused** (more than four neighbours + lone pairs:
   PF₆⁻, PF₅, SF₄, …): one angle value per type cannot hold their shape (PF₆⁻
   becomes a trigonal prism). Use an MLIP or a force field made for the species.
2. **Force field.** Default to the latest Sage (`openff-2.2.0.offxml`). It carries
   TIP3P **water** (charges, vdW, rigid geometry), so water needs nothing extra;
   for another rigid 3-site model add its file (e.g. `spce.offxml`). A force field
   without a water model (the `_no_water` files) needs one. Sage ships vdW for the
   common monovalent ions (Na⁺, K⁺, Li⁺, Cl⁻, …); **divalent / transition-metal
   cations** (Zn²⁺, Mg²⁺, Ca²⁺, …) it does not, and `build_interchange` auto-
   includes a bundled metal-ion vdW supplement (Li–Merz 12-6) for those — no
   action needed. A cation not in that supplement is caught by the completeness
   gate (below); extend the supplement or pass parameters via `extra_force_fields`.
3. **Periodicity.** A **periodic box is required** — LAMMPS/GROMACS
   electrostatics use PME, which an in-vacuum system cannot express. The packed
   box from structure generation supplies the cell.
4. **Charges.** The force field's own where it has them, NAGL otherwise (no QM).
   Reserve AM1-BCC (AmberTools) only when a
   specific published charge set must be reproduced.

## Implementation

Use the `build_interchange` tool — do not hand-write OpenFF code. It takes the
component manifest (SMILES + counts, in coordinate order) and the packed
coordinates, parameterizes each component, assigns charges (the force field's
own, else NAGL), builds the periodic topology aligned to the coordinates (with
atom-count, element-order and bond-length cross-checks),
and serializes an Interchange:

```python
build_interchange(
    components=[{"name": "water", "smiles": "O", "count": 500},
                {"name": "Na+", "smiles": "[Na+]", "count": 9},
                {"name": "Cl-", "smiles": "[Cl-]", "count": 9}],
    coordinates_file="structure.extxyz",        # packed orthorhombic box, with PBC
)  # -> {"interchange_path": ".../system_interchange.json", "n_atoms", "total_charge",
   #     "warnings"}
```

The returned Interchange is engine-neutral; the MD engine's `write_md_inputs`
tool exports it (LAMMPS data file, etc.). Do **not** write engine input files
here — that is the engine skill's job.

## Interpretation

- `UnassignedValenceError` / "no parameters assigned": the SMILES has chemistry
  the force field does not cover (wrong/incomplete SMILES, an ion or metal Sage
  lacks). Fix the SMILES or add the right force-field file (water/ion model).
- "received no Lennard-Jones parameters and would be unphysical point charges":
  the completeness gate fired — a species (named in the message) got no vdW.
  Almost always a metal cation outside the bundled supplement; add its vdW to
  `metal_ion_vdw.offxml` or pass a covering force field. The build refuses to
  emit a half-parameterized system rather than producing silently wrong physics.
- Atom-count mismatch between topology and coordinates: the component manifest's
  SMILES/counts/order do not match the packed box — correct the manifest.
- "lists … but its SMILES order is …" / "SMILES bond … long": the atoms of a molecule
  are not in SMILES order in the coordinates — reorder them (positions unchanged) or
  rewrite the SMILES.
- "cannot describe the shape of such a centre": a hypervalent species (PF₆⁻, …); choose
  another method, no SMIRNOFF edit of one angle fixes it.
- "not an axis-aligned orthorhombic box": rebuild the structure in an orthorhombic cell.
- NAGL charge errors: the molecule is outside NAGL's organic training domain
  (e.g. an exotic ion); supply that species' charges another way.

## Validation

- The system is **net-neutral** when ions are present (`total_charge` ≈ 0; a net charge
  is warned about, not refused).
- `n_atoms` matches the coordinate file (the tool enforces this).
- Every component was typed (no unassigned parameters), and a periodic box is set.
