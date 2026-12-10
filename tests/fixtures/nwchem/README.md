# NWChem output fixtures

Real NWChem output captured so parsers are tested against actual module wording,
not a guessed format.

- `h2o_b3lyp_smoketest.out` — DFT single point (read by the `snapshot_run` test in `tests/test_molecular_qc_output.py`).
- `h2o_tce_ccsdt_7.2.3.out` — excerpt, TCE CCSD(T) (`CCSD(T) total energy /
  hartree = ...`).
- `h2o_direct_mp2_ccsdt_7.2.3.out` — excerpt, direct MP2 + classic CCSD(T)
  (`Total MP2 energy ...`, `Total CCSD(T) energy: ...`).

The two correlated excerpts were captured from NWChem 7.2.3 (water / 3-21G) on
Deception 2026-10-07 and drive the `read_convergence_observable` correlated-
energy tests in `tests/test_nwchem_convergence_hooks.py` — the two module
families write the total-energy line differently, and the sweep must read the
correlated total (MP2/CCSD(T)), not the SCF reference.

`*.log.xz` (read by `test_nwchem_reader.py`): `real_*` are completed SciLink runs
(NWChem 7.2.3); `v731_*` are short local runs (7.3.1) of failing and special cases.
Hostnames and paths are scrubbed and per-orbital listings removed. cclib is not needed.
