"""Tests for the NWChem deterministic critic hook (``snapshot_run``).

Spec shape, empty/missing folders, and one real single point; the reader on
many real outputs is in ``test_nwchem_reader.py``.
"""

from pathlib import Path

import pytest

from scilink.skills.molecular_qc.nwchem.nwchem_output import snapshot_run, TOOL_SPEC

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "nwchem"


# ── Layer 1: spec + import (no cclib, no fixture) ──────────────────

def test_tool_spec_shape():
    assert TOOL_SPEC.name == "snapshot_run"
    assert "simulation" in TOOL_SPEC.agents
    assert "output_dir" in TOOL_SPEC.parameters
    assert TOOL_SPEC.required == ["output_dir"]
    # import_line must point back at this module so the registry can dispatch.
    assert TOOL_SPEC.import_line.endswith(
        "molecular_qc.nwchem.nwchem_output import snapshot_run"
    )


# ── Layer 2: graceful no-output handling (no cclib, no fixture) ─────

def test_snapshot_missing_dir():
    out = snapshot_run("/no/such/run/dir")
    assert out["status"] == "error"


def test_snapshot_empty_dir(tmp_path):
    out = snapshot_run(str(tmp_path))
    assert out["status"] == "ok"
    assert out["files_found"] == []
    assert out["convergence_status"] == "unknown"
    assert out["scf_energy"] is None


# ── Layer 3: real parse ────────────────────────────────────────────

def test_snapshot_real_output(tmp_path):
    (tmp_path / "run_stdout.log").write_text(
        (FIXTURE_DIR / "h2o_b3lyp_smoketest.out").read_text())
    out = snapshot_run(str(tmp_path))
    assert out["status"] == "ok"
    assert out["files_found"] == ["run_stdout.log"]
    assert out["scf_energy"] is not None
    assert out["convergence_status"] == "converged"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
