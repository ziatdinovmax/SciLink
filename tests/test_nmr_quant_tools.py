"""Offline tests for the quantitative-NMR tools of the nmr skill: amounts arithmetic, integration, relaxation
correction, the reference-mixture fitter and its knobs, and the skill's tool scoping. Synthetic spectra
with known answers; no LLM."""

from __future__ import annotations

import numpy as np
import pytest

from scilink.skills.curve_fitting.nmr.quant import integrate_regions, qnmr_amounts, relaxation_saturation
from scilink.skills.curve_fitting.nmr.refmix import fit_reference_mixture

X = np.linspace(10.0, 0.0, 8000)            # descending ppm, as stored by most spectrometers
DX = abs(X[1] - X[0])


def lor(x0, w=0.004, h=1.0):
    """Area-normalised Lorentzian (area independent of w; height h at the reference width 0.004 ppm)."""
    return h * (0.004 / w) * (w / 2) ** 2 / ((X - x0) ** 2 + (w / 2) ** 2)


def multiplet(x0, n, j_ppm, w=0.004, total=1.0):
    from math import comb
    k = np.array([comb(n - 1, i) for i in range(n)], float); k /= k.sum()
    pos = x0 + (np.arange(n) - (n - 1) / 2) * j_ppm
    return sum(total * kk * lor(p, w) for kk, p in zip(k, pos))


def area(y):
    return abs(np.trapezoid(y, X)) if hasattr(np, "trapezoid") else abs(np.trapz(y, X))


# Component A: CH3 triplet (3 H) at 1.20 + CH2 quartet (2 H) at 3.60. Component B: CH3 doublet (3 H) at 1.24
# + CH singlet (1 H) at 5.10. Heights scale with nucleus counts so per-nucleus areas are equal per molecule.
def ref_A(sA=(0.0, 0.0), w=0.004):
    return multiplet(1.20 + sA[0], 3, 0.012, w, 3.0) + multiplet(3.60 + sA[1], 4, 0.012, w, 2.0)


def ref_B(sB=(0.0, 0.0), w=0.004):
    return multiplet(1.24 + sB[0], 2, 0.012, w, 3.0) + lor(5.10 + sB[1], w, 1.0)


def mixture(fa, fb, sA=(0.0, 0.0), sB=(0.0, 0.0), w=0.004, noise=0.0, seed=0):
    y = fa * ref_A(sA, w) + fb * ref_B(sB, w)
    return y + np.random.default_rng(seed).normal(0, noise, X.size)


# ------------------------------------------------------------------ arithmetic
def test_qnmr_concentration_from_internal_standard():
    # standard 9 H at 1.0 mM; analyte CH3 integral 3x per-nucleus of standard -> 3 mM... per nucleus math
    std = {"integral": 9.0, "n_nuclei": 9, "concentration": 1.0}
    r = qnmr_amounts([{"component": "A", "integral": 6.0, "n_nuclei": 3, "label": "CH3"},
                      {"component": "A", "integral": 4.0, "n_nuclei": 2, "label": "CH2"}], standard=std)
    assert r["components"]["A"]["value"] == pytest.approx(2.0)
    assert r["components"]["A"]["relative_spread"] == pytest.approx(0.0)
    assert not r["flags"]


def test_qnmr_flags_disagreeing_signals_and_agree_tol_knob():
    sig = [{"component": "A", "integral": 3.0, "n_nuclei": 3, "label": "a"},
           {"component": "A", "integral": 1.12, "n_nuclei": 1, "label": "b"}]       # 12% high: overlapped
    assert qnmr_amounts(sig, mode="relative")["flags"]
    assert not qnmr_amounts(sig, mode="relative", agree_tol=0.2)["flags"]


def test_qnmr_purity_equation():
    # P = (Ix/Is)(Ns/Nx)(Mx/Ms)(ms/mx) Ps
    r = qnmr_amounts([{"component": "X", "integral": 2.0, "n_nuclei": 2, "mass": 10.0, "molar_mass": 200.0}],
                     standard={"integral": 1.0, "n_nuclei": 1, "mass": 5.0, "molar_mass": 100.0, "purity": 0.999},
                     mode="purity")
    assert r["components"]["X"]["value"] == pytest.approx(1.0 * 2.0 * 0.5 * 0.999)


def test_qnmr_saturation_factor_corrects_integral():
    sig = [{"component": "A", "integral": 0.9, "n_nuclei": 1}]
    r = qnmr_amounts(sig, mode="relative", saturation_factors={"A": 0.9})
    assert r["components"]["A"]["value"] == pytest.approx(1.0)


def test_relaxation_saturation_matches_analytic_and_flags():
    r = relaxation_saturation({"fast": 1.0, "slow": 10.0}, recycle_delay_s=5.0, acquisition_time_s=0.0)
    assert r["fractions"]["fast"] == pytest.approx(1 - np.exp(-5.0))
    assert r["fractions"]["slow"] == pytest.approx(1 - np.exp(-0.5))
    assert any("slow" in f for f in r["flags"]) and not any("fast:" in f for f in r["flags"])
    # smaller flip angle recovers more of its (smaller) equilibrium signal
    assert relaxation_saturation({"s": 10.0}, recycle_delay_s=5.0, flip_angle_deg=30)["fractions"]["s"] > r["fractions"]["slow"]


def test_integrate_regions_area_and_baseline_knob():
    y = ref_A() + 0.02                                        # constant offset baseline
    reg = {"CH2": (3.50, 3.70)}
    lin = integrate_regions(X, y, reg)["integrals"]["CH2"]["area"]
    raw = integrate_regions(X, y, reg, baseline="none")["integrals"]["CH2"]["area"]
    ref = integrate_regions(X, ref_A(), reg, baseline="none")["integrals"]["CH2"]["area"]
    assert abs(lin - ref) / ref < 0.05                         # local baseline removes the offset
    assert raw - ref == pytest.approx(0.02 * 0.2, rel=0.05)    # without it the offset is integrated


# ------------------------------------------------------------------ reference-mixture fit
REFS = {"A": (X, ref_A()), "B": (X, ref_B())}
NUC = {"A": 5, "B": 4}


def test_refmix_recovers_fractions_without_matrix_shifts():
    r = fit_reference_mixture(X, mixture(0.6, 0.4), REFS, reference_amounts={"A": 1.0, "B": 1.0})
    assert r["amounts"]["A"] == pytest.approx(0.6, rel=0.02)
    assert r["amounts"]["B"] == pytest.approx(0.4, rel=0.02)


def test_refmix_group_shifts_beat_rigid_template():
    # matrix effect: A's two groups move in opposite directions, B's CH3 moves onto A's CH3
    y = mixture(0.5, 0.5, sA=(+0.010, -0.015), sB=(-0.008, +0.004), noise=0.002)
    grp = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1}, max_shift_ppm=0.03)
    rig = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1}, max_shift_ppm=0.03, per_group=False)
    err = lambda r: max(abs(r["amounts"]["A"] - 0.5), abs(r["amounts"]["B"] - 0.5))
    assert err(grp) < 0.03
    assert err(rig) > 2 * err(grp)                             # the knob matters
    s = {g["group_ppm"][0] < 2: g["shift_ppm"] for g in grp["shifts"]["A"]}
    assert s[True] == pytest.approx(0.010, abs=0.002) and s[False] == pytest.approx(-0.015, abs=0.002)


def test_refmix_max_shift_bound_is_flagged():
    y = mixture(0.5, 0.5, sA=(0.0, -0.025))
    r = fit_reference_mixture(X, y, REFS, max_shift_ppm=0.01)
    assert any("at its bound" in f for f in r["flags"])
    r2 = fit_reference_mixture(X, y, REFS, max_shift_ppm=0.04)
    assert not any("at its bound" in f for f in r2["flags"])


def test_refmix_mole_fractions_from_nucleus_counts_with_arbitrary_reference_scaling():
    refs = {"A": (X, 7.3 * ref_A()), "B": (X, 0.21 * ref_B())}          # references on arbitrary scales
    r = fit_reference_mixture(X, mixture(0.3, 0.7), refs, reference_nuclei=NUC)
    assert r["mole_fractions"]["A"] == pytest.approx(0.3, abs=0.01)


def test_refmix_unmodelled_species_flagged_and_group_inconsistency():
    y = mixture(0.5, 0.5) + 0.5 * lor(3.605, 0.004)                     # impurity on A's CH2 group
    r = fit_reference_mixture(X, y, REFS)
    assert any("alone implies" in f for f in r["flags"])                 # CH2 group disagrees with CH3 group
    r_ex = fit_reference_mixture(X, y, REFS, exclude_regions=[(3.55, 3.65)], reference_amounts={"A": 1, "B": 1})
    assert r_ex["amounts"]["A"] == pytest.approx(0.5, rel=0.03)          # excluding the contaminated group fixes it


def test_refmix_linewidth_knobs():
    y = mixture(0.5, 0.5, w=0.008)                                       # mixture broader than references
    off = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1})
    on = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1}, broaden_max_ppm=0.01)
    assert on["fit_quality"]["peak_region_r2"] > off["fit_quality"]["peak_region_r2"]
    assert on["broadening_ppm"]["A"] == pytest.approx(0.004, abs=0.0015)
    # references broader than mixture: broaden_data_ppm brings both to a common width
    refs_b = {"A": (X, ref_A(w=0.008)), "B": (X, ref_B(w=0.008))}
    y2 = mixture(0.5, 0.5, w=0.004)
    r2 = fit_reference_mixture(X, y2, refs_b, reference_amounts={"A": 1, "B": 1}, broaden_data_ppm=0.004,
                               broaden_max_ppm=0.006)
    assert r2["amounts"]["A"] == pytest.approx(0.5, rel=0.05)


def test_refmix_reference_on_different_axis_is_interpolated():
    xr = np.linspace(0.0, 10.0, 12007)                                   # ascending, different sampling
    yr = np.interp(xr, X[::-1], ref_A()[::-1])
    r = fit_reference_mixture(X, mixture(0.4, 0.6), {"A": (xr, yr), "B": (X, ref_B())},
                              reference_amounts={"A": 1, "B": 1})
    assert r["amounts"]["A"] == pytest.approx(0.4, rel=0.03)


# ------------------------------------------------------------------ skill wiring
def test_skill_loads_and_tools_are_scoped_to_it():
    from scilink.skills.loader import load_skill
    from scilink.skills._shared._registry import get_tools_for
    sk = load_skill("nmr", domain="curve_fitting")
    assert sk.get("meta", {}).get("quality_gate", {}).get("metric") == "peak_region_r2"
    names = {t.name for t in get_tools_for("curve_fitting", ["nmr"])}
    assert {"fit_reference_mixture", "integrate_regions", "qnmr_amounts", "relaxation_saturation",
            "peak_region_r2", "fit_jcoupled_multiplet", "fit_multipeak_voigt", "fit_quad_ct"} <= names
    # not visible with another skill or with none
    assert "fit_reference_mixture" not in {t.name for t in get_tools_for("curve_fitting", ["nmr_relaxation"])}
    assert "fit_reference_mixture" not in {t.name for t in get_tools_for("curve_fitting", None)}


def test_every_new_tool_resolves_to_a_callable():
    from scilink.skills._shared._registry import get_tool_function
    for n in ("fit_reference_mixture", "integrate_regions", "qnmr_amounts", "relaxation_saturation"):
        assert callable(get_tool_function(n, ["nmr"]))


def test_refmix_global_alignment_knob_recovers_whole_reference_offset():
    # references referenced differently from the mixture: every line of A is 0.05 ppm off (> max_shift_ppm)
    y = mixture(0.3, 0.7, sA=(0.05, 0.05))
    d = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1})
    assert any("at its bound" in f for f in d["flags"])                 # defaults say what is wrong
    g = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1}, global_shift_ppm=0.1)
    assert g["amounts"]["A"] == pytest.approx(0.3, rel=0.03)
    assert g["global_shifts_ppm"]["A"] == pytest.approx(0.05, abs=0.01)    # coarse pre-alignment; groups refine
    assert abs(d["amounts"]["A"] - 0.3) > abs(g["amounts"]["A"] - 0.3)


def test_refmix_sharp_lines_are_not_stepped_over():
    # high-field-like lines (FWHM 0.0012 ppm, ~10 points) shifted by an amount between coarse grid points
    w = 0.0012
    refs = {"A": (X, ref_A(w=w)), "B": (X, ref_B(w=w))}
    y = mixture(0.5, 0.5, sA=(0.0137, -0.0091), sB=(0.0063, 0.0), w=w)
    r = fit_reference_mixture(X, y, refs, reference_amounts={"A": 1, "B": 1})
    assert r["amounts"]["A"] == pytest.approx(0.5, rel=0.03) and r["amounts"]["B"] == pytest.approx(0.5, rel=0.03)


def test_refmix_reports_ambiguous_swapped_assignments():
    # two components with one line each, 0.02 ppm apart, within max_shift of each other: swapping their
    # positions fits identically but swaps the amounts -> must be flagged with the range, not silently picked
    refs = {"P": (X, lor(2.000)), "Q": (X, lor(2.020))}
    y = 0.7 * lor(2.005) + 0.3 * lor(2.025)                # both moved +0.005; the swap needs +0.025 / -0.015: admissible
    r = fit_reference_mixture(X, y, refs, reference_amounts={"P": 1, "Q": 1}, max_shift_ppm=0.03)
    assert any(f.startswith("AMBIGUOUS") for f in r["flags"])
    lo, hi = r["amount_ranges"]["P"]
    assert lo <= 0.3 + 0.02 and hi >= 0.7 - 0.02                 # the range spans both admissible answers
    # with a physically justified tighter shift bound only one assignment remains
    r2 = fit_reference_mixture(X, y, refs, reference_amounts={"P": 1, "Q": 1}, max_shift_ppm=0.01)
    assert not any(f.startswith("AMBIGUOUS") for f in r2["flags"])
    assert r2["amounts"]["P"] == pytest.approx(0.7, rel=0.03)


def test_refmix_no_ambiguity_flag_when_isolated_groups_pin_the_amounts():
    y = mixture(0.5, 0.5, sA=(+0.010, -0.015), sB=(-0.008, +0.004), noise=0.002)
    r = fit_reference_mixture(X, y, REFS, reference_amounts={"A": 1, "B": 1})
    assert not any(f.startswith("AMBIGUOUS") for f in r["flags"])
