"""Quantitative NMR arithmetic: integrate signals, turn integrals into amounts, check relaxation.

qNMR rests on one relation: the integrated area of a signal is proportional to the number of nuclei that
give it, I_i ∝ N_i · n_i (nuclei per molecule × moles), provided every signal is fully relaxed and excited
uniformly. Everything here is that relation applied carefully:

* ``integrate_regions`` — integrals over chosen ppm ranges with a local linear baseline (from the region's
  edges) and an uncertainty estimate from the spectral noise.
* ``qnmr_amounts`` — integrals → concentrations, amounts, mole fractions or purity, against an internal or
  external standard or relative to each other; several signals per component are combined and their
  agreement is reported, because disagreement between a component's own signals is the most direct
  evidence of overlap or a wrong nucleus count.
* ``relaxation_saturation`` — the fraction of equilibrium signal recovered for given T1, recycle delay,
  acquisition time and flip angle, so incomplete relaxation can be corrected or flagged.

General: any nucleus and any calibration route. No sample-specific values.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..._shared._spec import ToolSpec

_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 renamed trapz


def _noise_sigma(y, x, noise_region):
    if noise_region is not None:
        lo, hi = sorted(noise_region)
        v = y[(x >= lo) & (x <= hi)]
    else:
        v = y
    d = np.diff(v)
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) if d.size > 3 else 0.0


def integrate_regions(
    ppm: Sequence[float],
    intensity: Sequence[float],
    regions: dict,
    *,
    baseline: str = "local_linear",
    edge_ppm: Optional[float] = None,
    noise_region: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Integrate named ppm regions of a 1D spectrum.

    regions: {label: (ppm_lo, ppm_hi)}. baseline: 'local_linear' (straight line between the mean intensity
    of a short window at each edge), 'none' (the spectrum is already baseline-corrected) or 'zero_mean_edges'
    (subtract the mean of both edge windows as a constant).
    """
    x = np.asarray(ppm, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if baseline not in ("local_linear", "none", "zero_mean_edges"):
        raise ValueError("baseline must be 'local_linear', 'none' or 'zero_mean_edges'")
    o = np.argsort(x); x, y = x[o], y[o]
    dx = float(np.median(np.diff(x)))
    sigma = _noise_sigma(y, x, noise_region)
    out, flags = {}, []
    for lab, (a, b) in regions.items():
        lo, hi = sorted((float(a), float(b)))
        m = (x >= lo) & (x <= hi)
        if m.sum() < 3:
            raise ValueError(f"region {lab!r} ({lo}-{hi} ppm) has fewer than 3 points")
        xs, ys = x[m], y[m].copy()
        e = edge_ppm if edge_ppm is not None else max(3 * dx, 0.05 * (hi - lo))
        ne = max(2, int(round(e / dx)))
        if baseline == "local_linear":
            y0, y1 = float(np.mean(ys[:ne])), float(np.mean(ys[-ne:]))
            bl = y0 + (y1 - y0) * (xs - xs[0]) / max(xs[-1] - xs[0], 1e-12)
        elif baseline == "zero_mean_edges":
            bl = np.full_like(ys, 0.5 * (np.mean(ys[:ne]) + np.mean(ys[-ne:])))
        else:
            bl = np.zeros_like(ys)
        area = float(_trapz(ys - bl, xs))
        err = float(sigma * dx * np.sqrt(m.sum())) if sigma > 0 else None
        peak = float(np.max(np.abs(ys - bl)))
        edge_frac = float(max(abs(ys[0] - bl[0]), abs(ys[-1] - bl[-1]), abs(ys[:ne].mean() - bl[:ne].mean()),
                              abs(ys[-ne:].mean() - bl[-ne:].mean())) / peak) if peak > 0 else 0.0
        rec = {"area": area, "area_err": err, "ppm_range": [lo, hi], "n_points": int(m.sum()),
               "snr": (peak / sigma) if sigma > 0 else None}
        if baseline == "none" and (abs(ys[0]) > 0.05 * peak or abs(ys[-1]) > 0.05 * peak):
            flags.append(f"{lab}: intensity at the region edges is >5% of the peak - the region may cut the line "
                         "or sit on an uncorrected baseline")
        if baseline != "none" and edge_frac > 0.05:
            flags.append(f"{lab}: signal at the edges after baseline removal - widen the region or check overlap")
        out[lab] = rec
    return {"integrals": out, "noise_sigma": sigma, "flags": flags}


def qnmr_amounts(
    signals: Sequence[dict],
    *,
    standard: Optional[dict] = None,
    mode: str = "concentration",
    combine: str = "median",
    agree_tol: float = 0.05,
    saturation_factors: Optional[dict] = None,
) -> dict[str, Any]:
    """Convert integrals to amounts.

    signals: [{'component': str, 'integral': float, 'n_nuclei': int, 'label': str (optional),
               'integral_err': float (optional), 'molar_mass': float (purity mode), 'mass': float (purity mode)}]
    standard: {'integral': float, 'n_nuclei': int, and one of 'concentration' | 'amount' (same unit is
               returned) or, for purity, 'mass', 'molar_mass', 'purity'}.
    mode: 'concentration' (needs standard with concentration or amount), 'relative' (per-nucleus areas and
          mole fractions, no standard), 'purity' (mass fraction of each analyte; needs masses and molar
          masses of analyte and standard).
    """
    if mode not in ("concentration", "relative", "purity"):
        raise ValueError("mode must be 'concentration', 'relative' or 'purity'")
    if combine not in ("median", "mean", "weighted"):
        raise ValueError("combine must be 'median', 'mean' or 'weighted'")
    sat = saturation_factors or {}

    def per_nucleus(s, key="integral"):
        f = sat.get(s.get("label") or s["component"], sat.get(s["component"], 1.0))
        return float(s[key]) / float(s["n_nuclei"]) / float(f)

    std_pn = None
    if mode in ("concentration", "purity"):
        if not standard:
            raise ValueError(f"mode={mode!r} needs a standard")
        fs = sat.get("standard", 1.0)
        std_pn = float(standard["integral"]) / float(standard["n_nuclei"]) / float(fs)
    comps: dict[str, list] = {}
    for s in signals:
        if not s.get("n_nuclei"):
            raise ValueError(f"signal {s.get('label') or s['component']!r} needs n_nuclei > 0")
        pn = per_nucleus(s)
        if mode == "concentration":
            ref = standard.get("concentration", standard.get("amount"))
            if ref is None:
                raise ValueError("standard needs 'concentration' or 'amount' for mode='concentration'")
            val = pn / std_pn * float(ref)
        elif mode == "purity":
            for k in ("mass", "molar_mass"):
                if k not in s or k not in standard:
                    raise ValueError("purity mode needs 'mass' and 'molar_mass' for each analyte signal and the standard")
            val = (pn / std_pn) * (float(s["molar_mass"]) / float(standard["molar_mass"])) \
                * (float(standard["mass"]) / float(s["mass"])) * float(standard.get("purity", 1.0))
        else:
            val = pn
        rel_err = None
        if s.get("integral_err"):
            rel_err = float(s["integral_err"]) / abs(float(s["integral"])) if s["integral"] else None
        comps.setdefault(s["component"], []).append(
            {"label": s.get("label"), "value": val, "rel_err": rel_err, "n_nuclei": s["n_nuclei"]})

    out, flags = {}, []
    for c, lst in comps.items():
        v = np.array([d["value"] for d in lst])
        if combine == "median" or len(v) == 1:
            best = float(np.median(v))
        elif combine == "mean":
            best = float(np.mean(v))
        else:
            w = np.array([1 / d["rel_err"] ** 2 if d["rel_err"] else np.nan for d in lst])
            best = float(np.nansum(w * v) / np.nansum(w)) if np.isfinite(w).any() else float(np.median(v))
        spread = float((v.max() - v.min()) / abs(best)) if len(v) > 1 and best else None
        rec = {"value": best, "per_signal": lst, "n_signals": len(lst), "relative_spread": spread}
        if spread is not None and spread > agree_tol:
            dev = sorted(lst, key=lambda d: -abs(d["value"] / best - 1))[0]
            flags.append(f"{c}: its signals disagree by {spread:.0%} (most deviant: "
                         f"{dev.get('label') or 'unlabelled'} {dev['value'] / best - 1:+.0%}) - overlap, a wrong "
                         "nucleus count, partial saturation or exchange affects at least one signal; do not "
                         "average it away, find which signal is affected")
        if len(lst) == 1:
            rec["note"] = "single signal: no internal cross-check of this amount"
        out[c] = rec
    fractions = None
    vals = {c: r["value"] for c, r in out.items()}
    if mode in ("concentration", "relative") and all(v >= 0 for v in vals.values()) and sum(vals.values()) > 0:
        s = sum(vals.values())
        fractions = {c: v / s for c, v in vals.items()}
    return {"mode": mode, "components": out, "mole_fractions": fractions, "flags": flags}


def relaxation_saturation(
    T1_s: dict,
    *,
    recycle_delay_s: float,
    acquisition_time_s: float = 0.0,
    flip_angle_deg: float = 90.0,
    min_fraction: float = 0.99,
) -> dict[str, Any]:
    """Steady-state signal of a repeated pulse-acquire experiment relative to a fully relaxed one.

    Repetition time TR = recycle_delay + acquisition_time. For flip angle α and E = exp(-TR/T1), the steady-state
    signal relative to a fully relaxed single pulse is (1 - E) / (1 - E cos α) (independent of sin α, which
    cancels). Factors below ``min_fraction`` are flagged; divide integrals by the factor to correct them
    (use saturation_factors= in qnmr_amounts), knowing the correction is only as good as the T1 value.
    """
    tr = float(recycle_delay_s) + float(acquisition_time_s)
    a = np.deg2rad(float(flip_angle_deg))
    out, flags = {}, []
    for k, t1 in T1_s.items():
        e = np.exp(-tr / float(t1))
        f = float((1 - e) / (1 - e * np.cos(a)))
        out[k] = f
        if f < min_fraction:
            need = float(t1) * np.log(1 / (1 - min_fraction)) - float(acquisition_time_s)
            flags.append(f"{k}: only {f:.1%} of the equilibrium signal at TR = {tr:.3g} s (T1 = {t1} s, "
                         f"{flip_angle_deg:g} deg) - its integral is low by {1 - f:.1%}; a recycle delay of about "
                         f"{need:.3g} s would reach {min_fraction:.0%} at 90 deg")
    return {"repetition_time_s": tr, "fractions": out, "flags": flags}


TOOL_SPECS = [
    ToolSpec(
        name="integrate_regions",
        description=(
            "Integrate named ppm regions of a 1D NMR spectrum with a local baseline and a noise-based "
            "uncertainty; flags regions whose edges still carry signal (cut line or overlap)."
        ),
        import_line="from scilink.skills.curve_fitting.nmr.quant import integrate_regions",
        signature="integrate_regions(ppm, intensity, regions, *, baseline='local_linear', edge_ppm=None, noise_region=None) -> dict",
        parameters={
            "ppm": {"type": "list[float]", "description": "Chemical-shift axis (ppm), either direction."},
            "intensity": {"type": "list[float]", "description": "Phased real spectrum."},
            "regions": {"type": "dict[str, (float, float)]", "description": "{label: (ppm_lo, ppm_hi)}. Cover the whole signal including multiplet outer lines; for 1H decide once whether 13C satellites (each ~0.55% of the line, ±J_CH/2 away) are inside every region or outside every region, and apply it to the standard too."},
            "baseline": {"type": "str", "description": "'local_linear' (default): straight line through the edge windows - right for a sloped or offset baseline under an isolated signal. 'none': the spectrum is already baseline-corrected (keeps tails that local_linear would cut on a crowded spectrum). 'zero_mean_edges': constant offset only."},
            "edge_ppm": {"type": "float", "description": "Width of each edge window used for the baseline (default max(3 points, 5% of the region)). Raise on noisy data; lower when another signal sits close to the region edge."},
            "noise_region": {"type": "(float, float)", "description": "Signal-free ppm range for the noise estimate (default: whole spectrum, robust). Give one for crowded spectra."},
        },
        required=["ppm", "intensity", "regions"],
        returns="dict with 'integrals' {label: {area, area_err, ppm_range, n_points, snr}}, 'noise_sigma', 'flags'.",
        when_to_use="Isolated or cleanly separable signals; also the standard's signal. For overlapped signals use fit_reference_mixture or a multiplet fit, then cross-check here where possible.",
    ),
    ToolSpec(
        name="qnmr_amounts",
        description=(
            "Turn integrals into concentrations/amounts (internal or external standard), relative per-nucleus "
            "amounts and mole fractions, or purity (mass fraction) - normalising by nuclei per signal, combining "
            "several signals per component and flagging components whose own signals disagree."
        ),
        import_line="from scilink.skills.curve_fitting.nmr.quant import qnmr_amounts",
        signature="qnmr_amounts(signals, *, standard=None, mode='concentration', combine='median', agree_tol=0.05, saturation_factors=None) -> dict",
        parameters={
            "signals": {"type": "list[dict]", "description": "One entry per integrated signal: {'component', 'integral', 'n_nuclei' (nuclei giving THIS signal, e.g. 3 for a CH3), 'label' (optional), 'integral_err' (optional, for combine='weighted'), and for purity 'mass' and 'molar_mass' of the analyte}. Use 2+ signals per component whenever they exist: their agreement is the cross-check."},
            "standard": {"type": "dict", "description": "{'integral', 'n_nuclei', and 'concentration' or 'amount' (the result is in the same unit)} for concentration mode; {'integral', 'n_nuclei', 'mass', 'molar_mass', 'purity' (default 1)} for purity mode. Internal standard, external standard or electronic reference all fit this form once their integral is on the same scale as the analyte's."},
            "mode": {"type": "str", "description": "'concentration' (default) | 'relative' (no standard: per-nucleus areas and mole fractions) | 'purity' (analyte mass fraction from weighed masses)."},
            "combine": {"type": "str", "description": "How a component's signals are combined: 'median' (default, robust to one overlapped signal), 'mean', or 'weighted' (inverse variance from integral_err; use when signals differ a lot in S/N and none is suspect)."},
            "agree_tol": {"type": "float", "description": "Relative spread between a component's signals above which it is flagged (default 0.05). Raise to 0.1-0.2 at low S/N or low field; lower for high-precision assays."},
            "saturation_factors": {"type": "dict[str, float]", "description": "Fraction of equilibrium signal per component, signal label or 'standard' (from relaxation_saturation); integrals are divided by it. Default 1 (fully relaxed)."},
        },
        required=["signals"],
        returns="dict with 'components' {name: {value, per_signal, n_signals, relative_spread}}, 'mole_fractions', 'flags'.",
        when_to_use="After integration or a reference-mixture fit, to put every component on one scale. Always state the nucleus counts used.",
    ),
    ToolSpec(
        name="relaxation_saturation",
        description=(
            "Fraction of equilibrium signal recovered in a repeated pulse-acquire experiment for given T1, "
            "recycle delay, acquisition time and flip angle; flags signals that are under-relaxed and gives the "
            "delay needed."
        ),
        import_line="from scilink.skills.curve_fitting.nmr.quant import relaxation_saturation",
        signature="relaxation_saturation(T1_s, *, recycle_delay_s, acquisition_time_s=0.0, flip_angle_deg=90.0, min_fraction=0.99) -> dict",
        parameters={
            "T1_s": {"type": "dict[str, float]", "description": "T1 (s) per component, signal or 'standard' - measured, or a literature/typical value stated as an assumption (uncertain T1 -> uncertain correction)."},
            "recycle_delay_s": {"type": "float", "description": "Relaxation (recycle) delay between scans, s (from acquisition parameters)."},
            "acquisition_time_s": {"type": "float", "description": "Acquisition time per scan, s (adds to the repetition time; default 0)."},
            "flip_angle_deg": {"type": "float", "description": "Excitation flip angle (default 90). Smaller angles recover faster: pass the actual angle."},
            "min_fraction": {"type": "float", "description": "Fraction below which a signal is flagged (default 0.99, i.e. 1% bias)."},
        },
        required=["T1_s", "recycle_delay_s"],
        returns="dict with 'repetition_time_s', 'fractions' {key: f}, 'flags'.",
        when_to_use="Whenever amounts are reported and the recycle delay is known: signals with long T1 (isolated protons, small rigid molecules, quaternary carbons) are the first to be under-counted.",
    ),
]
