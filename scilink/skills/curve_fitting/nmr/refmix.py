"""Quantify a 1D NMR mixture as a sum of measured pure-component reference spectra.

The model for a mixture spectrum y(δ) with components c = 1..C is

    y(δ) ≈ Σ_c a_c · R_c(δ; shifts_c, broadening_c) + baseline(δ)

where R_c is the component's own reference spectrum. A single amplitude a_c per component is the
quantity of interest (amount relative to the reference); everything else is a nuisance that the
mixture is allowed to differ by:

* **Per-signal-group shifts.** A molecule's resonances do not move together between a neat reference
  and a mixture (solvent, concentration, pH, ionic strength and temperature act on each group
  differently), so a rigid template is wrong whenever those shifts approach the linewidth or the
  coupling constants. Each reference is split automatically into signal groups (contiguous regions of
  signal) and each group gets its own shift, bounded by ``max_shift_ppm``. ``per_group=False`` gives one
  rigid shift per component.
* **Line broadening** of the reference (Lorentzian convolution, bounded), for a mixture recorded with
  broader lines; ``broaden_data_ppm`` broadens the mixture only (Lorentzian widths add, so this is how a
  mixture with NARROWER lines than its references is brought to the references' width).
* **A low-order polynomial baseline**, fitted jointly (linear, unbounded).

Amplitudes and baseline enter linearly and are solved exactly (non-negative amplitudes) inside the
non-linear search over shifts/broadening (variable projection), so the fit has few non-linear
parameters and no amplitude starting guess. Shifts are seeded by a per-group cross-correlation grid
search before the joint refinement, which avoids the local minima a J-split multiplet creates.

Diagnostics are part of the result, not an afterthought, because a good overall fit does not certify an
amount: per-group amplitudes (each group fitted with its own amplitude) expose a group that is overlapped
by an unmodelled species or distorted (e.g. near a suppressed solvent line); shifts at their bound and the
fraction of signal left unexplained are flagged.

General by construction: any nucleus, any number of components, references measured on the same or a
different instrument (they are interpolated onto the mixture axis). Nothing is tuned to a specific sample.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from ..._shared._spec import ToolSpec
from ..._shared._quality_metrics import peak_region_r2

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz


# ------------------------------------------------------------------ helpers
def _as_xy(ref) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(ref, dict):
        x, y = ref.get("ppm", ref.get("x")), ref.get("intensity", ref.get("y"))
    else:
        a = np.asarray(ref, dtype=float)
        if a.ndim == 2 and a.shape[1] == 2:
            x, y = a[:, 0], a[:, 1]
        elif a.ndim == 2 and a.shape[0] == 2:
            x, y = a[0], a[1]
        else:
            x, y = ref
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def _on_grid(xg, x, y):
    o = np.argsort(x)
    return np.interp(xg, x[o], y[o], left=0.0, right=0.0)


def _robust_sigma(v):
    d = np.diff(v)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) if d.size else 0.0


def _groups(x, r, threshold, merge_gap_ppm, pad_ppm, dx):
    """Contiguous signal regions of a reference (as index ranges on the mixture grid)."""
    noise = _robust_sigma(r)
    level = max(threshold * np.max(np.abs(r)), 4.0 * noise)
    on = np.abs(r) > level
    idx = np.flatnonzero(on)
    if idx.size == 0:
        return []
    gap = max(1, int(round(merge_gap_ppm / dx)))
    pad = max(1, int(round(pad_ppm / dx)))
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap:
            runs.append((s, p)); s = i
        p = i
    runs.append((s, p))
    n = len(r)
    return [(max(0, a - pad), min(n - 1, b + pad)) for a, b in runs]


def _fwhm_ppm(r, dx):
    """FWHM (ppm) of the tallest line of a curve, at least 2 points."""
    i = int(np.argmax(r)); h = r[i] / 2
    if h <= 0:
        return 2 * dx
    lft = i
    while lft > 0 and r[lft] > h:
        lft -= 1
    rgt = i
    while rgt < r.size - 1 and r[rgt] > h:
        rgt += 1
    return max(2 * dx, (rgt - lft) * dx)


def _lorentz_kernel(w_ppm, dx):
    if w_ppm <= 0:
        return None
    half = max(3, int(np.ceil(12 * w_ppm / dx)))
    t = np.arange(-half, half + 1) * dx
    k = (w_ppm / 2) / np.pi / (t ** 2 + (w_ppm / 2) ** 2)
    return k / k.sum()


def _broaden(v, w_ppm, dx):
    k = _lorentz_kernel(w_ppm, dx)
    return v if k is None else np.convolve(v, k, mode="same")


def _shift(v, delta_ppm, dx, sign):
    """Shift a curve sampled on a uniform grid by delta_ppm (positive = to higher ppm)."""
    if delta_ppm == 0:
        return v
    n = np.arange(v.size, dtype=float)
    return np.interp(n - sign * delta_ppm / dx, n, v, left=0.0, right=0.0)


# ------------------------------------------------------------------ main tool
def fit_reference_mixture(
    ppm: Sequence[float],
    intensity: Sequence[float],
    references: dict,
    *,
    reference_amounts: Optional[dict] = None,
    reference_nuclei: Optional[dict] = None,
    max_shift_ppm: float = 0.03,
    global_shift_ppm: float = 0.0,
    per_group: bool = True,
    group_threshold: float = 0.02,
    merge_gap_ppm: float = 0.02,
    group_pad_ppm: Optional[float] = None,
    broaden_max_ppm: float = 0.0,
    broaden_data_ppm: float = 0.0,
    baseline_order: int = 1,
    fit_region: Optional[Sequence[float]] = None,
    exclude_regions: Optional[Sequence[Sequence[float]]] = None,
    shift_grid_points: int = 41,
    shift_grid_step_ppm: Optional[float] = None,
    joint_search_max_groups: int = 3,
    n_alternatives: int = 3,
    ambiguity_cost_tol: float = 0.05,
    ambiguity_amount_tol: float = 0.10,
    group_consistency_tol: float = 0.15,
    unexplained_tol: float = 0.05,
) -> dict[str, Any]:
    """Fit a mixture spectrum as a non-negative combination of reference spectra. See module docstring."""
    x = np.asarray(ppm, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if x.size != y.size or x.size < 10:
        raise ValueError("ppm and intensity must have the same length (>= 10 points)")
    if not references:
        raise ValueError("references must name at least one component")
    if not np.allclose(np.diff(x), np.diff(x)[0], rtol=1e-3, atol=1e-9):          # resample to a uniform grid
        xg = np.linspace(x[0], x[-1], x.size)
        y = _on_grid(xg, x, y); x = xg
    dx = abs(x[1] - x[0])
    sign = 1.0 if x[1] > x[0] else -1.0                     # index direction of increasing ppm
    if broaden_data_ppm > 0:
        y = _broaden(y, broaden_data_ppm, dx)
    pad = group_pad_ppm if group_pad_ppm is not None else max(max_shift_ppm, 3 * dx)

    names = list(references)
    R = {}
    for nme in names:
        rx, ry = _as_xy(references[nme])
        R[nme] = _on_grid(x, rx, ry)

    # optional whole-reference alignment (separately recorded / referenced spectra are often offset as a whole):
    # each reference is moved by the shift that best matches the mixture (normalised cross-correlation over
    # +-global_shift_ppm), before the per-group fine shifts. Off by default.
    global_shifts = {}
    if global_shift_ppm > 0:
        nmax = int(np.ceil(global_shift_ppm / dx))
        ym = y - np.median(y)
        for nme in names:
            r0 = R[nme]
            best, bv = 0, -np.inf
            for k in range(-nmax, nmax + 1):
                rk = np.roll(r0, k)
                if k > 0:
                    rk[:k] = 0
                elif k < 0:
                    rk[k:] = 0
                v = float(np.dot(rk, ym)) / (np.linalg.norm(rk) or 1.0)
                if v > bv:
                    best, bv = k, v
            if best:
                R[nme] = np.roll(r0, best)
                if best > 0:
                    R[nme][:best] = 0
                else:
                    R[nme][best:] = 0
            global_shifts[nme] = round(float(best * dx * (1 if sign > 0 else -1)), 5)

    # signal groups per component (each group = one shift parameter when per_group)
    G = {}
    for nme in names:
        g = _groups(x, R[nme], group_threshold, merge_gap_ppm, pad, dx)
        if not g:
            raise ValueError(f"reference {nme!r} has no signal above threshold on the mixture axis")
        G[nme] = g if per_group else [(min(a for a, _ in g), max(b for _, b in g))]

    # fit mask: union of reference support (+ shift allowance), restricted/excluded as asked
    mask = np.zeros(x.size, bool)
    grow = int(np.ceil((max_shift_ppm + 4 * broaden_max_ppm) / dx)) + 2
    for nme in names:
        for a, b in G[nme]:
            mask[max(0, a - grow):min(x.size, b + grow + 1)] = True
    if fit_region is not None:
        lo, hi = sorted(fit_region)
        mask &= (x >= lo) & (x <= hi)
    for reg in exclude_regions or []:
        lo, hi = sorted(reg)
        mask &= ~((x >= lo) & (x <= hi))
    if mask.sum() < 10:
        raise ValueError("fit region is empty after fit_region/exclude_regions")

    # parameter layout: shifts (one per group), then broadening (one per component if enabled)
    slots = [(nme, k) for nme in names for k in range(len(G[nme]))]
    nb = len(names) if broaden_max_ppm > 0 else 0
    xs = (x - x.mean()) / (np.ptp(x) / 2 or 1.0)
    base = np.vstack([xs ** p for p in range(baseline_order + 1)]).T if baseline_order >= 0 else np.zeros((x.size, 0))

    def group_curves(theta):
        out, i = {}, 0
        for nme in names:
            w = theta[len(slots) + names.index(nme)] if nb else 0.0
            rb = _broaden(R[nme], w, dx)
            parts = []
            for a, b in G[nme]:
                seg = np.zeros_like(rb); seg[a:b + 1] = rb[a:b + 1]
                parts.append(_shift(seg, theta[i], dx, sign)); i += 1
            out[nme] = parts
        return out

    def design(theta, split=False):
        gc = group_curves(theta)
        cols, labels = [], []
        for nme in names:
            if split:
                for k, c in enumerate(gc[nme]):
                    cols.append(c); labels.append((nme, k))
            else:
                cols.append(np.sum(gc[nme], axis=0)); labels.append((nme, None))
        A = np.column_stack(cols + ([base] if base.size else []))
        return A, labels

    def solve(theta, split=False):
        A, labels = design(theta, split)
        nc = len(labels)
        lb = np.r_[np.zeros(nc), -np.inf * np.ones(A.shape[1] - nc)]
        sol = lsq_linear(A[mask], y[mask], bounds=(lb, np.inf * np.ones(A.shape[1])), method="bvls")
        return sol.x, A, labels

    def resid(theta):
        coef, A, _ = solve(theta)
        return (A @ coef - y)[mask]

    # Seed the shifts. Groups whose shifted supports can overlap form a cluster; a cluster is searched JOINTLY
    # on a grid (each group with its own local amplitude, local linear baseline, residual over the cluster's
    # own region only), because one-group-at-a-time search locks two overlapping multiplets one coupling
    # apart. Clusters larger than joint_search_max_groups fall back to coordinate sweeps.
    theta = np.zeros(len(slots) + nb)
    alts = []
    if max_shift_ppm > 0 and shift_grid_points > 1:
        from itertools import product
        from scipy.optimize import nnls
        spans = []
        for nme in names:
            for a, b in G[nme]:
                spans.append((a - grow, b + grow))
        parent = list(range(len(slots)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i in range(len(slots)):
            for j in range(i + 1, len(slots)):
                if spans[i][0] <= spans[j][1] and spans[j][0] <= spans[i][1]:
                    parent[find(i)] = find(j)
        clusters = {}
        for i in range(len(slots)):
            clusters.setdefault(find(i), []).append(i)
        alts = []
        seg_raw = []
        for nme in names:
            for a, b in G[nme]:
                s_ = np.zeros(x.size); s_[a:b + 1] = R[nme][a:b + 1]; seg_raw.append(s_)

        # Coarse-to-fine: a coarse grid on copies smoothed to about the grid step (so a grid point cannot fall
        # between sharp lines and miss them), then finer grids around the best point on less-smoothed data,
        # down to a step below the narrowest reference linewidth.
        fwhm = min(_fwhm_ppm(R[n], dx) for n in names)
        fine = shift_grid_step_ppm if shift_grid_step_ppm else max(dx, fwhm / 4)
        smooth_cache = {}

        def smoothed(w):
            if w not in smooth_cache:
                smooth_cache[w] = (_broaden(y, w, dx), [_broaden(sg, w, dx) for sg in seg_raw])
            return smooth_cache[w]

        def local_sse(members, shifts, region, w):
            yy, segs = smoothed(w)
            cols = [_shift(segs[m], d, dx, sign)[region] for m, d in zip(members, shifts)]
            xr = xs[region]
            A_ = np.column_stack(cols + [np.ones(region.sum()), xr])
            A2 = np.column_stack([A_, -A_[:, -2:]])      # non-negative amplitudes, free (split) baseline
            coef, rn = nnls(A2, yy[region])
            return rn ** 2

        def search(members, region, centre, half, npts, w, joint, seen=None):
            g = [np.clip(np.linspace(c - half, c + half, npts), -max_shift_ppm, max_shift_ppm) for c in centre]
            if joint:
                best, bv = list(centre), np.inf
                for combo in product(*g):
                    v = local_sse(members, combo, region, w)
                    if seen is not None:
                        seen.append((v, combo))
                    if v < bv:
                        best, bv = list(combo), v
                return best
            cur = list(centre)
            for _ in range(3):                                # coordinate sweeps for large clusters
                for j in range(len(members)):
                    bestd, bv = cur[j], np.inf
                    for d in g[j]:
                        t = cur.copy(); t[j] = d
                        v = local_sse(members, t, region, w)
                        if v < bv:
                            bestd, bv = d, v
                    cur[j] = bestd
                g = [np.clip(np.linspace(c - half, c + half, npts), -max_shift_ppm, max_shift_ppm) for c in cur]
            return cur

        for members in clusters.values():
            region = np.zeros(x.size, bool)
            for m in members:
                region[max(0, spans[m][0]):min(x.size, spans[m][1] + 1)] = True
            region &= mask
            if region.sum() < 5:
                continue
            k = len(members)
            joint = k <= joint_search_max_groups
            npts = int(shift_grid_points) if (k == 1 or not joint) else max(7, int(round(shift_grid_points ** (2.0 / (k + 1)) * 2)))
            step0 = 2 * max_shift_ppm / max(npts - 1, 1)

            def refine(centre, half, npts_, step, seen=None):
                for level in range(8):
                    w = 2 * step if step > fine else 0.0      # smooth to the grid resolution, none at the end
                    centre = search(members, region, centre, half, npts_, w, joint, seen if level == 0 else None)
                    if step <= fine:
                        break
                    half = 2 * step
                    npts_ = 9 if joint and k > 1 else 11
                    step = 2 * half / (npts_ - 1)
                return centre

            seen = []
            centre = refine([0.0] * k, max_shift_ppm, npts, step0, seen)
            for m, d in zip(members, centre):
                theta[m] = d
            # Alternative solutions: where groups of DIFFERENT components share a cluster they can trade
            # intensity, and two shift assignments can fit almost equally well. Keep the best few distinct
            # coarse-grid minima (separated by more than a linewidth) and refine each; they are compared below.
            owners = {slots[m][0] for m in members}
            if n_alternatives > 0 and joint and len(owners) > 1 and seen:
                sep = max(2 * fwhm, 2 * step0)
                picked = [np.array(centre)]
                for v, combo in sorted(seen, key=lambda t: t[0]):
                    c_ = np.array(combo)
                    if all(np.max(np.abs(c_ - q)) > sep for q in picked):
                        picked.append(c_)
                        alts.append((members, refine(list(c_), 2 * step0, 9 if k > 1 else 11, step0 * 4 / 8)))
                        if len(picked) > n_alternatives:
                            break
    lo = np.r_[-max_shift_ppm * np.ones(len(slots)), np.zeros(nb)]
    hi = np.r_[max_shift_ppm * np.ones(len(slots)), broaden_max_ppm * np.ones(nb)]

    def polish(t):
        if t.size and max_shift_ppm + broaden_max_ppm > 0:
            t = np.clip(t, lo, hi)
            t = least_squares(resid, t, bounds=(lo - 1e-12, hi + 1e-12), x_scale=np.maximum(hi - lo, dx),
                              diff_step=1e-3).x
        return t, float(np.sum(resid(t) ** 2))

    def quantities(t):
        """Per-component amounts on the most informative scale available, and the worst group inconsistency."""
        c_, A_, _ = solve(t)
        am = {n: float(c_[j]) for j, n in enumerate(names)}
        if reference_amounts and all(n in reference_amounts for n in names):
            q = {n: am[n] * float(reference_amounts[n]) for n in names}
        elif reference_nuclei and all(reference_nuclei.get(n) for n in names):
            q = {n: float(abs(_trapz(A_[:, j] * c_[j], x))) / float(reference_nuclei[n]) for j, n in enumerate(names)}
        else:
            q = dict(am)
        tot = sum(q.values())
        mf = {n: (v / tot if tot > 0 else None) for n, v in q.items()}
        worst = 0.0
        if per_group and any(len(G[n]) > 1 for n in names):
            cs, _, lab = solve(t, split=True)
            for j, (n, kk) in enumerate(lab):
                if len(G[n]) > 1 and am[n] > 0:
                    worst = max(worst, abs(cs[j] / am[n] - 1))
        return {"quantities": q, "fractions": mf, "max_group_inconsistency": round(worst, 3)}

    theta, cost = polish(theta)
    solutions = []                                       # (cost, theta) of alternatives that fit about as well
    for members, centre in alts:
        t = theta.copy()
        for m, d in zip(members, centre):
            t[m] = d
        t, c = polish(t)
        if c < cost * (1 - 1e-6):                        # an alternative beat the seeded optimum: adopt it
            solutions.append((cost, theta))
            theta, cost = t, c
        else:
            solutions.append((c, t))
    near = [(c, t) for c, t in solutions if c <= cost * (1 + ambiguity_cost_tol)]

    coef, A, labels = solve(theta)
    nc = len(names)
    amps = {nme: float(coef[j]) for j, nme in enumerate(names)}
    y_fit = A @ coef
    bl = A[:, nc:] @ coef[nc:] if A.shape[1] > nc else np.zeros_like(y)
    comps = {nme: (A[:, j] * coef[j]) for j, nme in enumerate(names)}

    # ---- amounts
    area = {nme: float(abs(_trapz(comps[nme], x))) for nme in names}
    result_amounts, per_nucleus = {}, {}
    for nme in names:
        if reference_amounts and nme in reference_amounts:
            result_amounts[nme] = amps[nme] * float(reference_amounts[nme])
        if reference_nuclei and nme in reference_nuclei and reference_nuclei[nme]:
            per_nucleus[nme] = area[nme] / float(reference_nuclei[nme])
    mole_fractions = None
    if len(result_amounts) == nc:
        s = sum(result_amounts.values())
        mole_fractions = {k: (v / s if s > 0 else None) for k, v in result_amounts.items()}
    elif len(per_nucleus) == nc:
        s = sum(per_nucleus.values())
        mole_fractions = {k: (v / s if s > 0 else None) for k, v in per_nucleus.items()}

    # ---- diagnostics
    flags = []
    shifts = {}
    i = 0
    for nme in names:
        lst = []
        for a, b in G[nme]:
            d = float(theta[i]) if theta.size else 0.0
            span = sorted((float(x[a]), float(x[b])))
            lst.append({"group_ppm": [round(span[0], 4), round(span[1], 4)], "shift_ppm": round(d, 5)})
            if max_shift_ppm > 0 and abs(d) >= 0.98 * max_shift_ppm:
                flags.append(f"{nme}: group {span[0]:.3f}-{span[1]:.3f} ppm shift at its bound ({d:+.4f} ppm) - "
                             "the true shift may be larger (raise max_shift_ppm) or the group is mis-assigned")
            i += 1
        shifts[nme] = lst
    for nme, g in global_shifts.items():
        if abs(g) >= 0.98 * global_shift_ppm:
            flags.append(f"{nme}: whole-reference alignment at its bound ({g:+.4f} ppm) - re-reference the spectra "
                         "to a common standard or raise global_shift_ppm")
    broadening = {nme: round(float(theta[len(slots) + j]), 5) for j, nme in enumerate(names)} if nb else None
    if nb:
        for nme, w in broadening.items():
            if w >= 0.98 * broaden_max_ppm:
                flags.append(f"{nme}: broadening at its bound ({w} ppm) - raise broaden_max_ppm, or the mixture "
                             "lines are narrower than the reference (use broaden_data_ppm)")

    # per-group amplitudes: each group fitted with its own amplitude, same shifts
    group_amplitudes = {}
    if per_group and any(len(G[n]) > 1 for n in names):
        cs, _, lab = solve(theta, split=True)
        for j, (nme, k) in enumerate(lab):
            group_amplitudes.setdefault(nme, []).append(float(cs[j]))
        for nme, lst in group_amplitudes.items():
            a0 = amps[nme]
            if len(lst) > 1 and a0 > 0:
                rel = [v / a0 - 1 for v in lst]
                bad = [(G[nme][k], r) for k, r in enumerate(rel) if abs(r) > group_consistency_tol]
                for (a, b), r in bad:
                    span = sorted((float(x[a]), float(x[b])))
                    flags.append(f"{nme}: group {span[0]:.3f}-{span[1]:.3f} ppm alone implies {r:+.0%} vs the "
                                 "component's joint amplitude - overlap with an unmodelled species, distortion "
                                 "(solvent suppression, baseline) or a reference mismatch; consider excluding it")

    r = (y - y_fit)[mask]
    total = float(np.sum(np.abs(y[mask]))) or 1.0
    unexplained = float(np.sum(np.clip(r, 0, None))) / total
    if unexplained > unexplained_tol:
        flags.append(f"{unexplained:.0%} of the signal in the fit region is unexplained positive intensity - an "
                     "unmodelled component, impurity or solvent line may be present")
    for nme in names:
        if amps[nme] <= 0:
            flags.append(f"{nme}: amplitude at zero - absent, below detection, or its signals are fitted by "
                         "another component; check its strongest isolated signal directly")

    alternative_solutions, ranges = [], None
    if near:
        q0 = quantities(theta)
        rows = [dict(q0, cost_ratio=1.0)]
        for c, t in sorted(near, key=lambda z: z[0]):
            rows.append(dict(quantities(t), cost_ratio=round(c / cost, 4)))
        key = "fractions" if all(r["fractions"][n] is not None for r in rows for n in names) else "quantities"
        ranges = {n: [min(r[key][n] for r in rows), max(r[key][n] for r in rows)] for n in names}
        spread = {n: (hi_ - lo_) / max(abs(np.mean([r[key][n] for r in rows])), 1e-12) for n, (lo_, hi_) in ranges.items()}
        if any(v > ambiguity_amount_tol for v in spread.values()):
            alternative_solutions = rows[1:]
            parts = ", ".join(f"{n} {lo_:.3g}-{hi_:.3g}" for n, (lo_, hi_) in ranges.items() if spread[n] > ambiguity_amount_tol)
            flags.append(f"AMBIGUOUS: {len(rows)} shift assignments fit within {ambiguity_cost_tol:.0%} of the best "
                         f"but give different amounts ({key}: {parts}). The overall fit cannot choose; decide with "
                         "evidence independent of it (isolated signals integrated directly, agreement between a "
                         "component's own groups - see max_group_inconsistency per solution) or report the range. "
                         "Lowering max_shift_ppm removes solutions only if the smaller shifts are physically justified.")
        else:
            ranges = None

    q = peak_region_r2(x[mask].tolist(), y[mask].tolist(), y_fit[mask].tolist(), baseline=bl[mask].tolist())
    return {
        "alternative_solutions": alternative_solutions or None,
        "amount_ranges": ranges,
        "amplitudes": amps,
        "amounts": result_amounts or None,
        "per_nucleus_area": per_nucleus or None,
        "mole_fractions": mole_fractions,
        "component_area": area,
        "shifts": shifts,
        "global_shifts_ppm": global_shifts or None,
        "broadening_ppm": broadening,
        "group_amplitudes": group_amplitudes or None,
        "fit_quality": {"peak_region_r2": q.get("peak_region_r2"), "r_squared": q.get("r_squared"),
                        "unexplained_fraction": round(unexplained, 4),
                        "residual_structured": q.get("residual_structured")},
        "y_fit": y_fit.tolist(),
        "baseline": bl.tolist(),
        "components": {k: v.tolist() for k, v in comps.items()},
        "fit_mask": mask.tolist(),
        "flags": flags,
    }


TOOL_SPEC = ToolSpec(
    name="fit_reference_mixture",
    description=(
        "Quantify a 1D NMR mixture as a non-negative sum of measured pure-component reference spectra, "
        "letting each reference's signal groups shift independently (bounded) and optionally broaden, with a "
        "polynomial baseline. Returns one amplitude per component (amount relative to its reference), amounts "
        "and mole fractions when reference amounts or nucleus counts are given, and diagnostics that a good "
        "overall fit cannot replace: per-group amplitudes, shifts at their bound, unexplained signal."
    ),
    import_line="from scilink.skills.curve_fitting.nmr.refmix import fit_reference_mixture",
    signature=(
        "fit_reference_mixture(ppm, intensity, references, *, reference_amounts=None, reference_nuclei=None, "
        "max_shift_ppm=0.03, global_shift_ppm=0.0, per_group=True, group_threshold=0.02, merge_gap_ppm=0.02, group_pad_ppm=None, "
        "broaden_max_ppm=0.0, broaden_data_ppm=0.0, baseline_order=1, fit_region=None, exclude_regions=None, "
        "shift_grid_points=41, shift_grid_step_ppm=None, joint_search_max_groups=3, n_alternatives=3, ambiguity_cost_tol=0.05, ambiguity_amount_tol=0.10, group_consistency_tol=0.15, unexplained_tol=0.05) -> dict"
    ),
    parameters={
        "ppm": {"type": "list[float]", "description": "Mixture chemical-shift axis (ppm), either direction."},
        "intensity": {"type": "list[float]", "description": "Mixture spectrum (phased, real)."},
        "references": {"type": "dict[str, (ppm, intensity)]", "description": "One measured spectrum per component: {name: (ppm_array, intensity_array)} or {name: {'ppm':..., 'intensity':...}}. Interpolated onto the mixture axis, so a different digitisation or range is fine provided each line is sampled by several points (a reference sampled more coarsely than ~5 points per linewidth loses area on interpolation). Every species that contributes signal in the fit region should be represented; an unrepresented one shows up as unexplained signal or as a group-inconsistency flag."},
        "reference_amounts": {"type": "dict[str, float]", "description": "Amount (concentration, moles, mass fraction... any one unit) of each component in its reference spectrum, when the references were recorded under the same conditions as the mixture (same receiver gain, scans, pulse, probe; or intensity-normalised). Then amount_in_mixture = amplitude x reference_amount. Omit when the references have arbitrary scaling."},
        "reference_nuclei": {"type": "dict[str, int]", "description": "Number of nuclei that each reference's signal in the fit region represents (e.g. all 1H of the molecule inside the fitted window). With arbitrary reference scaling this converts the fitted component AREA into a per-nucleus area, giving relative molar amounts and mole fractions. Count only the nuclei inside fit_region and outside exclude_regions."},
        "max_shift_ppm": {"type": "float", "description": "Bound on each signal group's shift between reference and mixture (default 0.03 ppm). RAISE when shifts are flagged at their bound or references were recorded in a different solvent / pH / temperature (0.05-0.2 for 1H); LOWER (0.005-0.01) when shifts are known to be tiny and groups of different components sit close together, to stop one component's group sliding onto another's signal. Set 0 to forbid shifts."},
        "global_shift_ppm": {"type": "float", "description": "Bound on a whole-reference alignment applied before the per-group shifts (default 0 = off). Turn on (e.g. 0.05-0.2 ppm for 1H, more for 13C/19F/31P) when the references were recorded or referenced separately from the mixture and may be offset as a whole; better still, reference every spectrum to the same standard first. The alignment maximises the correlation of each reference with the mixture, so with a minor component hidden under a major one, check the reported global_shifts_ppm is physically sensible."},
        "per_group": {"type": "bool", "description": "True (default): every contiguous signal group of a reference shifts independently - needed whenever matrix effects move a molecule's resonances by different amounts. False: one rigid shift per component (use only when references and mixture share the same matrix, or to test whether group freedom matters)."},
        "group_threshold": {"type": "float", "description": "Fraction of a reference's maximum above which points count as signal when splitting it into groups (default 0.02). LOWER (0.005) to keep weak multiplet outer lines and 13C satellites in their group; RAISE (0.05) on noisy references so noise is not grouped."},
        "merge_gap_ppm": {"type": "float", "description": "Signal regions closer than this are one group (default 0.02 ppm). RAISE so the lines of one multiplet stay together (roughly the multiplet's total J width in ppm - at low field this is large: a 7 Hz splitting is 0.12 ppm at 60 MHz); LOWER to let neighbouring groups of the same molecule shift separately."},
        "group_pad_ppm": {"type": "float", "description": "Points added on each side of a group so its line wings travel with it (default max(max_shift_ppm, 3 points)). Raise for broad lines."},
        "broaden_max_ppm": {"type": "float", "description": "Allowed extra Lorentzian broadening (FWHM, ppm) of each reference (default 0 = off). Turn on (e.g. 2-3x the reference linewidth) when the mixture lines are broader than the references (worse shim, higher viscosity, exchange)."},
        "broaden_data_ppm": {"type": "float", "description": "Lorentzian FWHM (ppm) applied to the MIXTURE only before fitting (default 0). Use when the mixture lines are NARROWER than the references, which broadening a reference cannot fix: Lorentzian widths add, so choose about (reference FWHM - mixture FWHM). Combine with a small broaden_max_ppm to absorb the remaining difference."},
        "baseline_order": {"type": "int", "description": "Polynomial baseline order fitted jointly (default 1; -1 = none). Raise to 2-3 for a rolling baseline over a wide window; keep low for narrow windows so the baseline does not absorb broad signals."},
        "fit_region": {"type": "(float, float)", "description": "Restrict the fit to this ppm range (default: everywhere a reference has signal). Use to fit one part of the spectrum at a time or to avoid a region the references do not cover."},
        "exclude_regions": {"type": "list[(float, float)]", "description": "ppm ranges left out of the fit: residual solvent/water, a suppressed-solvent region, an impurity, or a group flagged as inconsistent. Excluding a group removes its nuclei from the fit - adjust reference_nuclei accordingly."},
        "shift_grid_points": {"type": "int", "description": "Points in the first (coarsest) level of the shift search over +-max_shift_ppm (default 41; for jointly searched clusters of 2-3 groups the per-axis count is reduced automatically to keep the grid tractable). Raise for a large max_shift_ppm or many-line multiplets where the search locks onto the wrong line; 1 disables the search (shifts start at 0)."},
        "shift_grid_step_ppm": {"type": "float", "description": "Final resolution of the coarse-to-fine shift search (default: a quarter of the narrowest reference linewidth, so sharp high-field lines are not stepped over). The search starts on a coarse grid over +-max_shift_ppm with data smoothed to the grid step and refines down to this step. Set it smaller only if shifts look quantised; larger to speed up broad-line (low-field, solid) spectra."},
        "joint_search_max_groups": {"type": "int", "description": "Overlapping signal groups (of any components) are seeded by a JOINT grid search over their shifts, which avoids locking two overlapping multiplets one coupling apart; clusters larger than this fall back to one-group-at-a-time sweeps (default 3). Raise to 4 for a crowded region if the result shows group-inconsistency flags (slower: the grid grows with the power of the cluster size); lower to 1-2 for speed on simple spectra."},
        "n_alternatives": {"type": "int", "description": "Where signal groups of DIFFERENT components overlap, up to this many distinct alternative shift assignments (other minima of the joint search, separated by more than a linewidth) are refined and compared with the best (default 3; 0 = off). Raise for crowded regions; the cost grows linearly."},
        "ambiguity_cost_tol": {"type": "float", "description": "An alternative whose residual sum of squares is within this fraction of the best (default 0.05) is treated as fitting equally well. Raise (0.1-0.2) on noisy or lineshape-distorted data where small cost differences are not meaningful; lower for clean high-S/N data."},
        "ambiguity_amount_tol": {"type": "float", "description": "If equally good solutions differ in any component's amount (or mole fraction) by more than this relative spread (default 0.10), the result is flagged AMBIGUOUS and 'alternative_solutions' / 'amount_ranges' are returned. Lower for high-precision work."},
        "group_consistency_tol": {"type": "float", "description": "Relative deviation of a group's own amplitude from the component's joint amplitude above which it is flagged (default 0.15). Lower for stricter quantification; raise for noisy, weak groups."},
        "unexplained_tol": {"type": "float", "description": "Fraction of positive signal left unexplained above which a missing-component flag is raised (default 0.05)."},
    },
    required=["ppm", "intensity", "references"],
    returns=(
        "dict with 'amplitudes' (per component, relative to its reference), 'amounts' (if reference_amounts), "
        "'per_nucleus_area' (if reference_nuclei), 'mole_fractions', 'component_area', 'shifts' (per group), 'global_shifts_ppm', "
        "'broadening_ppm', 'group_amplitudes' (each group's own amplitude), 'alternative_solutions' (equally good fits with different amounts, each with its fractions/quantities and max_group_inconsistency) and 'amount_ranges' (min-max over them; None when unambiguous), 'fit_quality' (peak_region_r2, "
        "r_squared, unexplained_fraction, residual_structured), 'y_fit', 'baseline', 'components', 'fit_mask', "
        "'flags'. Treat every flag as a statement about the amounts, not only the fit."
    ),
    when_to_use=(
        "Pure-component (or single-species) reference spectra are available for the species in a mixture and "
        "their signals overlap, so isolated-signal integration cannot separate them. For well-resolved signals "
        "integrate directly (integrate_regions) - simpler and independent of reference quality - and use both "
        "as a cross-check when possible."
    ),
)

TOOL_SPECS = [TOOL_SPEC]
