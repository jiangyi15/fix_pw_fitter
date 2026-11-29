"""
Plot partial-wave group contributions to distributions.

Groups (Rx → 3π, B → R1 R2) are shown as step histograms overlaid
on data points.  B0 and B0bar are combined.
"""

import os
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .plot_pw_draw import (bin_edges, draw_overlay_figure, draw_var_figure,
                           draw_var_panel, hide_unused, make_var_axes,
                           panel_axes, save_figure)


def resolve_extra(explicit, sample, what="sample"):
    """Per-event extra weight of ONE sample, as a float ndarray.

    ``explicit`` is a per-event array (a cut, a tag weight, an sWeight …) or a
    scalar, which is broadcast; ``None`` means 1.0.  One weight per event is
    enforced HERE, so a weight written against the wrong row count is an error
    rather than a silent broadcast — which is also why ``extra[mask]`` always
    works downstream (never a 0-d array).
    """
    n = int(np.shape(np.asarray(sample["weight"]))[0])
    w = 1.0 if explicit is None else explicit
    if np.ndim(w) == 0:
        return np.full(n, float(w))
    w = np.asarray(w, dtype=float)
    if w.shape != (n,):
        raise ValueError(
            f"{what}: extra weight has shape {w.shape}, expected ({n},) — "
            f"one weight per event of this sample")
    return w


# ── same-charge-pair variables (B → (π⁺π⁺)(π⁻π⁻)) ────────────────

def samesign_varfun(x):
    """Extract the five same-charge-pair variables from a data dict.

    Reconstructs the momenta with :func:`tabpwa.momenta_to_data.
    data_to_momentum` (row-0 = the generator's ρρ parametrisation) and
    reads the B → (π⁺₁π⁺₂)(π⁻₁π⁻₂) kinematics with
    :func:`tabpwa.momenta_to_data.momenta_to_data_samesign`:

        [m(π⁺π⁺), m(π⁻π⁻), cosθ₁, cosθ₂, φ]

    with the helicity cosines in [0, 1] (identical-pion ambiguity
    fixed).  Suitable as *varfun* for :meth:`PWGroupPlotter.plot_var`.
    """
    from tabpwa.momenta_to_data import (data_to_momentum,
                                        momenta_to_data_samesign)
    mom = data_to_momentum({"mass": x["mass"].reshape(-1, 24, 2),
                            "q": x["q"].reshape(-1, 24, 3),
                            "angles": x["angle"].reshape(-1, 24, 3)})
    d = momenta_to_data_samesign(mom)
    return [d["m_pp"], d["m_mm"],
            d["theta_p"], d["theta_m"], d["phi"]]


SAMESIGN_LABELS = [r"$m(\pi^+\pi^+)$", r"$m(\pi^-\pi^-)$",
                   r"$\cos\theta_1$", r"$\cos\theta_2$", r"$\phi$"]
SAMESIGN_RANGES = [(0.28, 5.2), (0.28, 5.2), (0, 1), (0, 1),
                   (0, 2 * np.pi)]
SAMESIGN_NAMES = ["m_pp", "m_mm", "theta_p", "theta_m", "phi"]
SAMESIGN_BINW = [0.05, 0.05, 0.02, 0.02, 0.05]


def plot_samesign(plotter, output="plots/", fmt="png"):
    """Plot the five same-charge-pair variables as separate figures.

    Each variable (m(π⁺π⁺), m(π⁻π⁻), cosθ₁, cosθ₂, φ) is saved as its
    own ``samesign_<name>.png`` (data vs total fit + group weights).
    The kinematics are reconstructed once per dataset and cached.
    """
    cache = {}

    def cached(x):
        key = id(x)
        if key not in cache:
            cache[key] = samesign_varfun(x)
        return cache[key]

    for j, (label, rng, name, bw) in enumerate(zip(
            SAMESIGN_LABELS, SAMESIGN_RANGES, SAMESIGN_NAMES,
            SAMESIGN_BINW)):
        # no legend on the phi panel (it is a periodic angle; the legend
        # would only clutter it)
        show_legend = name != "phi"
        plotter.plot_var(
            lambda x, jj=j: [cached(x)[jj]],
            [label], rng[0], rng[1], bw, f"samesign_{name}",
            output=output, fmt=fmt, ranges=[rng], unit="",
            smooth_sigma=1.0, legend=show_legend, show_pull=True)



def adaptive_split_bound(datas, binning, base_bound=None):
    """Recursively split 2D data into adaptive bins.

    Mirrors ``tf_pwa.adaptive_bins.AdaptiveBound``: each level of
    *binning* (a list like ``[2, 2]``) splits every current bin into
    equal-quantile sub-bins along each dimension in turn.

    Args:
        datas: ``(2, n)`` array of the two variables.
        binning: nested list, e.g. ``[[2, 2]] * 3`` → 3 levels of 2×2.
        base_bound: ``((xmin, ymin), (xmax, ymax))``; defaults to the
                    data extrema.

    Returns:
        ``(bounds, datas)`` — list of ``((xlo, ylo), (xhi, yhi))``
        bounds and the per-bin ``(2, n_i)`` data slices.
    """
    datas = np.asarray(datas, dtype=float)
    if base_bound is None:
        lo = np.min(datas, axis=-1)
        hi = np.max(datas, axis=-1) + 1e-6
        base_bound = (lo, hi)

    def single_split(data, n, bnd):
        """Split 1D data into n equal-quantile sub-bins inside bnd."""
        lo, hi = bnd
        bounds = []
        num_lb = lo
        for j in range(1, n):
            num_rb = np.percentile(data, j / n * 100) + 1e-6
            bounds.append((num_lb, num_rb))
            num_lb = num_rb
        bounds.append((num_lb, hi))
        return bounds

    bound_chain = [base_bound]
    data_chain = [datas]
    for level in binning:
        new_bound_chain = []
        new_data_chain = []
        for bnd, data in zip(bound_chain, data_chain):
            cur_bounds = [bnd]
            cur_datas = [data]
            for idx, size in enumerate(level):
                nxt_bounds = []
                nxt_datas = []
                for cb, cd in zip(cur_bounds, cur_datas):
                    subs = single_split(cd[idx], size, (cb[0][idx], cb[1][idx]))
                    for i, (lb, rb) in enumerate(subs):
                        l_bnd = list(cb[0]); r_bnd = list(cb[1])
                        l_bnd[idx] = lb; r_bnd[idx] = rb
                        mask = (cd[idx] >= lb) & (cd[idx] < rb)
                        nxt_bounds.append((tuple(l_bnd), tuple(r_bnd)))
                        nxt_datas.append(cd[:, mask])
                cur_bounds, cur_datas = nxt_bounds, nxt_datas
            new_bound_chain.extend(cur_bounds)
            new_data_chain.extend(cur_datas)
        bound_chain = new_bound_chain
        data_chain = new_data_chain
    return bound_chain, data_chain


# ── analytic 3-body Dalitz boundary (tf-pwa add_dalitz_boundary) ───────────

def kine_min_max(s12, m0, m1, m2, m3):
    """Allowed ``(min, max)`` of s23 for given s12 in ``m0 → 1 + 2 + 3``.

    Two-body kinematics in the s12 rest frame (numpy port of tf-pwa's
    ``kine_min_max``).  s12 below/above the physical range is clamped.
    """
    m0, m1, m2, m3 = map(float, (m0, m1, m2, m3))
    s12 = np.asarray(s12, dtype=float)
    m12 = np.sqrt(s12)
    m12 = np.where(m12 > m1 + m2, m12, m1 + m2)
    m12 = np.where(m12 < m0 - m3, m12, m0 - m3)
    e2 = 0.5 * (m12 * m12 - m1 * m1 + m2 * m2) / m12
    e3 = 0.5 * (m0 * m0 - m12 * m12 - m3 * m3) / m12
    p2 = np.sqrt(np.abs(e2 * e2 - m2 * m2))
    p3 = np.sqrt(np.abs(e3 * e3 - m3 * m3))
    return (e2 + e3) ** 2 - (p2 + p3) ** 2, (e2 + e3) ** 2 - (p2 - p3) ** 2


def dalitz_boundary(m0, m1, m2, m3, N=1000):
    """Upper/lower boundary curve of the Dalitz region in (s12, s23).

    Scans s12 from ``(m1+m2)²`` to ``(m0−m3)²``; returns
    ``(s12, s23_min, s23_max)`` in squared-mass units — plot x/y as
    ``m**2`` (tf-pwa convention).
    """
    m0, m1, m2, m3 = map(float, (m0, m1, m2, m3))
    if m0 - m3 <= m1 + m2:
        raise ValueError(
            f"no 3-body phase space: m0−m3 = {m0 - m3} ≤ m1+m2 = {m1 + m2}")
    s12 = np.linspace((m1 + m2) ** 2, (m0 - m3) ** 2, int(N))
    s23_lo, s23_hi = kine_min_max(s12, m0, m1, m2, m3)
    return s12, s23_lo, s23_hi


def dalitz_boundary_masses(cfg, a, b):
    """Masses ``(m0, m1, m2, m3)`` behind ``add_dalitz_boundary: [a, b]``.

    Pure node rule on the two systems *a* / *b*: their final-state leaf
    sets share exactly **one** final (the common node part), each keeps
    one differing final, and their union is the full final state of
    their **common parent** — ``(A, B) + (B, C)`` of tf-pwa's
    ``get_dalitz``.  The systems need not sit at the top: any internal
    node works (then m0 is that parent's mass, not the top's).  The
    tuple feeds :func:`dalitz_boundary` so the x axis is m(A,B)² = m(a)²
    and the y axis m(B,C)² = m(b)².
    """
    tree = getattr(cfg, "decay_tree", cfg)
    spec = tree.decay_spec
    finals = set(tree.finals)
    part = cfg.dic.get("particle") or {}

    def mass(name):
        try:
            return float(part[name]["mass"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"no mass declared for particle {name!r}") \
                from None

    def leaves(name):
        if name in finals:
            return {name}
        nodes = getattr(tree, "topo_nodes", {}).get(name)
        if nodes is None and name in spec:
            nodes = tuple(tree._node_leaves(name))   # e.g. the top
        if nodes is None:
            raise ValueError(
                f"add_dalitz_boundary: {name!r} is neither a declared "
                f"particle nor a decay node")
        return set(nodes)

    def daughters(core):
        """Flattened daughter names (top entries may be pair-lists)."""
        entry = spec.get(core)
        if entry is None:
            return []
        if not isinstance(entry, list):
            entry = [entry]
        return [o for item in entry
                for o in (item if isinstance(item, list) else [item])
                if isinstance(o, str)]

    parent = {o: core for core in spec for o in daughters(core)}
    pa, pb = parent.get(a), parent.get(b)
    if pa is None or pa != pb:
        raise ValueError(
            f"add_dalitz_boundary [{a!r}, {b!r}]: systems do not share a "
            f"parent ({pa!r} vs {pb!r})")
    la, lb = leaves(a), leaves(b)
    same, d1, d2 = la & lb, la - lb, lb - la
    if len(same) != 1 or len(d1) != 1 or len(d2) != 1:
        raise ValueError(
            f"add_dalitz_boundary [{a!r}, {b!r}]: systems do not follow "
            f"the rule (A,B)+(B,C) — one shared final and one differing "
            f"final each (leaves {sorted(la)} vs {sorted(lb)})")
    if la | lb != leaves(pa):
        raise ValueError(
            f"add_dalitz_boundary [{a!r}, {b!r}]: union {sorted(la | lb)} "
            f"is not the final state of the common parent {pa!r} "
            f"({sorted(leaves(pa))})")
    return mass(pa), mass(d1.pop()), mass(same.pop()), mass(d2.pop())

def discover_groups(config, merge=None):
    """Return dict mapping display label → merged ck indices (B0+B0bar).

    Group keys are particle *display* names (LaTeX, from
    :meth:`DecayTree.name_display_map`), e.g. ``$a_2(1320)^+$`` or
    ``$\\rho$ + $\\rho$`` — the same convention used by
    ``scripts/plot_pw_resonance.py``, so legends show display names
    directly via ``PWGroupPlotter.labels``.

    Args:
        merge: optional list of ``(regex, label)`` — group keys
            (internal names, *before* display conversion) matching
            *regex* are merged into *label* (their ck index lists are
            combined).  E.g. ``[("^MI0\\\\d", "MI0")]`` merges
            MI00..MI04 into a single "MI0" wave group.
    """
    import re as _re

    idx = 0
    chain_ranges = []
    for chain in config.full_decay.chains:
        n = len(chain.get_gls_combination())
        chain_ranges.append((idx, idx + n, chain))
        idx += n

    n_base = idx

    inner_set = set()
    for chain in config.full_decay.chains:
        inner_set.update(chain.inner)

    display_map = config.decay_tree.name_display_map()

    def _charge_stem(name):
        if name.startswith("a1(1260)"):
            return name
        if len(name) > 1 and name[-1] in ("p", "m"):
            return name[:-1]
        return name

    def _display(name):
        """Internal group key → display name.

        Exact config-name match first (``a1(1260)p`` → ``$a_1(1260)^+$``,
        so charge-conjugate waves stay separate).  Charge-merged keys
        (formed by ``_charge_stem`` merging the ``p``/``m`` variants,
        e.g. ``a2(1320)``) get the ``^{\\pm}`` superscript from the
        p-variant display.  Synthetic merged labels (e.g. ``MI0``) fall
        back to the key itself.
        """
        if name in display_map:
            return display_map[name]
        if name + "p" in display_map:
            disp = display_map[name + "p"]
            if disp.endswith("^+$") or disp.endswith("^-$"):
                return disp[:-3] + r"^{\pm}$"
            return disp
        if name + "m" in display_map:
            return display_map[name + "m"]
        return name

    def _merge_label(label):
        """Apply merge patterns to an internal group label."""
        merged = label
        if merge:
            for pat, newlabel in merge:
                if _re.match(pat, label):
                    merged = newlabel
                    break
        return merged

    raw_3pi = {}
    raw_B = {}

    for start, end, chain in chain_ranges:
        d1 = chain.decays[1]
        d2 = chain.decays[2]
        d1_inner = any(o.name in inner_set for o in d1.outs)

        if d1_inner:
            res = _charge_stem(d1.core.name)
            raw_3pi.setdefault(res, []).extend(range(start, end))
        elif not d1_inner and not any(o.name in inner_set for o in d2.outs):
            r1, r2 = d1.core.name, d2.core.name
            key = tuple(sorted([r1, r2]))
            raw_B.setdefault(key, []).extend(range(start, end))

    def expand(base):
        ck = []
        for block in range(8):
            offset = block * n_base
            for i in base:
                ck.append(offset + i)
        return ck

    groups = {}
    for k, v in raw_3pi.items():
        internal = _merge_label(k)
        groups.setdefault(_display(internal), []).extend(v)
    for k, v in raw_B.items():
        internal = _merge_label("+".join(k))
        label = (" + ".join(_display(p) for p in internal.split("+"))
                 if "+" in internal else _display(internal))
        groups.setdefault(label, []).extend(v)

    # Apply expand() to each merged group
    return {k: expand(v) for k, v in groups.items()}


class PWGroupPlotter:
    """Compute and cache group |A|² weights, then plot variables.

    Takes pre-built groups (dict mapping label → list of ck indices).
    Use :func:`discover_groups` to build the dict from a Config.

    Usage::

        groups = discover_groups(config)
        plotter = PWGroupPlotter(fitter, fit_result, groups)
        plotter.compute()

        # Plot mass (first 6 mass columns in a grid)
        plotter.plot_var(
            lambda x: [x["mass"][:, i] for i in range(6)],
            [f"mass[{i}]" for i in range(6)],
            0.2, 5.2, 100, "mass", legend=True)
    """

    def __init__(self, fitter, fit_result, groups):
        self.fitter = fitter
        self.fit_result = fit_result
        self.groups = groups
        self.labels = sorted(groups.keys())
        self._P_total = None
        self._P_groups = None
        self._scale = None
        # optional ORIGINAL-event arrays used by plot_var when present
        # (rec mode): only the places that READ the variable/data rows pick
        # them up; compute()/weights stay on the fitter's phsp.
        self.data_var_np = None
        self.phsp_var_np = None

    def use_rec(self, data_rec_np=None, phsp_rec_np=None):
        """Point plot_var's variable/data reading at the ORIGINAL rows.

        When a resolution plot is requested, pass the ``data_rec`` /
        ``phsp_rec`` event arrays here; ``plot_var`` then reads the data and
        phsp VARIABLES (and their weight/bkg vectors) from these arrays.
        Everything else — amplitude computation, scale, zorders — stays on
        the fitter's own data/phsp.
        """
        if data_rec_np is not None:
            self.data_var_np = data_rec_np
        if phsp_rec_np is not None:
            self.phsp_var_np = phsp_rec_np
        return self

    # ── weight computation ────────────────────────────────────────

    def compute(self):
        """Compute |A|² per event for the total model and each group.

        When ``use_rec`` was given a ``phsp_rec`` with fewer rows than the
        fitter's phsp (resolution copies, ``len(phsp) = s * len(phsp_rec)``)
        the per-row weights are group-summed here to the ORIGINAL rows,
        ``W[e] = Σ_{j<s} phsp_w·P[e·s+j]``; otherwise (equal rows) they are the
        plain per-event weights.  Call once before :meth:`plot_var`.
        """
        self.fitter._check_data_loaded()     # first-use loading + named errors
        params, _ = self.fitter.build_params(self.fit_result.x)

        raw_total = None
        raw_groups = []
        _, _, raw_total = self.fitter.backend.compute(
            params, self.fitter._phsp_holder, norm=None)

        for label in self.labels:
            p_group = dict(params)
            p_group["ck"] = params["ck"].copy()
            mask = self.groups[label]
            for i in range(len(p_group["ck"])):
                if i not in mask:
                    p_group["ck"][i] = 0.0j
            _, _, Pg = self.fitter.backend.compute(
                p_group, self.fitter._phsp_holder, norm=None)
            raw_groups.append(Pg)

        # ── resolution wrap: reduce weight rows to the variable rows ──
        # W[e] = Σ_{j<s} phsp_w·P[e·s+j]  — with s = 1 this is just phsp_w·P.
        phsp_w = np.asarray(self.fitter._phsp_np["weight"], dtype=float)
        pv = self.phsp_var_np if self.phsp_var_np is not None \
            else self.fitter._phsp_np
        phsp_var_weight = np.asarray(pv["weight"], dtype=float)
        n_w = int(phsp_w.shape[0])
        n_v = int(phsp_var_weight.shape[0])
        if n_w < n_v or n_w % n_v:
            raise ValueError(
                f"weight phsp rows ({n_w}) must equal or be an integer "
                f"multiple of the variable rows ({n_v})")
        s = n_w // n_v

        def _sum_copies(x):
            return (phsp_w * x).reshape(n_v, s).sum(axis=1)

        # normalisation over the FULL weight sample (before the group-sum)
        total_sum = float(np.sum(phsp_w * raw_total))
        self._P_total = _sum_copies(raw_total)      # weighted per var row
        self._P_groups = [_sum_copies(g) for g in raw_groups]

        # background, reduced exactly like the signal — phsp_w·bkg on the
        # phsp (weight) rows, group-summed to the variable rows (the same
        # measure as the fit pdf and N_b = Σ phsp_w·bkg)
        bkg_raw = np.asarray(self.fitter._phsp_np.get(
            "bkg", np.zeros(n_w)), dtype=float)
        self._bkg_norm = float(np.sum(phsp_w * bkg_raw))   # full sample ∫bkg
        self._bkg_var = _sum_copies(bkg_raw)               # per variable row

        # Store zorder for plotting: smallest |weight| → highest zorder (on top)
        pw_abs = np.array([float(np.sum(np.abs(Pg)))
                           for Pg in self._P_groups])
        rank = np.argsort(np.argsort(pw_abs))  # 0 = smallest
        n = len(rank)
        self._zorders = [5 + (n - 1 - r) * 2 for r in rank]  # smallest → highest zorder

        purity = self.fitter._purity if self.fitter._purity is not None else 1.0
        # normalisation target: the ORIGINAL (rec) data rows when use_rec was
        # called, otherwise the fitter's own data
        dw_target = self.data_var_np["weight"] if self.data_var_np is not None \
            else self.fitter._data_np["weight"]
        target = float(np.sum(dw_target)) * purity
        self._scale = target / total_sum if total_sum > 0 else 0.0
        return self

    @property
    def _ready(self):
        return self._P_total is not None

    @property
    def _rec_active(self):
        """True when rec (original-row) arrays were supplied via use_rec."""
        return self.data_var_np is not None or self.phsp_var_np is not None

    # ── accessors (for reuse outside plotting) ────────────────────

    @property
    def weights(self):
        """Return ``(P_total, P_groups, scale)`` after :meth:`compute`."""
        return self._P_total, self._P_groups, self._scale

    def resolved_extras(self, cut_function=None, data_weight_extra=None,
                        phsp_weight_extra=None, dn=None, pv=None):
        """``(data_extra, phsp_extra)`` arrays from a cut callable or arrays.

        THIS is the plot-level home of ``cut_function``: ONE callable is
        evaluated on both samples, so data and Monte Carlo cannot get
        different selections by accident.  ``data_weight_extra`` /
        ``phsp_weight_extra`` stay as the per-sample escape hatch (data
        sWeights vs MC weights genuinely differ); a callable AND an array is
        ambiguous and raises.

        The callable is handed the dict that is ABOUT to be plotted — under
        ``use_rec`` that is the ORIGINAL-row sample, not the fitter's
        resolution-copied one — so write it in terms of the event content
        (masses, angles, …), never a row count; the length is checked against
        that dict.  :meth:`var_samples` takes only the resulting arrays.
        """
        if cut_function is not None and (data_weight_extra is not None
                                         or phsp_weight_extra is not None):
            raise ValueError(
                "give EITHER cut_function (ONE callable applied to data AND "
                "phsp) OR data_weight_extra/phsp_weight_extra, not both — "
                "mixing them leaves it unclear which selection a sample got")
        if dn is None:
            dn = self.data_var_np if self.data_var_np is not None \
                else self.fitter._data_np
        if pv is None:
            pv = self.phsp_var_np if self.phsp_var_np is not None \
                else self.fitter._phsp_np
        d = data_weight_extra if cut_function is None else cut_function(dn)
        p = phsp_weight_extra if cut_function is None else cut_function(pv)
        return resolve_extra(d, dn, "data"), resolve_extra(p, pv, "phsp")

    def _bkg_normaliser(self):
        """``bkg_scale``, anchored to the ORIGINAL (uncut) data total.

        The signal is ``_scale = purity·Σw_data / Σ(phsp_w·P)``; the
        background must share that anchor, ``(1−purity)·Σw_data /
        Σ(phsp_w·bkg)``, so an extra weight (a cut, a tag weight) enters
        exactly ONCE — through the per-event arrays the caller multiplies in
        — and a cut shows up as the fraction difference it should.  Taking
        ``Σ(w_data·extra)`` here would anchor the background to the CUT total
        while the denominator stays uncut, and the cut would then be applied
        twice.  THE one definition: every panel calls this.
        """
        f = self.fitter
        if not (self._bkg_norm > 0):
            return 0.0
        purity = f._purity if f._purity is not None else 1.0
        dn = self.data_var_np if self.data_var_np is not None else f._data_np
        return float(np.sum(dn["weight"])) * (1.0 - purity) / self._bkg_norm

    def var_samples(self, varfun, data_weight_extra=None,
                    phsp_weight_extra=None):
        """Weighted variable samples (pre-binning) — the plot data.

        Exactly the arrays :meth:`plot_var` histograms, exposed so several
        datasets can be *merged before binning* (see
        :class:`~tabpwa.plot_pw_stack.PWStackPlotter`).  Per requested
        sub-variable (lists, one entry per sub-variable):

        * ``x_data`` / ``w_data``   — data values and their weights,
        * ``x_model`` / ``w_model`` — model values (phsp rows) and weights
          (already ``phsp_w·P`` reduced and scale-normalised by
          :meth:`compute`),
        * ``x_bkg`` / ``w_bkg``     — background values and weights,
        * ``w_groups``              — ``{group_label: weights}`` (signal
          only; group-summed to the variable rows),

        ``data_weight_extra`` / ``phsp_weight_extra`` are per-sample weights
        (arrays or scalars); the plot methods turn ONE ``cut_function`` into
        them via :meth:`resolved_extras`.

        Plus ``meta`` with the per-dataset ``scale``, ``bkg_scale``,
        ``n_var`` and the group labels.
        """
        if not self._ready:
            raise RuntimeError("call .compute() before .var_samples()")
        f = self.fitter
        dn = self.data_var_np if self.data_var_np is not None else f._data_np
        pv = self.phsp_var_np if self.phsp_var_np is not None else f._phsp_np
        dw = dn["weight"] * resolve_extra(data_weight_extra, dn, "data")
        extra = resolve_extra(phsp_weight_extra, pv, "phsp")
        bkg_scale = self._bkg_normaliser()
        x_data = varfun(dn)
        x_phsp = varfun(pv)
        return {
            "x_data": list(x_data), "w_data": dw,
            "x_model": list(x_phsp),
            "w_model": self._P_total * extra * self._scale,
            "x_bkg": list(x_phsp),
            "w_bkg": self._bkg_var * extra * bkg_scale,
            "w_groups": {lbl: Pg * extra * self._scale
                         for lbl, Pg in zip(self.labels, self._P_groups)},
            "meta": {"scale": self._scale, "bkg_scale": bkg_scale,
                     "n_var": len(x_data), "labels": list(self.labels)},
        }

    def compute_coefficients(self, phsp_weight_extra=None):
        """Compute time-integral coefficients I, Ī, J.

        Uses the kernel with modified data (time, frac) and scalar
        parameters to extract the fundamental integrals:

        * **I**  = Σ w·|A|²   — B0 partial rate
        * **Ī**  = Σ w·|Ā|²   — B0bar partial rate
        * **J**  = Σ w·A*·Ā   — complex interference (Re(J), Im(J))

        If *phsp_weight_extra* is given, it multiplies the phsp weights
        (e.g. cut or tag weights), correctly renormalising the integrals.

        Returns:
            ``(I, Ibar, ReJ, ImJ)`` — all floats.
        """
        import numpy as np

        f = self.fitter
        # Save original phsp and reload at the end
        orig_phsp = dict(f._phsp_np)
        params, _ = f.build_params(self.fit_result.x)

        delta_m = float(params["scalar"][2])

        # ── helper: set phsp data and run compute ────────────────
        def _run(time_array, frac_array, poq_rho=1.0, pop_phi=0.0,
                 gamma=0.0, delta_gamma=0.0, A_prod=0.0):
            p = dict(params)
            p["scalar"] = [gamma, delta_gamma, delta_m, A_prod, poq_rho, pop_phi]
            phsp = dict(orig_phsp)
            phsp["time"] = np.asarray(time_array, dtype=np.float64)
            phsp["frac"] = np.asarray(frac_array, dtype=np.float64)
            if phsp_weight_extra is not None:
                phsp["weight"] = phsp["weight"] * np.asarray(phsp_weight_extra, dtype=np.float64)
            f.set_phsp(phsp)
            Q, _, _ = f.backend.compute(p, f._phsp_holder, norm=None)
            return float(Q)

        ne = orig_phsp["mass"].shape[0]

        # 1. I = Σ w·|ap|²   (time=0, frac=1)
        I = _run(np.zeros(ne), np.ones(ne))

        # 2. Ī = Σ w·|am|²   (time=0, frac=0)
        Ibar = _run(np.zeros(ne), np.zeros(ne))

        # 3. J integrals: time = π/(2·Δm), need cross terms
        #    With this time: gp = gm = 1/√2 (for ΔΓ=0, Γ=0)
        t_cross = np.full(ne, np.pi / (2.0 * delta_m))
        sum_IIbar = I + Ibar

        # Re(J): use poq = -i → cross term gives Re(ap*·am)
        Q_Re = _run(t_cross, np.ones(ne), poq_rho=1.0, pop_phi=-np.pi/2)
        ReJ = Q_Re - (sum_IIbar / 2.0)

        # Im(J): use poq = 1 → cross term gives Im(ap*·am)
        Q_Im = _run(t_cross, np.ones(ne), poq_rho=1.0, pop_phi=0.0)
        ImJ = (sum_IIbar / 2.0) - Q_Im

        # Restore original phsp
        f.set_phsp(orig_phsp)

        return I, Ibar, ReJ, ImJ

    # ── plotting ──────────────────────────────────────────────────

    def plot_var(self, varfun, labels, lo, hi, bin_width, prefix,
                 legend=False, output="plots/", ranges=None,
                 group_labels=None, colors=None,
                 data_weight_extra=None, phsp_weight_extra=None,
                 cut_function=None,
                 smooth_sigma=None, unit="GeV", show_pull=False,
                 mc_uncert=False, fmt="png",
                 yscale=None, xscale=None, upper_ylim=None):
        """Plot variable(s) using pre-computed weights.

        Args:
            varfun: callable(dict) → list of arrays (one per subplot).
            labels: subplot titles.
            lo, hi: x range (fallback when *ranges* is None).
            bin_width: width of each histogram bin in x‑axis units.
            prefix: filename stem (saved as ``{prefix}.png``).
            legend: if True, draw legend on first subplot.
            output: output directory.
            ranges: optional list of ``(lo, hi)`` per subplot.
            group_labels, colors: override defaults.
            data_weight_extra, phsp_weight_extra: optional extra weights.
            smooth_sigma: sigma in x‑axis units for Gaussian smoothing.
            unit: physical unit for bin width in y-label (default "GeV").
            show_pull: if True, show pull (data−model)/σ below each panel.
            mc_uncert: if True, the pull/χ² error also includes the MC
                statistical uncertainty per bin —
                ``σ² = Σ_data w² + Σ_mc w²`` with ``w_mc = w_sig + w_bkg``
                (the signal and background are components of the SAME phsp
                event, so their weights add before squaring); default
                False (model exact, data-only errors).
            yscale, xscale: axis scales, e.g. ``"log"`` (default None keeps
                the historic linear axes); one value for every subplot or
                one entry per subplot.
            upper_ylim: cap for the y axis (same broadcasting as *yscale*).
        """
        if not self._ready:
            raise RuntimeError("call .compute() before .plot_var()")

        import matplotlib.pyplot as plt

        f = self.fitter
        colors = colors or plt.cm.tab20(np.linspace(0, 1, len(self.labels)))
        glabels = group_labels or self.labels

        # the plot data (pre-binning weighted samples) — shared with
        # PWStackPlotter so merged datasets bin exactly the same arrays
        data_weight_extra, phsp_weight_extra = self.resolved_extras(
            cut_function, data_weight_extra, phsp_weight_extra)
        smp = self.var_samples(varfun, data_weight_extra, phsp_weight_extra)
        return draw_var_figure(
            smp, labels, lo, hi, bin_width, prefix, ranges=ranges,
            legend=legend, output=output, fmt=fmt, group_labels=glabels,
            colors=colors, zorders=self._zorders, smooth_sigma=smooth_sigma,
            unit=unit, show_pull=show_pull, mc_uncert=mc_uncert,
            yscale=yscale, xscale=xscale, upper_ylim=upper_ylim)

    def plot_asymmetry(self, varfun, labels, lo, hi,
                       n_bins, prefix, tag_data=None, tag_phsp=None,
                       output="plots/", ranges=None,
                       data_weight_extra=None, phsp_weight_extra=None,
                       cut_function=None, fmt="png"):
        """Plot asymmetry ``(N(tag>0) - N(tag<0)) / (N(tag>0) + N(tag<0))``.

        When *tag_data* / *tag_phsp* are ``None`` (default), uses
        ``frac - 0.5`` (so ``frac == 0.5`` events are excluded from
        both sides — no tagging information).  Only the total model
        is shown (no group decomposition).

        Args:
            varfun: callable(dict) → list of arrays (one per subplot).
            labels, lo, hi, n_bins, prefix: see :meth:`plot_var`.
            tag_data: array of tag values for data (default: frac - 0.5).
            tag_phsp: array of tag values for phsp (default: frac - 0.5).
        """

        if not self._ready:
            raise RuntimeError("call .compute() before .plot_asymmetry()")
        if self._rec_active:
            raise NotImplementedError(
                "rec/original-row mode is supported by plot_var only")

        import matplotlib.pyplot as plt

        f = self.fitter
        wd_extra, extra = self.resolved_extras(
            cut_function, data_weight_extra, phsp_weight_extra,
            f._data_np, f._phsp_np)
        dw = f._data_np["weight"] * wd_extra

        # Default: centre frac on 0 so frac==0.5 → tag==0 (excluded from both sides)
        # frac = P(B0) in data → tag = frac - 0.5
        # so tag>0 selects B0-like (frac>0.5), tag<0 selects B0bar-like (frac<0.5)
        if tag_data is None:
            tag_data = f._data_np["frac"] - 0.5
        if tag_phsp is None:
            tag_phsp = f._phsp_np["frac"] - 0.5

        var_data = varfun(f._data_np)
        var_phsp = varfun(f._phsp_np)
        n_var = len(var_data)

        n_cols = min(3, n_var)
        n_rows = (n_var + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(6 * n_cols, 4.5 * n_rows),
                                 squeeze=False)

        for i in range(n_var):
            ax = axes.flatten()[i]
            d = var_data[i]
            p = var_phsp[i]
            xlo, xhi = (ranges[i] if ranges else (lo, hi))
            bins = np.linspace(xlo, xhi, n_bins + 1)
            bin_c = (bins[:-1] + bins[1:]) / 2

            # Data split by tag
            m1 = tag_data > 0
            m2 = tag_data < 0

            N1d, _ = np.histogram(d[m1], bins=bins, weights=dw[m1])
            N2d, _ = np.histogram(d[m2], bins=bins, weights=dw[m2])
            W1d, _ = np.histogram(d[m1], bins=bins, weights=dw[m1] ** 2)
            W2d, _ = np.histogram(d[m2], bins=bins, weights=dw[m2] ** 2)

            denom = N1d + N2d
            Ad = np.divide(N1d - N2d, denom, where=denom > 0, out=np.zeros_like(denom))
            # Error propagation: var(A) = 4/(N1+N2)^4 * (N2^2*W1 + N1^2*W2)
            numer = N2d**2 * W1d + N1d**2 * W2d
            var = np.divide(4.0 * numer, denom**4, where=denom > 0,
                            out=np.zeros_like(denom))
            Ad_err = np.sqrt(var)

            # Model split by tag (total fit only)
            pm1 = tag_phsp > 0
            pm2 = tag_phsp < 0

            N1m, _ = np.histogram(p[pm1], bins=bins,
                                  weights=extra[pm1] * self._P_total[pm1] * self._scale)
            N2m, _ = np.histogram(p[pm2], bins=bins,
                                  weights=extra[pm2] * self._P_total[pm2] * self._scale)
            denom_m = N1m + N2m
            Am = np.divide(N1m - N2m, denom_m, where=denom_m > 0,
                           out=np.zeros_like(denom_m))

            ax.errorbar(bin_c, Ad, yerr=Ad_err, fmt='o',
                        color='black', markersize=3, capsize=2, label='data')
            ax.step(bin_c, Am, where='mid', color='grey', linewidth=2,
                    label='total fit')
            ax.axhline(y=0, color='grey', linestyle=':', linewidth=1)

            ax.grid(True, alpha=0.3)
            ax.set_xlim(xlo, xhi)
            ax.set_xlabel(labels[i])
            ax.tick_params(labelsize=9)

        for i in range(n_var, n_rows * n_cols):
            axes.flatten()[i].set_visible(False)

        axes.flatten()[0].legend(fontsize=7, ncol=2)

        plt.tight_layout()
        path = os.path.join(output, prefix + "." + fmt)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved {path}")

    def plot_time_asymmetry(self, t_min=0, t_max=10, n_bins=20,
                            output="plots/", prefix="time_asym", params=None,
                            data_weight_extra=None, phsp_weight_extra=None,
                            cut_function=None, fmt="png"):
        """Plot time-dependent asymmetry using exact theoretical formula.

        Data: binned time asymmetry ``(N(tag>0) - N(tag<0))/(N(tag>0) + N(tag<0))``.

        Model: continuous curve from the fitted time parameters and
        the integrals I, Ī, J, scaled by dilution ``⟨|1-2·frac|⟩``.

        Args:
            t_min, t_max: time range.
            n_bins: number of time bins.
            output: output directory.
            prefix: filename stem.
            params: optional params dict (uses from fit_result if None).
            data_weight_extra: optional per-event weight for data.
            phsp_weight_extra: optional per-event weight for phsp
                (also applied in coefficient calculation).
        """
        import numpy as np
        import matplotlib.pyplot as plt

        f = self.fitter
        wd_extra, wp_extra = self.resolved_extras(
            cut_function, data_weight_extra, phsp_weight_extra,
            f._data_np, f._phsp_np)
        dw = f._data_np["weight"] * wd_extra
        frac_data = f._data_np["frac"]
        tag_data = frac_data - 0.5

        # ── Compute coefficients I, Ī, J (with optional extra phsp weight) ──
        I_val, Ibar_val, ReJ, ImJ = self.compute_coefficients(
            phsp_weight_extra=wp_extra)

        # ── Time parameters from the fit ──────────────────────────
        if params is None:
            params, _ = f.build_params(self.fit_result.x)
        sc = params["scalar"]
        gamma = float(sc[0])
        delta_gamma = float(sc[1])
        delta_m = float(sc[2])
        A_prod = float(sc[3])
        r = float(sc[4])
        phi = float(sc[5])

        # ── Dilution from data (common scale) ────────────────────
        tagged = np.abs(tag_data) > 1e-10
        dilution = float(np.mean(np.abs(1.0 - 2.0 * frac_data[tagged])))

        # ── Data asymmetry in time bins ───────────────────────────
        time_data = f._data_np["time"]
        bins = np.linspace(t_min, t_max, n_bins + 1)
        bin_c = (bins[:-1] + bins[1:]) / 2

        m1 = tag_data > 0
        m2 = tag_data < 0

        N1d, _ = np.histogram(time_data[m1], bins=bins, weights=dw[m1])
        N2d, _ = np.histogram(time_data[m2], bins=bins, weights=dw[m2])
        W1d, _ = np.histogram(time_data[m1], bins=bins, weights=dw[m1] ** 2)
        W2d, _ = np.histogram(time_data[m2], bins=bins, weights=dw[m2] ** 2)

        denom = N1d + N2d
        Ad = np.divide(N1d - N2d, denom, where=denom > 0, out=np.zeros_like(denom))
        numer = N2d**2 * W1d + N1d**2 * W2d
        var = np.divide(4.0 * numer, denom**4, where=denom > 0,
                        out=np.zeros_like(denom))
        Ad_err = np.sqrt(var)

        # ── Theoretical asymmetry curve ───────────────────────────
        I = I_val
        Ibar = Ibar_val
        r2 = r**2

        t_grid = np.linspace(t_min, t_max, 200)

        def P_of_t(t, I, Ibar, ReJ, ImJ):
            cht = np.cosh(t * delta_gamma / 2)
            ct = np.cos(t * delta_m)
            sht = np.sinh(t * delta_gamma / 2)
            st = np.sin(t * delta_m)
            expt = np.exp(-t * gamma)

            C_ang = np.cos(phi) * ReJ - np.sin(phi) * ImJ
            D_ang = np.cos(phi) * ImJ + np.sin(phi) * ReJ

            P1 = (I + r2 * Ibar) * cht
            P2 = (I - r2 * Ibar) * ct
            P3 = C_ang * sht
            P4 = D_ang * st
            P = expt * (P1 + P2 - 2.0 * r * P3 - 2.0 * r * P4)

            Pbar1 = (I / r2 + Ibar) * cht
            Pbar2 = (I / r2 - Ibar) * ct
            Pbar3 = C_ang * sht
            Pbar4 = D_ang * st
            Pbar = expt * (Pbar1 - Pbar2 - 2.0 / r * Pbar3 + 2.0 / r * Pbar4)

            return P, Pbar

        P_t, Pbar_t = P_of_t(t_grid, I, Ibar, ReJ, ImJ)
        A_theory = np.divide(P_t - Pbar_t, P_t + Pbar_t,
                             where=(P_t + Pbar_t) > 0, out=np.zeros_like(P_t))
        A_model = A_theory * dilution

        # ── Plot ──────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.errorbar(bin_c, Ad, yerr=Ad_err, fmt='o',
                    color='black', markersize=4, capsize=2, label='data')
        ax.plot(t_grid, A_model, '-', color='grey', linewidth=2,
                label=f'model (dil={dilution:.3f})')
        ax.axhline(y=0, color='grey', linestyle=':', linewidth=1)
        ax.set_xlabel('time')
        ax.set_ylabel('asymmetry')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        path = os.path.join(output, prefix + "." + fmt)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved {path}")


    def plot_2d(self, varfun, labels, prefix, binning=[[2, 2]] * 3,
                output="plots/", data_weight_extra=None,
                phsp_weight_extra=None, cut_function=None, cmap="jet",
                plot_scatter=True,
                scatter_style={"s": 1, "c": "black"}, scatter_step=1, fmt="png", ax=None,
                x_range=None, y_range=None,
                boundary=None, boundary_style=None, plot_figs=None,
                mc_uncert=False):
        """2D adaptive-bin pull plot: data scatter + total-fit pull grid.

        Splits the (var1, var2) plane adaptively (equal-quantile bins,
        following ``tf_pwa``'s ``plot_function_2dpull``).  Each bin is a
        rectangle colored by the pull::

            pull = (sum w_data - sum w_fit) / sqrt(var)

        where ``w_fit = P_total * scale`` (P_total already phsp_w-weighted
        by compute()) (+ bkg if present) and ``var = Σ w_data²``; with
        ``mc_uncert=True`` the signal and background MC statistical
        variances are added: ``var += Σ w_sig² + Σ w_bkg²`` (the same
        convention as the 1D pull panels).  A data scatter overlay and a
        colorbar are drawn.

        Args:
            varfun: callable(dict) -> ``[var1_data, var2_data]``.
            labels: ``[var1_label, var2_label]``.
            prefix: filename stem.
            binning: adaptive split levels (default ``[[2,2]]*3``).
            output: output directory.
            data_weight_extra, phsp_weight_extra: optional weights.
            cmap: colormap for the pull rectangles.
            plot_scatter: draw data scatter points on top.
            scatter_style: dict passed to ``ax.scatter``.  The point
                layer is rasterized by default (tiny pdf/svg files for
                multi-million-event scatters); pass
                ``{"rasterized": false}`` to keep the points vector.
            boundary: analytic 3-body Dalitz boundary — either two system
                names ``[a, b]`` (resolved via
                :func:`dalitz_boundary_masses`, rule (A,B)+(B,C)) or four
                masses ``[m0, m1, m2, m3]``.  The axes must carry the
                corresponding squared masses (``m(a)**2`` vs ``m(b)**2``,
                tf-pwa convention).  ``None`` = no curve.
            boundary_style: dict merged over the default
                ``{"color": "gray", "alpha": 0.5, "zorder": 3}``.
            mc_uncert: if True, the bin error also includes the MC
                (signal + background) statistical uncertainty —
                ``σ² = Σ_data w² + Σ_mc w²`` with ``w_mc = w_sig + w_bkg``
                (one phsp event carries one total model weight, so the two
                components add before squaring); default False (model exact,
                data-only errors), matching the 1D panels.
            plot_figs: tf-pwa ``plot_figs`` selection — ``None`` (default)
                draws only the pull panel as ``{prefix}.{fmt}``; a list
                selects the figures to write: ``"pull"`` (adaptive pull,
                ``{prefix}.{fmt}``), ``"data"`` (scatter),
                ``"data_hist"`` (weighted 2D data histogram),
                ``"fitted"`` (weighted 2D fit histogram, incl. bkg),
                ``"sideband_hist"`` (bkg, only when bkg is present) — the
                extras are saved as ``{prefix}_{name}.{fmt}``.  The
                boundary curve is drawn on every selected figure.  Extras
                require *output*; with an external *ax* only ``"pull"``
                is drawn.
        Returns:
            the per-bin pull list when the pull panel is drawn, else None.
        """
        if not self._ready:
            raise RuntimeError("call .compute() before .plot_2d()")
        import matplotlib.pyplot as plt
        import matplotlib as mpl
        import matplotlib.patches as mpatches

        f = self.fitter
        # rec mode: variables (and their weight vectors) read from the
        # use_rec arrays — compute() has already reduced the weights to
        # those rows, so rows align 1:1 with the reduced _P_total/_bkg_var.
        dn = self.data_var_np if self.data_var_np is not None else f._data_np
        pv = self.phsp_var_np if self.phsp_var_np is not None else f._phsp_np
        wd_extra, extra = self.resolved_extras(
            cut_function, data_weight_extra, phsp_weight_extra, dn, pv)
        dw = dn["weight"] * wd_extra

        d1, d2 = varfun(dn)
        p1, p2 = varfun(pv)

        # Data (cut zero weights)
        cut = dw != 0
        x, y = d1[cut], d2[cut]
        w = dw[cut]

        # Total-fit weight (already phsp_w-weighted per row by compute())
        w_sig = extra * self._P_total * self._scale
        w_bkg = np.zeros_like(w_sig)
        if self._bkg_norm > 0:
            w_bkg = extra * self._bkg_var * self._bkg_normaliser()
        w_fit = w_sig + w_bkg

        xlo0, xhi0 = x_range if x_range is not None else (np.min(p1), np.max(p1))
        ylo0, yhi0 = y_range if y_range is not None else (np.min(p2), np.max(p2))
        # ── shared: boundary curve + axes on any figure ──────────────
        def _finish(ax2, fig2, title):
            if boundary is not None:
                if (len(boundary) == 2
                        and all(isinstance(s, str) for s in boundary)):
                    masses = dalitz_boundary_masses(self.fitter.model,
                                                    *boundary)
                elif len(boundary) == 4:
                    masses = [float(m) for m in boundary]
                else:
                    raise ValueError(
                        "boundary must be 2 particle names or 4 masses "
                        f"[m0, m1, m2, m3], got {boundary!r}")
                s12, s23_lo, s23_hi = dalitz_boundary(*masses)
                style = {"color": "gray", "alpha": 0.5, "zorder": 3}
                if boundary_style:
                    style.update(boundary_style)
                ax2.plot(s12, s23_lo, **style)
                ax2.plot(s12, s23_hi, **style)
            ax2.set_xlim(xlo0, xhi0)
            ax2.set_ylim(ylo0, yhi0)
            ax2.set_xlabel(labels[0])
            ax2.set_ylabel(labels[1])
            if title is not None:
                ax2.set_title(title)

        figs = list(plot_figs) if plot_figs is not None else ["pull"]
        pulls = None

        # rasterize the point layer by default: a multi-million-row data
        # scatter saved to pdf/svg otherwise emits one vector marker per
        # event (~8 MB files); rasterizing embeds the points as a
        # dpi=150 bitmap (~100-300 KB) while the pull rectangles,
        # colorbar, boundary and labels stay vector.  Override per
        # config via scatter_style (e.g. rasterized: false).
        sc_style = {"s": 1, "c": "black", "rasterized": True}
        sc_style.update(scatter_style or {})

        if "pull" in figs:
            base_bound = ((xlo0 - 1e-6, ylo0 - 1e-6),
                          (xhi0 + 1e-6, yhi0 + 1e-6))
            bounds, _ = adaptive_split_bound(np.array([x, y]), binning,
                                             base_bound)

            pulls = []
            for bnd in bounds:
                xlo, ylo = bnd[0]
                xhi, yhi = bnd[1]
                mask_d = (x >= xlo) & (x < xhi) & (y >= ylo) & (y < yhi)
                mask_p = (p1 >= xlo) & (p1 < xhi) & (p2 >= ylo) & (p2 < yhi)
                ndata = float(np.sum(w[mask_d]))
                nmc = float(np.sum(w_fit[mask_p]))
                # bin variance: data (weighted) √Σw², plus the signal and
                # background MC statistical variances when requested
                var = float(np.sum(w[mask_d] ** 2))
                if mc_uncert:
                    # one event = one model weight (sig + bkg components)
                    mc_w = w_sig[mask_p] + w_bkg[mask_p]
                    var += float(np.sum(mc_w ** 2))
                err = var ** 0.5
                pulls.append((ndata - nmc) / err if err > 0 else 0.0)

            max_weight = max(np.max(np.abs(pulls)), 5)
            my_cmap = plt.get_cmap(cmap)

            if ax is None:
                fig, ax = plt.subplots(figsize=(6, 5.5))
            else:
                fig = ax.get_figure()
            if plot_scatter:
                ax.scatter(x[::scatter_step], y[::scatter_step],
                           **sc_style)
            for bnd, pull in zip(bounds, pulls):
                xlo, ylo = bnd[0]
                xhi, yhi = bnd[1]
                rect = mpatches.Rectangle(
                    (xlo, ylo), xhi - xlo, yhi - ylo, linewidth=1,
                    facecolor=my_cmap(pull / max_weight / 2 + 0.5),
                    edgecolor="none", zorder=-1)
                ax.add_patch(rect)

            normal = mpl.colors.Normalize(vmin=-max_weight, vmax=max_weight)
            im = mpl.cm.ScalarMappable(norm=normal, cmap=my_cmap)
            fig.colorbar(im, ax=ax)
            chi_title = r"$\chi^2/Nbins={:.2f}/{}$".format(
                np.sum(np.abs(pulls) ** 2), len(bounds))
            if mc_uncert:
                chi_title += " (data+MC)"
            _finish(ax, fig, chi_title)

            if output is not None:
                path = os.path.join(output, prefix + "." + fmt)
                fig.savefig(path, dpi=150, bbox_inches="tight")
                if ax is None:
                    plt.close(fig)
                print(f"  saved {path}")

        # ── extra tf-pwa plot_figs (file-oriented; need output) ──────
        if output is not None:
            for name in [f for f in figs if f != "pull"]:
                fig2, ax2 = plt.subplots(figsize=(6, 5.5))
                title = None
                if name == "data":
                    ax2.scatter(x, y, **sc_style)
                    title = "data"
                elif name == "data_hist":
                    h = ax2.hist2d(x, y, bins=100, weights=w, cmap=cmap,
                                   cmin=1e-12)
                    fig2.colorbar(h[3], ax=ax2)
                    title = "data"
                elif name == "fitted":
                    h = ax2.hist2d(p1, p2, bins=100, weights=w_fit,
                                   cmap=cmap, cmin=1e-12)
                    fig2.colorbar(h[3], ax=ax2)
                    title = "fitted"
                elif name == "sideband_hist":
                    if self._bkg_norm <= 0:
                        plt.close(fig2)
                        print(f"  sideband_hist skipped ({prefix}): "
                              f"no background in the fit")
                        continue
                    h = ax2.hist2d(p1, p2, bins=100, weights=self._bkg_var,
                                   cmap=cmap, cmin=1e-12)
                    fig2.colorbar(h[3], ax=ax2)
                    title = "sideband"
                else:
                    plt.close(fig2)
                    raise ValueError(
                        f"unknown plot_figs entry {name!r}; choose from "
                        f"pull/data/data_hist/fitted/sideband_hist")
                _finish(ax2, fig2, title)
                path = os.path.join(output, f"{prefix}_{name}.{fmt}")
                fig2.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig2)
                print(f"  saved {path}")

        return pulls


    def plot_stacked_perm(self, varfun, xlabel, lo, hi, bin_width,
                          prefix, output="plots/",
                          data_weight_extra=None, phsp_weight_extra=None,
                          cut_function=None,
                          smooth_sigma=None, unit="GeV", scales=None,
                          show_pull=False, legend=False,
                          fmt="png"):
        """Plot stacked histogram from permutation-equivalent variables.

        All arrays returned by *varfun* are flattened together: weights
        are repeated so each event contributes to every permutation bin.
        Errors propagate via ``√Σ w²`` over the flattened set.

        With *scales*, each permutation is multiplied by its scale factor
        before summing, e.g. ``scales=[1, -1]`` gives ``mass1 - mass2``.

        Args:
            varfun: callable(dict) → list of arrays (same length).
            xlabel: x-axis label.
            lo, hi: x range.
            bin_width: width of each histogram bin in x‑axis units.
            prefix: filename stem.
            output: output directory.
            data_weight_extra, phsp_weight_extra: optional extra weights.
            smooth_sigma: sigma in x‑axis units for Gaussian smoothing.
            unit: physical unit for bin width in y-label (default "GeV").
            scales: optional list of scale factors for each permutation.
            show_pull: if True, show pull (data−model)/σ below the panel.
        """
        if not self._ready:
            raise RuntimeError("call .compute() before .plot_stacked_perm()")
        if self._rec_active:
            raise NotImplementedError(
                "rec/original-row mode is supported by plot_var only")

        import matplotlib.pyplot as plt
        from scipy.interpolate import CubicSpline

        f = self.fitter
        wd_extra, extra = self.resolved_extras(
            cut_function, data_weight_extra, phsp_weight_extra,
            f._data_np, f._phsp_np)
        dw = f._data_np["weight"] * wd_extra

        var_data = varfun(f._data_np)
        var_phsp = varfun(f._phsp_np)
        n_p = len(var_data)
        if scales is not None:
            assert len(scales) == n_p, "scales length must match number of permutations"
        scl = np.ones(n_p) if scales is None else np.array(scales, dtype=np.float64)

        n_bins = max(1, int(round((hi - lo) / bin_width)))
        hi = lo + n_bins * bin_width
        bins = np.linspace(lo, hi, n_bins + 1)
        bin_c = (bins[:-1] + bins[1:]) / 2

        # ── data histogram ────────────────────────────────────────
        # Flatten perms, apply per-perm scale, tile weights
        d_all = np.concatenate(var_data)
        dw_all = np.concatenate([dw * s for s in scl])
        dy, _ = np.histogram(d_all, bins=bins, weights=dw_all)

        # Variance: per-event, per-bin with scales
        bin_idx = np.column_stack([np.digitize(arr, bins) - 1 for arr in var_data])
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)  # protect against out-of-range
        indicator = np.zeros((len(dw), n_bins), dtype=np.float64)
        for p in range(n_p):
            np.add.at(indicator, (np.arange(len(dw)), bin_idx[:, p]), scl[p])
        var_bin = np.sum((dw[:, None] * indicator) ** 2, axis=0)

        # ── model histograms (with per-perm scales) ───────────────
        p_all = np.concatenate(var_phsp)
        pw_all_sig = np.concatenate([extra * self._P_total * self._scale * s
                                     for s in scl])

        bkg_scale = self._bkg_normaliser()
        pw_all_bkg = np.concatenate([extra * self._bkg_var * bkg_scale * s
                                     for s in scl])

        glabels = self.labels
        gcolors = plt.cm.tab20(np.linspace(0, 1, len(glabels)))
        pw_all_groups = [
            np.concatenate([extra * Pg * self._scale * s for s in scl])
            for Pg in self._P_groups
        ]

        sig, _ = np.histogram(p_all, bins=bins, weights=pw_all_sig)
        bkg_y, _ = np.histogram(p_all, bins=bins, weights=pw_all_bkg)
        tot = sig + bkg_y
        gys = [np.histogram(p_all, bins=bins, weights=gw)[0] for gw in pw_all_groups]

        # ── smoothing helper for PW groups only ───────────────────
        def _smooth_group(arr):
            if smooth_sigma is None or smooth_sigma <= 0:
                return arr, bin_c, False
            x_fine = np.linspace(lo, hi, n_bins * 10)
            dx = bin_c[:, None] - x_fine[None, :]
            sigma = smooth_sigma * bin_width
            sm = np.dot(arr, np.exp(-0.5 * (dx / sigma)**2))
            sm *= bin_width / (np.sqrt(2 * np.pi) * sigma)
            return sm, x_fine, True

        n_ax = 2 if show_pull else 1
        if show_pull:
            fig = plt.figure(figsize=(6, 5))
            ax = plt.subplot2grid((4, 1), (0, 0), rowspan=3)
            ax_pull = plt.subplot2grid((4, 1), (3, 0), rowspan=1, sharex=ax)
        else:
            fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.errorbar(bin_c, dy, yerr=np.sqrt(var_bin), fmt='o',
                    color='black', markersize=3, capsize=2, label='data')
        # Background fill — no edge lines
        ax.fill_between(bin_c, 0, bkg_y, step='mid', alpha=0.3,
                        color='C3', edgecolor='none', linewidth=0, label='bkg')
        # Total fit — step
        ax.step(bin_c, tot, where='mid', color='grey', linewidth=2,
                label='total fit')
        # PW groups — smooth if requested, else step
        for gy, c, lab, zo in zip(gys, gcolors, glabels, self._zorders):
            y_plot, x_plot, is_smooth = _smooth_group(gy)
            if is_smooth:
                ax.plot(x_plot, np.maximum(y_plot, 0), '-', color=c, linewidth=1.5,
                        label=lab, zorder=zo)
            else:
                ax.step(bin_c, gy, where='mid', color=c, linewidth=1.5,
                        label=lab, zorder=zo)
        ax.set_xlim(lo, hi)
        y_bottom = None if any(s < 0 for s in scl) else 0
        ax.set_ylim(y_bottom, None)

        if show_pull:
            # Pull below
            ax.tick_params(labelbottom=False, direction="in")
            pull_den = np.clip(np.sqrt(var_bin), 1.0, None)
            pull = (dy - tot) / pull_den
            pmax = max(np.nanmax(np.abs(pull)), 5)
            ax.set_title(rf"$\chi^2$/ndf = {np.nansum(pull**2):.1f}/{np.sum(var_bin > 0)}",
                         fontsize=9)
            ax_pull.bar(bin_c, pull, width=np.diff(bins), alpha=0.5,
                        color='grey', edgecolor='none')
            ax_pull.axhline(y=0, color='black', linewidth=0.5)
            ax_pull.axhline(y=3, color='red', linestyle=':', linewidth=0.8)
            ax_pull.axhline(y=-3, color='red', linestyle=':', linewidth=0.8)
            ax_pull.axhline(y=5, color='red', linestyle=':', linewidth=0.5)
            ax_pull.axhline(y=-5, color='red', linestyle=':', linewidth=0.5)
            ax_pull.set_ylim(-pmax, pmax)
            ax_pull.set_xlim(lo, hi)
            ax_pull.minorticks_on()
            ax_pull.tick_params(direction="in")
            ax_pull.set_ylabel("pull", fontsize=9)
            ax_pull.tick_params(labelsize=8)
            xl = xlabel if not unit else f"{xlabel} ({unit})"
            ax_pull.set_xlabel(xl)
            fig.subplots_adjust(hspace=0)
        else:
            xl = xlabel if not unit else f"{xlabel} ({unit})"
            ax.set_xlabel(xl)
        bw = (hi - lo) / n_bins
        yl = f"Events / ({bw:.3f})" if not unit else f"Events / ({bw:.3f} {unit})"
        ax.set_ylabel(yl)
        if legend:
            ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # Save
        path = os.path.join(output, prefix + "." + fmt)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  saved {path}")
