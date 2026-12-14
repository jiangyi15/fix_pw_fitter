"""Decay-tree interpretation.

Turns the raw ``decay:`` / ``particle:`` declarations into an object: the
decay structure, the resonance-resolved chains, and the stable topology
index.

:class:`DecayTree` is a pure value object built from the declarations only —
it depends on neither the kernel config, nor the parameter surface, nor any
backend.  :class:`~tabpwa.config_loader.Config` composes it and keeps the
legacy attribute names (``full_decay``, ``decay_struct``, ``topo_index``, …)
as aliases for backward compatibility.
"""
import itertools
import math

from .particle_model import build_particle
from .param import Transform

__all__ = [
    "Particle", "Decay", "DecayChain", "DecayGroup",
    "DecayTree", "build_decay_struct", "get_decay_chains",
    "build_decay_chains", "get_topo_index", "replace_chain",
    "ls_selector_qr", "helicity_rows", "cg_matrix",
    "DecayModel", "LSDecayModel", "ALL_DECAY_MODELS",
    "register_decay_model", "build_decay_model",
    "ALL_LS_SELECTORS", "register_ls_selector", "apply_ls_selector",
    "ALL_COUPLING_BASES", "register_coupling_basis",
    "coupling_basis_of", "build_coupling_transform",
    "DecayHelicityTransform",
]


class Particle:
    def __init__(self, name, **kwargs):
        self.name = name
        self._decays = []
        for k, v in kwargs.items():
            setattr(self, k, v)
        if not hasattr(self, 'display'):
            from tabpwa.utils import fmt_particle
            self.display = fmt_particle(name, full=True)

    def add_decay(self, decay):
        """Register a Decay in this particle if no identical decay exists."""
        out_names = tuple(o.name for o in decay.outs)
        for d in self._decays:
            if tuple(o.name for o in d.outs) == out_names:
                return  # already registered
        self._decays.append(decay)

    @property
    def external_spins(self):
        """``spins`` only for a FINAL-STATE particle; ``None`` for a resonance.

        ``spins`` is an external-state declaration, so it must not narrow an
        internal daughter's helicity sum; the particle decides whether it is
        one (it owns ``_decays``).
        """
        return None if self._decays else getattr(self, "spins", None)

    def __str__(self):
        return self.name


class Decay:
    def __init__(self, core, outs, **kwargs):
        self.core = core
        self.outs = outs
        self._model = None            # a registered DecayModel, built eagerly by
        core.add_decay(self)          # `build_decay_chains` (lazy otherwise)
        for k, v in kwargs.items():
            setattr(self, k, v)

    def get_model(self):
        """The registered :class:`DecayModel` of this vertex."""
        if self._model is None:
            self._model = build_decay_model(self)
        return self._model

    def get_ls_list(self):
        """The partial waves — the decay model's list (default: ``ls``).

        See :class:`LSDecayModel.get_ls_list` for the parity/``p_break``/
        ``ls_selector`` rules.
        """
        return self.get_model().get_ls_list()

    def get_ls_names(self):
        return self.get_model().get_ls_names()

    def __str__(self):
        return f"{self.core}->" + "+".join([str(i) for i in self.outs])



# ── decay models (the vertex's behaviour, like a particle model) ───────
ALL_DECAY_MODELS = {}


class DecayModel:
    """A registered model for ONE decay vertex (design: docs/design/decay_model_design.md).

    The model owns the vertex's BEHAVIOUR — which partial waves exist, their
    names, the barrier it delegates to, and (optionally) the coupling
    transform — while the :class:`Decay` object stays a value.  The default
    ``ls`` (the LS partial-wave enumeration) reproduces the historical
    ``Decay.get_ls_list``; the COUPLING basis is a separate, declared choice
    (``coupling:``), not part of the model's identity.
    """

    name = "ls"

    def __init__(self, decay):
        self.decay = decay

    # -- the basis ------------------------------------------------------
    def get_ls_list(self):
        raise NotImplementedError

    def get_ls_names(self):
        """The coupling BASE names (one per LS combination)."""
        prefix = str(self.decay).replace("+", ".")
        return [f"{prefix}_g_ls_{i}" for i in range(len(self.get_ls_list()))]

    # -- the barrier: DELEGATE to the separate barrier model ------------
    def barrier(self, L):
        from tabpwa.bw_form_factor import decay_barrier
        return decay_barrier(self.decay, L)

    # -- the coupling parameterization (optional, MODEL-AGNOSTIC) ------
    def make_coupling_transform(self):
        """None, or the Transform of the coupling basis the DECAY declares.

        The model does not choose a basis: the decay entry says which one
        (``coupling: <name>``, looked up in the coupling-basis registry), and
        this implementation builds it.  A model that cannot express a declared
        basis is refused by the registry, not silently ignored.
        """
        return build_coupling_transform(self.decay)

    def __repr__(self):
        return f"<{type(self).__name__} {self.decay}>"


def register_decay_model(name):
    """Decorator: register a :class:`DecayModel` subclass under *name*."""
    def _f(cls):
        if not issubclass(cls, DecayModel):
            raise TypeError(
                f"decay model {cls.__name__} must subclass DecayModel")
        ALL_DECAY_MODELS[str(name).strip().lower()] = cls
        return cls
    return _f


# ── LS selectors (a declared reduction of the partial-wave list) ───────
ALL_LS_SELECTORS = {}


def register_ls_selector(name):
    """Decorator: register ``(decay, ls_list) -> ls_list`` as an LS selector."""
    def _f(fn):
        ALL_LS_SELECTORS[str(name).strip().lower()] = fn
        return fn
    return _f


def apply_ls_selector(decay, ls_list):
    """Apply the selector the DECAY entry declares (``ls_selector: <name>``).

    No declaration returns the list unchanged; an unknown name raises with the
    registered list, so a typo is not silently ignored.  The model calls this
    unconditionally — it names no selector itself.
    """
    spec = getattr(decay, "ls_selector", None)
    if spec is None:
        return ls_list
    name = str(spec).strip().lower()
    fn = ALL_LS_SELECTORS.get(name)
    if fn is None:
        raise ValueError(
            f"ls_selector {spec!r}: registered {sorted(ALL_LS_SELECTORS)}")
    return fn(decay, ls_list)


# ── coupling bases (a re-parameterization of a vertex's couplings) ─────
ALL_COUPLING_BASES = {}


def register_coupling_basis(name):
    """Decorator: register a ``decay -> Transform`` factory as a coupling basis."""
    def _f(factory):
        ALL_COUPLING_BASES[str(name).strip().lower()] = factory
        return factory
    return _f


def coupling_basis_of(decay):
    """The coupling basis the DECAY entry declares, or ``None``.

    One spelling is chosen by the entry: ``coupling: <name>`` (a registry
    name).  ``helicity_params: true`` is the historical alias of
    ``coupling: helicity``, kept so a shipped config is unchanged; it is a
    CONFIG spelling, not a model's decision.
    """
    spec = getattr(decay, "coupling", None)
    if spec is None and getattr(decay, "helicity_params", False):
        spec = "helicity"
    if isinstance(spec, dict):
        spec = spec.get("name", spec.get("basis"))
    if spec is None or spec is False:
        return None
    return str(spec).strip().lower()


def build_coupling_transform(decay, name=None):
    """Build the declared coupling basis of *decay* (``None`` = the plain one).

    Unknown names fail with the registered list, so a typo is not a silently
    ignored opt-in.
    """
    if name is None:
        name = coupling_basis_of(decay)
    if name is None:
        return None
    factory = ALL_COUPLING_BASES.get(str(name).strip().lower())
    if factory is None:
        raise ValueError(
            f"coupling basis {name!r}: registered "
            f"{sorted(ALL_COUPLING_BASES)}")
    return factory(decay)


@register_decay_model("ls")
class LSDecayModel(DecayModel):
    """The default: parity-filtered LS waves, ``p_break``, ``ls_selector``.

    The name says what the model enumerates — LS partial waves — not which
    coupling basis the decay later declares; ``g_ls`` is the plain one and
    ``coupling: helicity`` rebases it to ``H``.
    """

    def get_ls_list(self):
        """``[(l, s)]`` for this vertex — ``s`` may be half-integral.

        The spins are read through :func:`~tabpwa.helicity_angle.to_spin`, so
        ``J: "1/2"`` works: ``s`` steps by 1 from ``|jb-jc|`` (a half-integer
        when the daughters' spins differ by an odd number of halves) and the
        ORBITAL ``l`` is an integer in ``[ceil|ja-s|, floor(ja+s)]``.  For
        integer spins every bound is integral and the list is exactly the old
        ``range(int|ja-s|, int(ja+s)+1)``.

        ``ls_selector: <name>`` (the decay kwarg, i.e. the dict inside the
        decay entry) is applied through the selector registry — ``qr`` keeps
        only an INDEPENDENT LS basis (see :func:`ls_selector_qr`), removing the
        ``g_ls`` directions that are flat in the helicity amplitudes.  The
        model resolves the DECLARED name and hard-codes no selector.
        """
        # `p_break` and `ls_selector` are CONSTRUCTION-time kwargs (`Decay` is
        # built from the config and never mutated), so one cache per object is
        # enough; a selected list costs a small QR to build.
        cached = getattr(self, "_ls_list_cache", None)
        if cached is not None:
            return cached
        from tabpwa.helicity_angle import to_spin

        ja = to_spin(self.decay.core.J)
        jb = to_spin(self.decay.outs[0].J)
        jc = to_spin(self.decay.outs[1].J)
        pa = getattr(self.decay.core, "P", None)
        pb = getattr(self.decay.outs[0], "P", None)
        pc = getattr(self.decay.outs[1], "P", None)
        ls_list = []
        s = abs(jb - jc)
        while s <= jb + jc:
            lo = math.ceil(float(abs(ja - s)))
            hi = math.floor(float(ja + s))
            for l in range(lo, hi + 1):
                if not getattr(self.decay, "p_break", False):
                    if (pa is not None and pb is not None and pc is not None):
                        if l % 2 == (1 if pa * pb * pc == 1 else 0):
                            continue
                # keep INTEGRAL s as an int: the wave names are built from
                # these tuples and a shipped config's metadata must not move
                ls_list.append((l, int(s) if s.denominator == 1 else s))
            s += 1
        ls_list = apply_ls_selector(self.decay, ls_list)
        self._ls_list_cache = ls_list
        return ls_list



# Legacy TFPWA decay-model annotations the shipped 4pi configs carry
# (`model: gls_cpv_aabar`); this tree's vertex is the plain helicity one, so
# they select it.  Kept as aliases so an existing config is unchanged.
for _legacy_name in ("gls_cpv_aabar",):
    ALL_DECAY_MODELS[str(_legacy_name).strip().lower()] = LSDecayModel


def build_decay_model(decay, model=None):
    """Build the registered decay model of *decay* (``model:`` kwarg, default
    ``ls``).  Unknown names fail with the registered list."""
    if model is None:
        model = getattr(decay, "model", "ls")
    name = str(model).strip().lower()
    cls = ALL_DECAY_MODELS.get(name)
    if cls is None:
        raise ValueError(
            f"decay model {name!r}: registered {sorted(ALL_DECAY_MODELS)}")
    return cls(decay)


# ── the LS -> helicity matrix (shared by the selector and the H basis) ──
def helicity_rows(decay):
    """The daughters' helicity combinations the amplitude sums over.

    ``|λ1-λ2| <= Ja``; one of ``±(λ1,λ2)`` unless ``p_break``; a daughter's
    ``spins`` (an EXTERNAL-state declaration) narrows it only for a LEAF,
    matching the amplitude.
    """
    from tabpwa.helicity_angle import helicity_values, to_spin

    ja = to_spin(decay.core.J)
    jb = to_spin(decay.outs[0].J)
    jc = to_spin(decay.outs[1].J)

    hel = []
    for lb in helicity_values(jb, decay.outs[0].external_spins):
        for lc in helicity_values(jc, decay.outs[1].external_spins):
            if abs(lb - lc) > ja:
                continue
            if not getattr(decay, "p_break", False) and (-lb, -lc) in hel:
                continue
            hel.append((lb, lc))
    return hel


def cg_matrix(decay, ls_list):
    """``M[(l,s),(λ1,λ2)]`` — the ``g_ls`` pre-factor of the amplitude.

    ``sqrt((2l+1)/(2Ja+1))·<J1 λ1; J2 -λ2|s δ>·<l 0; s δ|Ja δ>``, ``δ=λ1-λ2``;
    ``vertex_amplitude / D^{Ja*}`` equals its entries.
    """
    import math

    import numpy as np

    from tabpwa.helicity_angle import cg, to_spin

    ja = to_spin(decay.core.J)
    jb = to_spin(decay.outs[0].J)
    jc = to_spin(decay.outs[1].J)
    hel = helicity_rows(decay)
    m = np.zeros((len(hel), len(ls_list)), dtype=float)
    for i, (lb, lc) in enumerate(hel):
        delta = lb - lc
        for j, (l, s) in enumerate(ls_list):
            m[i, j] = (math.sqrt((2 * l + 1) / (2 * ja + 1))
                       * cg(jb, lb, jc, -lc, s, delta)
                       * cg(l, 0, s, delta, ja, delta))
    return m


def ls_selector_qr(decay, ls_list):
    """An INDEPENDENT ``(l, s)`` basis for *decay* (TFPWA's ``ls_selector: qr``).

    The LS -> helicity matrix is

        M[(l,s),(λb,λc)] = sqrt((2l+1)/(2Ja+1))
                           * <Jb λb; Jc -λc | s δ> * <l 0; s δ | Ja δ>,

    ``δ = λb - λc`` (the pre-factor of ``g_ls`` in the amplitude).  Its RANK is
    the number of independent helicity amplitudes, so an LS pair beyond it is a
    FLAT direction in ``g_ls`` — a fit parameter that cannot be measured.  The
    QR's pivot columns (the first nonzero of each row of R, TFPWA's selection)
    are such a basis; they are returned in the ORIGINAL (ascending) LS order,
    so the kept ``g_ls_i`` names are a stable subsequence.

    The helicity list is the daughters' combinations with ``|λb-λc| <= Ja``
    (one of ``±(λb,λc)`` unless ``p_break``), exactly the set the amplitude
    sums over.  A daughter's ``spins`` (an EXTERNAL-state declaration) narrows
    it only for a LEAF daughter, matching the amplitude; an all-zero matrix (a
    coupling forbidden outright) returns an EMPTY list, so the decay is refused
    instead of carrying a dead parameter.
    """
    import numpy as np

    if not helicity_rows(decay):
        return []                      # a coupling forbidden outright
    if not ls_list:
        return []
    m = cg_matrix(decay, ls_list)
    # TFPWA's selection: the pivot column of each row of R (the first nonzero),
    # i.e. the FIRST independent columns in the LS order.  A full-rank basis
    # (the usual case) keeps every pair; only m < n (or a rank-deficient CG
    # matrix, e.g. a photon's restricted helicities) drops the tail.
    _q, r = np.linalg.qr(m)
    scale = float(np.abs(r).max()) if r.size else 1.0
    tol = max(m.shape) * np.finfo(float).eps * max(scale, 1.0)
    keep = []
    for i in range(r.shape[0]):
        nz = np.flatnonzero(np.abs(r[i]) > tol)
        if nz.size:
            keep.append(int(nz[0]))
    return [ls_list[i] for i in sorted(set(keep))]



class DecayHelicityTransform(Transform):
    """The per-decay ``H_{λ1,λ2} -> g_ls`` couplers (design §3).

    ``g = A⁻¹·H`` with ``A`` the LS -> helicity matrix on ``rank`` independent
    ROWS.  The backward receives the g slots' POLAR cotangents
    ``(∂Q/∂r, ∂Q/∂θ)`` and reconstructs ``w = e^{-iθ}(∂Q/∂r - i·∂Q/∂θ/r)``,
    then applies ``A⁻ᵀ`` and hands the H slots their cotangents.  At
    ``g = 0`` the pair carries only the radial component (``∂Q/∂θ ≡ 0``
    there), so the quotient is set to 0 — the minimal-norm / radial-projection
    CONVENTION, not the exact cotangent (design §3.2.1, open).
    Requires ``len(ls) == rank`` — ``ls_selector: qr`` guarantees it when the
    full list is redundant.
    """

    _has_inverse = False

    def __init__(self, decay):
        import numpy as np

        from tabpwa.param import complex_tail

        self.decay = decay
        ls = list(decay.get_ls_list())
        hel = helicity_rows(decay)
        m = cg_matrix(decay, ls)
        rank = int(np.linalg.matrix_rank(m)) if m.size else 0
        if len(ls) != rank:
            raise ValueError(
                f"{decay}: the helicity coupling basis needs an independent LS "
                f"basis ({len(ls)} waves, rank {rank}); set ls_selector: qr")
        # independent ROWS: the same first-nonzero pivot rule as the selector
        q, r = np.linalg.qr(m.T)
        scale = float(np.abs(r).max()) if r.size else 1.0
        tol = max(m.shape) * np.finfo(float).eps * max(scale, 1.0)
        rows = []
        for i in range(r.shape[0]):
            nz = np.flatnonzero(np.abs(r[i]) > tol)
            if nz.size:
                rows.append(int(nz[0]))
        rows = sorted(set(rows))
        if len(rows) != len(ls):
            raise ValueError(
                f"{decay}: could not pick {len(ls)} independent helicity rows")
        a = m[rows, :]
        self.rows = rows
        self.hel = [hel[i] for i in rows]
        self.A = a
        self.A_inv = np.linalg.inv(a)
        self.A_T = np.linalg.inv(a).T
        mag, phase = complex_tail()
        self.tail = (mag, phase)
        base = str(decay).replace("+", ".")
        self.h_names = [f"{base}_H_{lb}_{lc}" for (lb, lc) in self.hel]
        self.ls_names = list(decay.get_ls_names())
        self.input_names = ([n + mag for n in self.h_names]
                            + [n + phase for n in self.h_names])
        self.output_names = ([n + mag for n in self.ls_names]
                             + [n + phase for n in self.ls_names])
        self._ls = ls

    def _values(self, d, names):
        import numpy as np
        mag, phase = self.tail
        return np.array([d[n + mag] * np.exp(1j * d.get(n + phase, 0.0))
                         for n in names], dtype=complex)

    def forward(self, d):
        import numpy as np

        g = self.A_inv @ self._values(d, self.h_names)
        mag, phase = self.tail
        out = {}
        for n, z in zip(self.ls_names, g):
            out[n + mag] = float(abs(z))
            out[n + phase] = float(np.angle(z))
        return out

    def backward(self, grad_out, d_in=None):
        import numpy as np

        d_in = dict(d_in or {})
        mag, phase = self.tail
        # the g slots are polar, so recover  w = 2·dQ/dg  from the pair:
        # w = e^{-iθ}·(dQ/dr - i·dQ/dθ/r).  At |g| = 0 `dQ/dθ` is identically 0
        # (the chart's singularity), so the pair pins only the RADIAL component;
        # the quotient is set to 0 there — the minimal-norm / radial-projection
        # CONVENTION (the orthogonal part is unrecoverable from the pair, not a
        # genuine limit).
        g = self.A_inv @ self._values(d_in, self.h_names)
        r = np.abs(g)
        th = np.angle(g)
        gr = np.array([grad_out.get(n + mag, 0.0) for n in self.ls_names])
        gth = np.array([grad_out.get(n + phase, 0.0) for n in self.ls_names])
        inv = np.divide(gth, r, out=np.zeros_like(r), where=r > 0)
        w = np.exp(-1j * th) * (gr - 1j * inv)
        wH = self.A_T @ w
        rh = np.array([d_in.get(n + mag, 0.0) for n in self.h_names])
        thh = np.array([d_in.get(n + phase, 0.0) for n in self.h_names])
        H = rh * np.exp(1j * thh)
        grh = np.real(wH * np.exp(1j * thh))
        gthh = np.real(wH * 1j * H)
        out = {}
        for n, a, b in zip(self.h_names, grh, gthh):
            out[n + mag] = float(a)
            out[n + phase] = float(b)
        return out

    def to_dict(self):
        return {"kind": "decay_helicity",
                "decay": str(self.decay),
                "ls": [(int(l), str(s)) for l, s in self._ls],
                "rows": list(self.rows)}


register_ls_selector("qr")(ls_selector_qr)
register_coupling_basis("helicity")(DecayHelicityTransform)


class DecayChain:
    def __init__(self, decays):
        self.decays = decays
        decay_particles = [i.core.name for i in self.decays]
        out_particles = []
        for i in self.decays:
            for j in i.outs:
                out_particles.append(j.name)
        self.finals = [i for i in out_particles if i not in decay_particles]
        self.top = [i for i in decay_particles if i not in out_particles][0]
        self.inner = [i for i in out_particles if i in decay_particles]

    def get_ls_combination(self):
        ls_lists = [i.get_ls_list() for i in self.decays]
        return list(itertools.product(*ls_lists))

    def get_gls_combination(self):
        ls_lists = [i.get_ls_names() for i in self.decays]
        total = str(self).replace("+", ".") + "_total_0"
        ret = list(itertools.product([total], *ls_lists))
        return ret

    def get_topo_map(self):
        """``{particle name: [final states underneath]}``, filled bottom-up.

        A chain that cannot be resolved raises instead of hanging: the map
        grows only from decays whose outputs are already known, so one decay
        whose output is neither a declared final nor produced by a
        sub-decay leaves every pass adding nothing — that used to spin
        forever in this ``while``.
        """
        topo_map = {k: [k] for k in self.finals}
        while self.top not in topo_map:
            added = False
            for j in self.decays:
                if j.core.name in topo_map:
                    continue
                if all([k.name in topo_map for k in j.outs]):
                    tmp = []
                    for k in j.outs:
                        tmp += topo_map[k.name]
                    topo_map[j.core.name] = tmp
                    added = True
            if not added:
                stuck = []
                for j in self.decays:
                    if j.core.name in topo_map:
                        continue
                    missing = [k.name for k in j.outs if k.name not in topo_map]
                    stuck.append("%s -> %s (unresolved: %s)" % (
                        j.core.name, "+".join(k.name for k in j.outs),
                        ", ".join(missing) or "-"))
                raise ValueError(
                    "decay chain has no resolvable topology: "
                    + "; ".join(stuck)
                    + ".  Finals are %s; every decay output must be a "
                      "declared final or produced by a sub-decay (a decay "
                      "whose output is neither can never be resolved)"
                      % list(self.finals))
        return topo_map

    def topo_id(self):
        topo_map = self.get_topo_map()
        topo_id = tuple(sorted([tuple(sorted(topo_map[i])) for i in self.inner]))
        return topo_id

    def __str__(self):
        names = [str(i) for i in self.decays]
        return "".join(names)


class DecayGroup:
    def __init__(self, chains):
        self.chains = chains

    def __iter__(self):
        return iter(self.chains)

    def get_partial_waves(self):
        """``[((ls, ...), chain), ...]`` for every admissible wave.

        A SINGLE chain may admit none — a declared vertex can violate angular
        momentum (a spin-1/2 core decaying to two scalars needs ``l = 1/2``),
        and the declaration-only tree still builds, which
        ``tests/test_decay_tree.py`` pins.  A config where NO chain admits a
        wave is unusable, and that used to surface as
        ``ValueError: need at least one array to stack`` from
        ``build_from_groups``: it is refused HERE, naming the vertex.
        """
        ret = []
        dead = []
        for i in self.chains:
            combos = i.get_ls_combination()
            if not combos:
                for d in i.decays:
                    if not d.get_ls_list():
                        dead.append(str(d))
                        break
            for j in combos:
                ret.append((j, i))
        if not ret and dead:
            raise ValueError(
                f"no admissible partial wave: decay {dead[0]} has no allowed "
                f"(l, s) combination — check the spins and parities of the "
                f"vertex (a HALF-INTEGER core decaying to two spin-0 daughters "
                f"has s=0 and needs l=1/2, which does not exist)")
        return ret

    def get_partial_waves_params(self):
        ret = []
        for i in self.chains:
            for j in i.get_gls_combination():
                ret.append(j)
        return ret


def replace_chain(chain, res, res2):
    ret = []
    for decay in chain:
        core = res2 if decay[0] == res else decay[0]
        outs = [res2 if i == res else i for i in decay[1]]
        ret.append((core, outs, *decay[2:]))
    return ret


def build_decay_struct(decay, top, finals):
    # loop to find the chains that top -> a + b, a-> ..., b -> ...
    # filter with finals
    def get_sub_decays(dic, top):
        if top not in dic:
            return [[]]
        res_decay = dic[top]
        if not isinstance(res_decay[0], list):
            res_decay = [res_decay]

        ret = []
        for i in res_decay:
            outs = [j for j in i if isinstance(j, str)]
            kwargs_list = [k for k in i if isinstance(k, dict)]
            kwargs = {}
            for kw in kwargs_list:
                kwargs.update(kw)
            outdecay = [get_sub_decays(dic, outi) for outi in outs]
            for prod in itertools.product(*outdecay):
                table = [(top, outs, kwargs)]
                for i in prod:
                    table += i
                ret.append(table)

        return ret

    return get_sub_decays(decay, top)


def get_decay_chains(decay_struct, res_map):
    ret = []
    for decay_chain in decay_struct:
        used_res = []
        for i in decay_chain:
            if i[0] not in used_res:
                used_res.append(i[0])
            for j in i[1]:
                if j not in used_res:
                    used_res.append(j)
        combinations = []
        replace_res = []
        for j in used_res:
            if isinstance(res_map[j], list):
                combinations.append(res_map[j])
                replace_res.append(j)

        for c in itertools.product(*combinations):
            tmp = decay_chain
            for ci, ji in zip(c, replace_res):
                tmp = replace_chain(tmp, ji, ci)
            ret.append(tmp)
    return ret


def build_decay_chains(lst, dic):
    all_particles = []
    for i in lst:
        for j in i:
            if j[0] not in all_particles:
                all_particles.append(j[0])
            for k in j[1]:
                if k not in all_particles:
                    all_particles.append(k)
    particles = {}
    for k in all_particles:
        particles[k] = Particle(k, **dic[k])
        particles[k]._model = build_particle(k, **dic[k])
        particles[k]._model.register_parent(particles[k])
    ret = []
    for i in lst:
        tmp = []
        for j in i:
            d = Decay(particles[j[0]], [particles[k] for k in j[1]], **j[2])
            d._model = build_decay_model(d)      # fail at build, not at fit
            tmp.append(d)
        chain = DecayChain(tmp)
        ret.append(chain)
    return DecayGroup(ret)


def get_topo_index(decay):
    topo_id = {}
    for i in decay.chains:
        tmp = i.topo_id()
        if tmp not in topo_id:
            topo_id[tmp] = len(topo_id)
    return topo_id


def symmetry_factors(data_spec):
    """``(n_perm, n_cp, n_blocks, identical_groups, cp_groups)`` from the
    config ``data`` section.  Each identical group of size ``g`` contributes
    ``g!`` permutations; a declared CP map contributes a second (conjugate)
    copy -> ``n_blocks = n_perm * n_cp``.
    """
    data = data_spec or {}
    id_groups = [list(g) for g in (data.get("identical_particles") or [])]
    cp_groups = [list(g) for g in (data.get("cp_particles") or [])]
    for g in cp_groups:
        if len(g) != 2:
            raise ValueError(
                "cp_particles: a CP group must be a PAIR (a particle and its "
                f"antiparticle), got {g}")
    n_perm = 1
    for g in id_groups:
        n_perm *= math.factorial(len(g))
    n_cp = 2 if cp_groups else 1
    return n_perm, n_cp, n_perm * n_cp, id_groups, cp_groups


def identical_permutations(n_finals, id_groups=()):
    """Base-row column permutations ``p`` (destination -> source column).

    Each group of ``g`` identical finals contributes its ``g!`` permutations.
    """
    group_cols = [[int(c) for c in grp] for grp in (id_groups or [])]
    n = int(n_finals)
    if not group_cols:
        return [tuple(range(n))]
    perms = []
    for combo in itertools.product(*[list(itertools.permutations(c))
                                     for c in group_cols]):
        order = list(range(n))
        for cols, perm in zip(group_cols, combo):
            for dst, src in zip(cols, perm):
                order[dst] = src
        perms.append(tuple(order))
    return perms


def cp_column_map(n_finals, cp_groups=()):
    """The CP column map ``c`` (destination -> CP-partner column), or None."""
    if not cp_groups:
        return None
    c = list(range(int(n_finals)))
    for pair in cp_groups:
        a, b = int(pair[0]), int(pair[1])
        c[a], c[b] = b, a
    return tuple(c)


def compose_perm(outer, inner):
    """``(outer . inner)[i] = outer[inner[i]]`` (inner applied first)."""
    return tuple(outer[inner[i]] for i in range(len(inner)))


def inverted_permutation(p):
    """Inverse of a permutation given as ``p[destination] = source``."""
    inv = [0] * len(p)
    for dst, src in enumerate(p):
        inv[src] = dst
    return tuple(inv)


def block_permutations(finals, id_groups=(), cp_groups=()):
    """``(perms, cp_col)``: identical permutations (column indices) and CP map."""
    idx = {f: j for j, f in enumerate(finals)}
    id_cols = [[idx[g] for g in grp] for grp in (id_groups or [])]
    cp_cols = [[idx[g] for g in grp] for grp in (cp_groups or [])]
    return (identical_permutations(len(finals), id_cols),
            cp_column_map(len(finals), cp_cols))


def block_column_orders(finals, id_groups=(), cp_groups=()):
    """Column orders for the identical permutations x CP blocks.

    ``[(order, is_cp), ...]``: ``momenta[:, order]`` gives that block's
    configuration; base permutations first, then their CP copies (same
    order), so ``blocks[n_perm + i]`` is the CP copy of ``blocks[i]``.
    """
    perms, cp_col = block_permutations(finals, id_groups, cp_groups)
    blocks = [(p, False) for p in perms]
    if cp_col is not None:
        blocks += [(compose_perm(cp_col, p), True) for p in perms]
    return blocks


class DecayTree:
    """The decay/particle declarations as a pure value object.

    Built from the raw ``decay`` spec and ``particle`` spec only; it holds the
    structural view (``struct``), the resolved chains (``full``) and the
    stable topology index.
    """

    def __init__(self, decay_spec, particle_spec, data_spec=None):
        self.decay_spec = decay_spec
        self.particle_spec = particle_spec
        self.data = dict(data_spec or {})
        self.top = particle_spec["$top"]
        self.finals = list(particle_spec["$finals"])

        self.struct = build_decay_struct(decay_spec, self.top, self.finals)
        # intermediate structural chain specs are not kept on the object:
        # `struct` is the structural view, `full` the resolved chains.
        struct_chains = get_decay_chains(self.struct, particle_spec)
        self.full = build_decay_chains(struct_chains, particle_spec)

        self.n_decay = len(self.struct[0])
        self.n_res = self.n_decay - 1
        self.n_angles = 2 * self.n_decay
        if particle_spec[self.top]["J"] == 0:
            self.n_angles = self.n_angles - 3  # 3d rotation is not needed
        self.topo_index = self._build_topo_from_struct()
        self.n_topo = len(self.topo_index)

        # name -> topo nodes: leaf grouping of every structural decay
        # name (build-time only; `topo_name_from_index` inverts this).
        self.topo_nodes = {
            name: tuple(sorted(set(self._node_leaves(name))))
            for name in self.decay_spec
            if name not in self.finals and name != self.top}

        # decay-symmetry declarations (data section): identical-particle
        # permutations x CP duplicate the event rows.
        (self.n_perm, self.n_cp, self.n_blocks,
         self.identical_groups, self.cp_groups) = symmetry_factors(self.data)

    # -- queries ---------------------------------------------------------
    def partial_waves(self):
        """``(ls, chain)`` pairs over every resonance-resolved chain."""
        return self.full.get_partial_waves()

    def block_orders(self):
        """``[(column order, is_cp), ...]`` for the declared blocks."""
        return block_column_orders(self.finals, self.identical_groups,
                                   self.cp_groups)

    def external_states(self, helicity=True):
        """``[(top_helicity, leaf_helicities), ...]`` from the particle spec.

        A tree fact: the top/final spins (or an explicit ``spins:`` set) fix
        the projection states.  ``helicity=False`` collapses the top to 0
        (the non-helicity formula mode) but keeps the finals' spins.
        """
        from .helicity_angle import to_spin

        def states(J):
            J = to_spin(J)
            return [to_spin(-J + k) for k in range(int(2 * J) + 1)]

        spec = self.particle_spec
        top = spec.get(self.top, {})
        if not helicity:
            tops = [0]
        else:
            sp = top.get("spins")
            tops = ([to_spin(x) for x in sp] if sp is not None
                    else states(top.get("J", 0)))
        per_fin = []
        for nm in self.finals:
            d = spec.get(nm, {})
            sp = d.get("spins")
            per_fin.append([to_spin(x) for x in sp] if sp is not None
                           else states(d.get("J", 0)))
        return [(lt, tuple(leaf))
                for lt in tops for leaf in itertools.product(*per_fin)]

    def block_transformations(self, helicity=True):
        """``[(order, is_cp, state_idx, sign), ...]`` per block.

        Everything is computed HERE from ``identical_particles`` /
        ``cp_particles`` + the particle spins: the momentum order, the
        projection STATE index map (the SAME permutation as the momentum
        order: ``p`` base / ``c∘p`` CP, leaf negated), and the exchange sign ``(-1)^(2s·parity(p))`` (integer
        spin +1, half-integer ``(-1)^parity``).  The model only applies the
        state indices/sign to its `matrix_angle`.
        """
        from .helicity_angle import to_spin

        perms, cp_col = block_permutations(self.finals, self.identical_groups,
                                           self.cp_groups)
        idx_of = {nm: i for i, nm in enumerate(self.finals)}

        spec = self.particle_spec
        spins = [to_spin((spec.get(nm) or {}).get("J", 0))
                 for nm in self.finals]

        # A moved SELF-CONJUGATE spinful final is still only
        # intensity-conjugate under CP: the pre-existing self-conjugate CP
        # phase (measured 3.943 vs 4 even at n_perm=1) is a separate
        # limitation, so refuse that case.  A CP PAIR (cp_col[j] != j) is a
        # true conjugation and is supported, moved included.
        if cp_col is not None and self.identical_groups:
            bad = {idx_of[nm]
                   for g in self.identical_groups if len(g) >= 2
                   for nm in g
                   if spins[idx_of[nm]] != 0
                   and cp_col[idx_of[nm]] == idx_of[nm]}
            if bad:
                raise ValueError(
                    "cp_particles with a SELF-CONJUGATE spinful final moved "
                    "by an identical permutation is not supported (the "
                    "self-conjugate CP phase is only intensity-conjugate); "
                    "a cp_particles pair is supported")

        def _parity(p, cols):
            seen = set()
            par = 0
            for c in cols:
                if c in seen:
                    continue
                j, length = c, 0
                while j not in seen:
                    seen.add(j)
                    j = p[j]
                    length += 1
                par ^= (length - 1) & 1
            return par

        def _sign(p):
            sg = 1
            for g in self.identical_groups:
                cols = [idx_of[nm] for nm in g]
                if (2 * spins[cols[0]]) % 2 == 1 and _parity(p, cols):
                    sg = -sg
            return sg

        states = self.external_states(helicity)
        idx = {st: i for i, st in enumerate(states)}

        def _state_map(slot, neg):
            out = []
            for (lt, leaf) in states:
                tgt = tuple((-leaf[slot[i]] if neg else leaf[slot[i]])
                            for i in range(len(leaf)))
                if (lt, tgt) not in idx:
                    raise ValueError(
                        "cp_particles: external helicity states are not "
                        "closed under the block's projection relabel; "
                        "declare symmetric `spins` for every final")
                out.append(idx[(lt, tgt)])
            return out

        base_blocks, cp_blocks = [], []
        for p in perms:
            sg = _sign(p)
            # RULE: swap the momentum columns and the helicity slots by the
            # SAME permutation; a negative (CP) momentum also negates the
            # helicity.  The block's `order` is that permutation.
            base_blocks.append((p, False, _state_map(p, False), sg))
            if cp_col is not None:
                order = compose_perm(cp_col, p)
                cp_blocks.append((order, True, _state_map(order, True), sg))
        return base_blocks + cp_blocks

    # -- display (particle / decay-chain labels) -------------------------
    def name_display_map(self):
        """Map particle config names to display names.

        Covers every particle appearing in a chain (as a decay core or an
        out).  Values with the same display merge naturally (e.g. ``rhoA``
        and ``rhoB`` both map to the same label).
        """
        seen = {}
        for chain in self.full.chains:
            for decay in chain.decays:
                p = decay.core
                if p.name not in seen:
                    seen[p.name] = p.display
                for out in decay.outs:
                    if out.name not in seen:
                        seen[out.name] = out.display
        return seen

    def display_decay(self, decay):
        """LaTeX display string for a decay: ``parent -> child1 child2``."""
        parent = decay.core.display
        children = [o.display for o in decay.outs]
        return rf"{parent} \to {children[0]}\,{children[1]}"

    def display_chain(self, chain):
        """LaTeX display string for an entire decay chain."""
        parts = [self.display_decay(d) for d in chain.decays]
        return r" \quad ".join(parts)

    def _build_topo_from_struct(self):
        """Stable topology index over ``struct`` structural paths.

        The topology axis is enumerated from the DECAY STRUCTURE (all final
        pairings declared in ``decay:`` — including pairings that currently
        have no resonance candidates), not from the resonance-resolved
        chains.  Every structure path gets a fixed slot, so later adding a
        resonance to another pairing does not renumber the existing
        topologies and does not break the built data/kernel indices.

        A path is keyed by the canonical final-partition of its inner cores
        (identical to ``DecayChain.topo_id()``).  As a safety net, if a
        chain topology is not covered by the structural enumeration the
        previous chain-derived map is returned unchanged.
        """
        struct_keys = []
        for path in self.struct:
            outs_all = {}
            for p, outs, _kw in path:
                outs_all[p] = list(outs)

            def _leaves(n):
                if n not in outs_all:
                    return [n]
                out = []
                for o in outs_all[n]:
                    out += _leaves(o)
                return out

            cores = [p for p in outs_all if p != self.top]
            key = tuple(sorted(tuple(sorted(_leaves(c))) for c in cores))
            if key not in struct_keys:
                struct_keys.append(key)
        struct_map = {k: i for i, k in enumerate(struct_keys)}

        # all chain topologies must be covered by the structural paths
        chain_keys = {ch.topo_id() for ch in self.full.chains}
        if not chain_keys.issubset(struct_map):
            return get_topo_index(self.full)
        return struct_map

    def _node_leaves(self, name):
        """Final-state leaves of one declared decay node / pairing label.

        Shared walker behind :meth:`topo_index_from_name` /
        :meth:`topo_name_from_index`; *name* is a key of ``decay_spec``
        (a final name is its own single leaf).
        """
        d = self.decay_spec
        finals = set(self.finals)

        def _outs_of(n):
            entry = d.get(n)
            if entry is None:
                return []
            if not isinstance(entry, list):
                entry = [entry]
            outs = []
            for item in entry:
                if isinstance(item, str):
                    outs.append(item)
                elif isinstance(item, (list, tuple)):
                    outs += [k for k in item if isinstance(k, str)]
            return outs

        def _leaves(n):
            if n in finals:
                return [n]
            out = []
            for o in _outs_of(n):
                out += _leaves(o)
            return out

        return _leaves(name)

    def topo_index_from_name(self, name):
        """Topology slot of structural decay-section name(s).

        *name* may be a single intermediate pairing label (e.g. ``'pipeta'``)
        or a *list* of the internal core labels of a chain (for models with
        any number of decays, e.g. B→4π ``['rhoA', 'rhoB']``).  The slot is
        found by combining the nodes (``topo_nodes``, name → leaf grouping)
        of those names and matching against ``self.topo_index``.  Raises
        KeyError if nothing matches.
        """
        names = [name] if isinstance(name, str) else list(name)
        try:
            key = tuple(sorted(self.topo_nodes[nm] for nm in names))
        except KeyError as exc:
            raise KeyError(
                f"unknown decay name {exc} in {names!r}; known: "
                f"{sorted(self.topo_nodes)}") from None
        if key in self.topo_index:
            return self.topo_index[key]
        raise KeyError(
            f"no topology for decay names {names!r} (key {key}); "
            f"available: {self.topo_index}")

    def topo_name_from_index(self, index):
        """Structural name(s) of a topology slot — inverts
        :meth:`topo_index_from_name` by reversing ``topo_nodes``
        (name → nodes) into nodes → name.

        Returns the single intermediate pairing label (``'pipeta'``) when
        the topology groups one core, else the list of core labels
        (``['rhoA', 'rhoB']``).  Raises KeyError for an unknown slot or
        when a node grouping matches no declared decay name.
        """
        inv = {slot: key for key, slot in self.topo_index.items()}
        if index not in inv:
            raise KeyError(f"no topology slot {index!r}; available: "
                           f"{sorted(inv)}")
        nodes_to_names = {}
        for name, nodes in self.topo_nodes.items():
            nodes_to_names.setdefault(nodes, []).append(name)
        labels, used = [], set()
        for group in inv[index]:
            for nm in nodes_to_names.get(group, ()):
                if nm not in used:
                    labels.append(nm)
                    used.add(nm)
                    break
        if len(labels) != len(inv[index]):
            missing = [g for g in inv[index]
                       if not nodes_to_names.get(g)]
            raise KeyError(
                f"topology slot {index!r}: node grouping(s) {missing} "
                f"match no declared decay name")
        return labels[0] if len(labels) == 1 else labels
