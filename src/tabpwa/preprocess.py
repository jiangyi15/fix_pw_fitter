"""Event-row builders: momenta (+ a model's extras) → the arrays a kernel loads.

Each stage is an IMPLEMENTATION of the row layout, built from the DECAY TREE
plus the model's COLUMN DECLARATIONS — never from the model, and never from a
kernel config (the angle layout and the per-topology phi-sum column are tree
facts).  ``numpy`` is the reference implementation and ``kernel`` its compiled
sibling; every place a sample becomes kernel rows (the loader,
``generate_phsp``, both toy engines, the scripts and the benchmarks) asks a
*preprocessor*, so a new implementation is added by writing a stage, not by
teaching the model or the likelihood.

A spec is a name, ``{"name": …, **kwargs}``, or a LIST — a **pipeline**:

    data:
      preprocessor: numpy                  # the common case
      preprocessor: [numpy, strip]         # momenta -> rows, then rows -> rows

ONE DICT in, one dict out: every stage is ``data -> data``, so a pipeline is
just a reduce and no stage declares (or is checked for) a role.  The input dict
carries ``"momenta"`` — ``(n, n_finals, 4)`` in the config's final order — plus
the per-event COLUMNS the sample provides (``weight``, ``bkg`` and any declared
extra such as ``time``); the output dict is exactly what a kernel's ``load_data``
takes.  A stage that cannot accept what it is given fails on the call.

Selection: ``Fitter(preprocessor=…)`` > ``data.preprocessor`` > ``"default"``,
a REGISTERED alias of the reference stage (``numpy``) — the resolver names
``"default"`` for an absent spec rather than special-casing the string.  Unknown
names fail at construction with the registered list, per model.

Build-time work belongs in ``__init__`` (a plan, an op table); ``__call__`` is
the per-sample path only.  A stage is built from the DECAY TREE — a MODEL is
just the convenient form that supplies it plus the declared columns — and no
kernel config is involved.  Choosing a different layout is choosing a different
STAGE (``numpy`` / ``kernel`` / ``legacy``), never a branch inside one.
"""
from __future__ import annotations

#: (model name or None for universal, name) -> class
_REGISTRY = {}


def register_preprocessor(name, model=None, *, tags=()):
    """Register a preprocessor class for *model* (``None`` = every model).

    ``tags`` is the backends' vocabulary — today only ``reference``.
    """
    def deco(cls):
        cls.name = name
        cls.tags = frozenset(tags)
        _REGISTRY[(model, name)] = cls
        return cls
    return deco


def _model_name(model):
    return getattr(model, "name", model)


def preprocessors_for_model(model):
    """The preprocessor names available to *model* (sorted)."""
    model = _model_name(model)
    return frozenset(name for (m, name) in _REGISTRY
                     if m is None or m == model)


class Preprocessor:
    """The protocol: ``data -> data``, a dict in and a dict out.

    ``data["momenta"]`` is the sample; the rest of the input dict are per-event
    COLUMNS (``weight``, ``bkg``, the model's declared extras).  The output is
    the kernel's row dict.

    A stage is built from the DECAY TREE (the layout: finals, topologies,
    blocks) plus the model's COLUMN DECLARATIONS — never from the model itself,
    and never from a kernel config.  Each variant is its own STAGE (``numpy``,
    ``kernel``, ``legacy``), chosen by the spec; none of them branches on a
    model or a decay structure.
    """

    name = "?"
    tags = frozenset()

    def __init__(self, tree, *, columns=(), defaults=None):
        self.tree = tree
        self.columns = tuple(columns)          # declared per-event extras
        self.defaults = dict(defaults or {})   # their defaults

    def _split_columns(self, data):
        """Validate the input dict and split ``(weight, bkg, extras)``."""
        unknown = set(data) - {"momenta", "weight", "bkg"} - set(self.columns)
        if unknown:
            raise ValueError(
                f"preprocessor {self.name!r}: unsupported input column(s) "
                f"{sorted(unknown)} — it reads momenta, the weight/background "
                "columns"
                + (f" and the declared extras {list(self.columns)}"
                   if self.columns else ""))
        return (data.get("weight"), data.get("bkg"),
                {c: data[c] for c in self.columns
                 if data.get(c) is not None})

    def _check_extras(self, extras):
        unknown = set(extras) - set(self.columns)
        if unknown:
            raise ValueError(
                f"preprocessor {self.name!r}: unsupported column(s) "
                f"{sorted(unknown)}"
                + (f" (declared: {list(self.columns)})" if self.columns else ""))

    def _add_columns(self, rows, n, extras):
        """Attach the declared extras: supplied as-is, missing at DEFAULT.

        ``None`` is treated as ABSENT: it is the old builder's "not given"
        value, so forwarding an optional ``frac=None`` must not build a
        one-element NaN column.
        """
        import numpy as np

        for col in self.columns:
            val = extras.get(col)
            if val is None:
                if col not in self.defaults:
                    raise ValueError(
                        f"preprocessor {self.name!r}: column {col!r} was not "
                        "supplied and has no declared default")
                rows[col] = np.full(n, float(self.defaults[col]))
            else:
                rows[col] = np.asarray(val, dtype=float).ravel()
        return rows

    def __call__(self, data):
        raise NotImplementedError


class SequencePreprocessor(Preprocessor):
    """Stages applied in order: the first takes the momenta, the rest the rows."""

    def __init__(self, stages, tree=None):
        stages = list(stages)
        if not stages:
            raise ValueError("a preprocessor pipeline is empty")
        self.stages = stages
        self.tree = (tree if tree is not None
                     else getattr(stages[0], "tree", None))
        self.columns = tuple(getattr(stages[0], "columns", ()))
        self.defaults = dict(getattr(stages[0], "defaults", {}) or {})
        if tree is None:
            raise ValueError("a preprocessor pipeline needs its decay tree")

    @property
    def name(self):
        return " -> ".join(getattr(s, "name", type(s).__name__)
                           for s in self.stages)

    def __call__(self, data):
        rows = data
        for stage in self.stages:
            rows = stage(rows)
        return rows


#: the DEFAULT is a REGISTERED alias, not a string special-case: the resolver
#: names the spec ``"default"`` and the registry maps it to the reference stage
#: (the backend registry does the same, `register_backend("default", …)`).
@register_preprocessor("numpy", tags=("reference",))
@register_preprocessor("default", tags=("reference",))
class NumpyPreprocessor(Preprocessor):
    """The reference row builder: the generic tree fill, from the DECAY TREE.

    Reads the tree's finals, topologies and blocks, calls
    :func:`tabpwa.pwa_build.build_tree_event_data` (the same primitive every
    model's rows went through) and attaches the weight/background columns plus
    the model's declared extras.  It is an IMPLEMENTATION of the protocol, the
    sibling of the compiled ``kernel`` — the model supplies the tree and the
    declarations, not the rows.
    """

    def rows(self, momenta, *, weight=None, bkg=None, chunk=None, **extras):
        import numpy as np

        from tabpwa.pwa_build import build_tree_event_data, spinful_finals

        self._check_extras(extras)
        tree = self.tree
        chains = {int(tree.topo_index[ch.topo_id()]): ch
                  for _ls, ch in tree.full.get_partial_waves()}
        # the kc-free branch of the fill: the angle layout is derived from
        # the tree, exactly as the plan derives it
        out = build_tree_event_data(
            tree, None, chains,
            np.asarray(momenta, dtype=float),
            spinful_names=spinful_finals(tree), chunk=chunk)
        n = out["mass"].shape[0]
        out["weight"] = (np.ones(n) if weight is None
                         else np.asarray(weight, dtype=float))
        out["bkg"] = (np.ones(n) if bkg is None
                      else np.asarray(bkg, dtype=np.float64).ravel())
        return self._add_columns(out, n, extras)

    def __call__(self, data):
        if "momenta" not in data:
            raise KeyError("preprocessor input needs a 'momenta' entry")
        weight, bkg, extras = self._split_columns(data)
        return self.rows(data["momenta"], weight=weight, bkg=bkg, **extras)


def _require_legacy_4pi(tree):
    """The legacy 24-row routine is the 4pi pairing shape — and nothing else."""
    from tabpwa.phasespace_b4pi import M_PION

    finals = [str(f) for f in tree.finals]
    groups = list(getattr(tree, "identical_groups", ()) or ())
    spec = tree.particle_spec
    n_rows = len(tree.block_orders()) * int(tree.n_topo)
    ok = (len(finals) == 4 and len(groups) == 2
          and all(len(g) == 2 for g in groups)
          and all(abs(float((spec.get(nm) or {}).get("mass", 0.0))
                      - M_PION) <= 1e-3 for nm in finals)
          # the routine emits a FIXED 24 rows (8 blocks x 3 topologies); a
          # 4pi tree with another block/pairing count would be silently sliced
          and n_rows == 24)
    if not ok:
        raise ValueError(
            "preprocessor 'legacy': the fixed-order 24-row layout is the 4pi "
            "structure (four pion finals in two identical pairs, 8 blocks x "
            f"3 topologies); this decay tree has {len(finals)} finals, "
            f"{len(groups)} identical pair(s) and {n_rows} row(s) — use "
            "'numpy' (the generic tree fill)")


@register_preprocessor("legacy", model="flavour_tag_mix")
class LegacyNumpyPreprocessor(NumpyPreprocessor):
    """The LEGACY fixed-order 24-row fill (:func:`momenta_to_data`).

    A SEPARATE stage, not a branch: its input convention is the FILE's
    (`data.dat_order`, the documented `[pi+1, pi-1, pi+2, pi-2]`), which the
    loader has already mapped into `finals` — so this stage maps back before
    calling the routine.  ``data.dat_order`` is the declaration it needs; with
    none it falls back to ``finals`` order (the loader's own convention).  `numpy`/`kernel` keep the single `finals` convention;
    this one exists for samples or comparisons whose rows came from the legacy
    routine (the two agree to ~1e-14, and the tree rows are the default).
    """

    def __init__(self, tree, **kw):
        super().__init__(tree, **kw)
        _require_legacy_4pi(tree)

    def rows(self, momenta, *, weight=None, bkg=None, chunk=None, **extras):
        import numpy as np

        from tabpwa.momenta_to_data import momenta_to_data

        self._check_extras(extras)
        tree = self.tree
        finals = [str(f) for f in tree.finals]
        order = [str(x) for x in ((tree.data or {}).get("dat_order") or finals)]
        if sorted(order) != sorted(finals):
            raise ValueError(
                f"preprocessor 'legacy': data.dat_order {order} does not "
                f"match the finals {finals}")
        mom = np.asarray(momenta, dtype=float)[:, [order.index(f) for f in finals]]
        n = len(mom)
        d = momenta_to_data(mom, weight=(np.ones(n) if weight is None else weight))
        out = {
            "mass": d["mass"].reshape(n, -1),
            "q": d["q"].reshape(n, -1),
            "angle": d["angles"],
            "weight": np.asarray(d["weight"], dtype=float),
            "bkg": (np.ones(n) if bkg is None
                    else np.asarray(bkg, dtype=np.float64).ravel()),
        }
        # frac/time are the model's declared extras: `_add_columns` fills a
        # missing one from its default (0.5 / 0.0, the legacy routine's own)
        return self._add_columns(out, n, extras)


@register_preprocessor("kernel", model="pwa")
@register_preprocessor("kernel", model="pwa_gen")
@register_preprocessor("kernel", model="flavour_tag_mix")
class KernelPreprocessor(Preprocessor):
    """The compiled row kernel (``cpu/kernels_cpu_kin.c``), from the DECAY TREE.

    Builds the index-only plan in ``__init__`` (plus the kernel's context) and
    only runs it per call.  ``numpy`` stays the reference: this one is gated
    against it on every fixture as a per-quantity MAX diff — mass/q at 1e-14
    and the angles at the fp64 flow floor (``< 1e-9``; a near-forward ``acos``
    loses up to ~4e-11 on some draws), never a shape-only check.

    It computes ``mass``/``q``/``angle`` from the momenta and forwards nothing
    else: the model's DECLARED extra columns (``frac``/``time`` for the TD
    model) pass through, a missing one is filled from its declared default, and
    an undeclared column is refused by name.  No model and no decay structure
    is branched on — the 4π geometry's tree rows coincide with the legacy
    24-row fill (mass/q at 1e-14, angles at the fp64 flow floor), so there is
    nothing to special-case.  Registered per model as an OPT-IN: the plan reads
    only the tree, but the registry is model-scoped, so a bare tree resolves the
    universal stages only.
    """

    def __init__(self, tree, **kw):
        super().__init__(tree, **kw)
        from tabpwa.cpu._kin import KinematicsKernel
        from tabpwa.kinematics import KinematicsPlan

        self.plan = KinematicsPlan.build(tree)
        self.kernel = KinematicsKernel(self.plan)

    def __call__(self, data):
        import numpy as np

        if "momenta" not in data:
            raise KeyError("preprocessor input needs a 'momenta' entry")
        weight, bkg, extras = self._split_columns(data)
        rows = self.kernel.rows(data["momenta"])
        n = rows["mass"].shape[0]
        rows["weight"] = (np.ones(n) if weight is None
                          else np.asarray(weight, dtype=float))
        rows["bkg"] = (np.ones(n) if bkg is None
                       else np.asarray(bkg, dtype=np.float64).ravel())
        return self._add_columns(rows, n, extras)


def _spec_name(spec):
    """The NAME a spec names; ``None`` means the registered ``"default"``."""
    if spec is None:
        return "default"
    if isinstance(spec, dict):
        return _spec_name(spec.get("name"))
    return spec


def _lookup(model, name):
    model_name = _model_name(model)
    return (_REGISTRY.get((model_name, name))
            or _REGISTRY.get((None, name)))


def resolve_preprocessor_spec(spec=None, *, config_spec=None, model=None):
    """Normalise + validate a spec (no construction).

    Precedence: explicit *spec* > *config_spec* > ``"numpy"``.  A list is a
    pipeline; every stage must name a registered preprocessor for *model*.
    """
    chosen = spec if spec is not None else config_spec
    stages = list(chosen) if isinstance(chosen, (list, tuple)) else [chosen]
    if not stages:
        stages = [None]
    for stage in stages:
        name = _spec_name(stage)
        if _lookup(model, name) is None:
            raise ValueError(
                f"preprocessor {name!r} is not registered for amplitude model "
                f"{_model_name(model)!r}; available: "
                f"{sorted(preprocessors_for_model(model))}")
    return chosen


def _build_stage(stage, tree, model, columns, defaults, kwargs):
    if isinstance(stage, dict):
        stage = {**stage, **kwargs}
        name = _spec_name(stage.pop("name", None))
        extra = stage
    else:
        name = _spec_name(stage)
        extra = dict(kwargs)
    cls = _lookup(model, name)
    if cls is None:                              # resolve_… already refused
        raise ValueError(f"preprocessor {name!r}: not registered")
    extra.setdefault("columns", columns)
    extra.setdefault("defaults", defaults)
    return cls(tree, **extra)


def create_preprocessor(spec=None, *, model=None, tree=None,
                        columns=None, defaults=None, config_spec=None,
                        **kwargs):
    """Build the selected preprocessor from a MODEL, or from a decay TREE.

    A MODEL is the convenient form (it supplies the tree and the declared
    columns); a bare ``tree=`` needs any ``columns``/``defaults`` it uses and
    can only resolve the UNIVERSAL stages.  A kernel config is never involved:
    the angle layout and the phi-sum column are derived from the tree.  A list spec composes a :class:`SequencePreprocessor`.
    """
    if tree is None:
        if model is None:
            raise TypeError("create_preprocessor needs a model or a tree")
        tree = model.decay_tree
    if columns is None:
        columns = tuple(getattr(model, "extra_columns", ()) or ())
    if defaults is None:
        defaults = dict(getattr(model, "extra_defaults", dict)() or ())
    chosen = resolve_preprocessor_spec(spec, config_spec=config_spec,
                                       model=model)
    stages = list(chosen) if isinstance(chosen, (list, tuple)) else [chosen]
    if not stages:
        stages = [None]
    built = [_build_stage(s, tree, model, columns, defaults, kwargs)
             for s in stages]
    if len(built) == 1:
        return built[0]
    return SequencePreprocessor(built, tree=tree)
