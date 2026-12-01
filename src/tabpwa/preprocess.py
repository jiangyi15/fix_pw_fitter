"""Event-row builders: momenta (+ a model's extras) → the arrays a kernel loads.

The model still OWNS its layout — :meth:`AmplitudeModel.build_event_data` is the
reference implementation, and the ``numpy`` preprocessor calls it.  What this
module adds is the SEAM: the call sites (``load_momenta_conf``, ``generate_phsp``,
``toy_pwa`` and ``toy_generator``, i.e. every place a sample becomes kernel rows)
ask a *preprocessor* instead of the model, so another
implementation (a compiled row kernel, a GPU one) can be selected without
touching the model or the likelihood.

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

Selection: ``Fitter(preprocessor=…)`` > ``data.preprocessor`` > ``"numpy"``;
unknown names fail at construction with the registered list, per model.

Build-time work belongs in ``__init__`` (a plan, a kernel config, an op table);
``__call__`` is the per-sample path only.  A MODEL is enough to construct one:
the kernel config is a pure function of the model and is resolved once, lazily.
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
    COLUMNS (``weight``, ``bkg``, a model's declared extras).  The output is the
    kernel's row dict.
    """

    name = "?"
    tags = frozenset()

    def __init__(self, model, kernel_config=None):
        """A MODEL is enough; *kernel_config* only avoids rebuilding it."""
        self.model = model
        self._kernel_config = kernel_config

    @property
    def kernel_config(self):
        if self._kernel_config is None:
            self._kernel_config = self.model.build_kernel_config()
        return self._kernel_config

    def __call__(self, data):
        raise NotImplementedError


class SequencePreprocessor(Preprocessor):
    """Stages applied in order: the first takes the momenta, the rest the rows."""

    def __init__(self, stages, model=None):
        stages = list(stages)
        if not stages:
            raise ValueError("a preprocessor pipeline is empty")
        self.stages = stages
        self.model = (model if model is not None
                      else getattr(stages[0], "model", None))

    @property
    def kernel_config(self):
        return self.stages[0].kernel_config

    @property
    def name(self):
        return " -> ".join(getattr(s, "name", type(s).__name__)
                           for s in self.stages)

    def __call__(self, data):
        rows = data
        for stage in self.stages:
            rows = stage(rows)
        return rows


@register_preprocessor("numpy", tags=("reference",))
class NumpyPreprocessor(Preprocessor):
    """The model's own builder — the reference every other one is gated on.

    Deliberately a thin delegate: the LAYOUT lives in the model (class policy),
    so a new model needs no preprocessor, and the seam cannot drift from the
    implementation it wraps.
    """

    def __call__(self, data):
        """Unpack the declared columns and delegate to the model's builder.

        The model's ``build_event_data`` SIGNATURE is the declaration: every
        keyword it accepts (``weight``, ``bkg``, and a model's ``frac``/``time``)
        is passed when the input dict carries it, so a column the model does not
        consume is never smuggled in.
        """
        import inspect

        import numpy as np

        if "momenta" not in data:
            raise KeyError("preprocessor input needs a 'momenta' entry")
        accepted = set(
            inspect.signature(self.model.build_event_data).parameters
        ) - {"momenta", "kernel_config"}
        kwargs = {k: data[k] for k in accepted if k in data}
        return self.model.build_event_data(
            np.asarray(data["momenta"], dtype=float), self.kernel_config,
            **kwargs)


@register_preprocessor("kernel", model="pwa")
@register_preprocessor("kernel", model="pwa_gen")
class KernelPreprocessor(Preprocessor):
    """The compiled row kernel (``cpu/kernels_cpu_kin.c``).

    Builds the index-only plan in ``__init__`` (plus the kernel's context) and
    only runs it per call.  The numpy preprocessor stays the reference: this one
    is gated against it on every fixture as a per-quantity MAX diff — mass/q at
    1e-14 and the angles at the fp64 flow floor (``< 1e-9``; a near-forward
    ``acos`` loses up to ~4e-11 on some draws), never a shape-only check.

    It computes ``mass``/``q``/``angle`` from the momenta and forwards nothing
    else: a column it cannot consume is refused by name, so a model's declared
    extra can never be dropped silently.  A model with its own per-event
    columns gets a SEPARATE preprocessor that overrides
    :meth:`_passthrough_columns` — see :class:`TDKernelPreprocessor` — so this
    class branches on no model and no decay structure.
    """

    def __init__(self, model, kernel_config=None):
        super().__init__(model, kernel_config)
        from tabpwa.cpu._kin import KinematicsKernel
        from tabpwa.kinematics import KinematicsPlan

        self.plan = KinematicsPlan.build(model, self.kernel_config)
        self.kernel = KinematicsKernel(self.plan)

    def _passthrough_columns(self):
        """Input columns forwarded to the output unchanged (none here)."""
        return ()

    def __call__(self, data):
        import numpy as np

        extra = tuple(self._passthrough_columns())
        unknown = set(data) - {"momenta", "weight", "bkg"} - set(extra)
        if unknown:
            raise ValueError(
                "preprocessor 'kernel': unsupported input column(s) "
                f"{sorted(unknown)} — the row kernel reads momenta, the "
                "weight/background columns"
                + (f" and {list(extra)}" if extra else ""))
        if "momenta" not in data:
            raise KeyError("preprocessor input needs a 'momenta' entry")
        rows = self.kernel.rows(data["momenta"])
        n = rows["mass"].shape[0]
        weight = data.get("weight")
        rows["weight"] = (np.ones(n) if weight is None
                          else np.asarray(weight, dtype=float))
        bkg = data.get("bkg")
        # the model's builder ALWAYS carries a `bkg` column, ones by default
        rows["bkg"] = (np.ones(n) if bkg is None
                       else np.asarray(bkg, dtype=np.float64).ravel())
        # the model's per-event columns pass through UNCHANGED — the kernel
        # does not derive them, and they must not be dropped
        for col in extra:
            if col in data:
                rows[col] = np.asarray(data[col], dtype=float).ravel()
        return rows


@register_preprocessor("kernel", model="flavour_tag_mix")
class TDKernelPreprocessor(KernelPreprocessor):
    """``kernel`` for the TD model: the same compiled rows, plus its mixing
    columns.

    The TD model reads ``frac``/``time`` per event, and those are INPUTS, not
    functions of the momenta, so they pass through unchanged (the model
    declares them in ``extra_columns``).  Nothing here branches on the decay
    structure: the 4π geometry's tree-layout rows coincide with the legacy
    24-row fill (measured mass/q at 1e-14, angles at the fp64 flow floor —
    sample-dependent, 1e-13 up to 1e-10 with near-forward ``acos``
    conditioning), so the TD
    special case of ``build_event_data`` is a REFERENCE-path convenience, not a
    shape the kernel must reproduce.  A genuinely different layout would be
    its own preprocessor, never a branch in either class.
    """

    def _passthrough_columns(self):
        return tuple(getattr(self.model, "extra_columns", ()) or ())

    def __call__(self, data):
        """Forward the mixing columns, filling a MISSING one with the model's
        declared default.

        The model builder does exactly this (a `momenta`-only input still comes
        back with `frac`/`time`), so the kernel stage must too — otherwise a
        momenta file loaded through this preprocessor would reach the TD backend
        without the columns it indexes.
        """
        import numpy as np

        defaults = getattr(self.model, "extra_defaults", dict)() or {}
        if "momenta" in data and defaults:
            n = len(data["momenta"])
            for col, val in defaults.items():
                if col not in data:
                    data = {**data, **{col: np.full(n, float(val))}}
        return super().__call__(data)


def _spec_name(spec):
    """The NAME a spec names (dict/str); ``None``/``"default"`` → ``numpy``."""
    if spec is None:
        return "numpy"
    if isinstance(spec, dict):
        return _spec_name(spec.get("name", "numpy"))
    return "numpy" if spec == "default" else spec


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


def _build_stage(stage, model, kernel_config, kwargs):
    if isinstance(stage, dict):
        stage = {**stage, **kwargs}
        name = _spec_name(stage.pop("name", "numpy"))
        extra = stage
    else:
        name = _spec_name(stage)
        extra = dict(kwargs)
    cls = _lookup(model, name)
    if cls is None:                              # resolve_… already refused
        raise ValueError(f"preprocessor {name!r}: not registered")
    return cls(model, kernel_config, **extra)


def create_preprocessor(spec=None, *, model, kernel_config=None,
                        config_spec=None, **kwargs):
    """Build the selected preprocessor from a MODEL (kc optional).

    A list spec composes a :class:`SequencePreprocessor`; a single name or dict
    builds that stage.
    """
    chosen = resolve_preprocessor_spec(spec, config_spec=config_spec,
                                       model=model)
    stages = list(chosen) if isinstance(chosen, (list, tuple)) else [chosen]
    if not stages:
        stages = [None]
    if len(stages) == 1:
        return _build_stage(stages[0], model, kernel_config, kwargs)
    built = [_build_stage(s, model, kernel_config, kwargs) for s in stages]
    return SequencePreprocessor(built, model=model)
