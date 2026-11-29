"""Build defaults: temporary ``with`` overrides of the built-in defaults.

There is exactly one mechanism: ``with scope(...)``.  Inside the
scope the given values apply; on exit everything is back to the global
defaults::

    import tabpwa

    with tabpwa.build_defaults.scope(n_interp=4000, d=1.5):
        model = build_amplitude_model(cfg)
        kc = model.build_kernel_config()
    # -> n_interp / d are back to the global defaults

Build code reads :func:`get` (active override, else the global default), so
config files stay purely physics.  Built-in defaults:

* ``n_interp`` — sampling points of the ``fl``/``gamma`` interpolation tables.
* ``d`` — Blatt-Weisskopf radius used when a particle/decay omits it.
* ``barrier`` — default barrier type used when a decay omits it.
* ``complex_tail`` — ``(magnitude_suffix, phase_suffix)`` naming the two
  real slots of a complex ck parameter (default ``("r", "i")``).  The
  AUTHORITATIVE value is the one in :mod:`tabpwa.param.naming` (the transform
  layer is a leaf and cannot import this module); :func:`scope` writes it
  there, and :func:`get` / :func:`current` read it back, so the two views
  cannot disagree.

``contextvars``-backed, so scopes are isolated per thread/task.  It imports no
third party and no other ``tabpwa`` module at import time.
"""
import contextlib
import contextvars

__all__ = ["DEFAULTS", "get", "current", "scope"]

DEFAULTS = {
    "n_interp": 2000,
    "d": 3.0,
    "barrier": "bw",
    # Documentation only: the authoritative value lives in
    # tabpwa.param.naming (the layer cannot import this module); `get` reads it.
    "complex_tail": ("r", "i"),
}

_state: "contextvars.ContextVar[dict | None]" = contextvars.ContextVar(
    "tabpwa_build_defaults", default=None)


def _overrides():
    return _state.get() or {}


def get(name, default=None):
    """Active value: the in-scope override, else the global default.

    ``complex_tail`` has TWO views because the transform layer is a leaf:
    :func:`scope` mirrors the value into :mod:`tabpwa.param.naming`, which is
    AUTHORITATIVE — so it is read first, and a direct ``set_complex_tail()``
    (even inside an open scope) is what this returns.
    """
    if name == "complex_tail":
        from .param.naming import complex_tail
        return complex_tail()
    overrides = _overrides()
    if name in overrides:
        return overrides[name]
    return DEFAULTS.get(name, default)


def current():
    """Copy of the active settings (global defaults + active overrides)."""
    return {**DEFAULTS, **_overrides(), "complex_tail": get("complex_tail")}


@contextlib.contextmanager
def scope(**kwargs):
    """Temporary override; restores the global values on exit."""
    tail_token = None
    if "complex_tail" in kwargs:
        # The transform layer is a LEAF (it imports no tabpwa module), so it
        # owns its own copy of this setting; push the scoped value into it.
        # Validate/set FIRST, so a bad value leaves no state behind.
        from .param.naming import set_complex_tail
        tail_token = set_complex_tail(kwargs["complex_tail"])
    token = _state.set({**_overrides(), **kwargs})
    try:
        yield
    finally:
        _state.reset(token)
        if tail_token is not None:
            from .param.naming import reset_complex_tail
            reset_complex_tail(tail_token)
