"""Parameter-slot NAMING: the ``(magnitude, phase)`` suffix policy.

The suffixes name the two real slots of a complex parameter (``xr`` / ``xi``
by default, or ``xrho`` / ``xphi``).  They are a *setting*, not a constant:
the host application's build-time scope (tabpwa's ``build_defaults.scope``)
pushes the active value here, and this module owns the context variable so the
transform layer stays a leaf (it imports no other module of its host package).
"""
import contextvars

DEFAULT_COMPLEX_TAIL = ("r", "i")

_TAIL = contextvars.ContextVar("param_complex_tail",
                               default=DEFAULT_COMPLEX_TAIL)


def complex_tail():
    """The active ``(magnitude_suffix, phase_suffix)`` pair."""
    return tuple(_TAIL.get())


def set_complex_tail(tail):
    """Set the suffixes for this context; returns a token for
    :func:`reset_complex_tail`."""
    t = tuple(tail)
    if len(t) != 2 or not all(isinstance(x, str) and x for x in t):
        raise ValueError(
            f"complex_tail must be two non-empty strings, got {tail!r}")
    return _TAIL.set(t)


def reset_complex_tail(token):
    _TAIL.reset(token)


def phase_name(mag_name, tail=None):
    """The phase-slot name of a magnitude-slot name (``'xr'`` -> ``'xi'``)."""
    mag, phase = tuple(tail) if tail else complex_tail()
    return mag_name[:-len(mag)] + phase if mag_name.endswith(mag) else mag_name
