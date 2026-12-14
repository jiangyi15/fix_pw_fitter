"""Illustrative plots for the registered particle models.

One call draws one model at one parameter point:

    import tabpwa
    tabpwa.plot_model("BW")

That creates a two-panel figure (Argand ``Re A`` vs ``Im A``, and ``|A|²``
vs ``m``) and returns a :class:`ModelPlot`.  **Comparing settings is just
another call** on that object::

    ax = tabpwa.plot_model("BW", params={"BW_width": 0.05}, label="0.05")
    tabpwa.plot_model("BW", ax=ax, params={"BW_width": 0.20}, label="0.20")

The same way, several **models** share one figure (each call continues the
colour cycle), and ``plot_argand`` / ``plot_intensity`` draw one panel only.

The helper carries no model knowledge: the mass grid, the constructor kwargs,
the decay-tree stand-in and the compared points are all passed in by the
caller (the documentation pages do this per model).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["DEFAULT_CONFIG", "ModelPlot", "model_curve", "plot_argand",
           "plot_intensity", "plot_model"]

#: Default mass grid ``(m_min, m_max, n_points)`` when the caller passes none.
_GRID = (0.3, 1.6, 240)

#: The common part of a config, exactly as a :class:`Fitter` reads it: the
#: decay ``res -> pip pim`` and the daughter masses.  The particle entry under
#: test is merged into ``particle["res"]``, so a caller passes only the model
#: and its own keys; the daughters (and therefore ``q0``) come from here.
DEFAULT_CONFIG = {
    "particle": {
        "res": {"J": 1, "P": -1, "mass": 0.775, "width": 0.1},
        "pip": {"J": 0, "P": -1, "mass": 0.13957039},
        "pim": {"J": 0, "P": -1, "mass": 0.1349768},
    },
    "decay": {"res": [["pip", "pim"]]},
}


def _amplitude(model, m, params):
    from .base import BaseModel

    if isinstance(model, BaseModel):
        A = np.asarray(model.amplitude(m, params or None))
    else:
        A = np.asarray(model.amp(m, params or None))
    A = A.reshape(-1)
    if A.size != len(m) or not np.all(np.isfinite(A)):
        raise ValueError(f"{model.name}: the amplitude is not finite on the "
                         f"mass grid")
    return A


def _resolve(name, config):
    """``(entry, parent)`` from a particle entry or a whole config.

    A whole config (one with ``particle:``) is what a :class:`Fitter` reads:
    the entry is ``particle[name]`` and the decay tree (``decay:``) is built
    from the same entries.  A bare particle entry is merged into
    :data:`DEFAULT_CONFIG` under ``res``, so the common parts (the daughters
    and the ``res -> pip pim`` decay) are defaults and the caller passes only
    the model and its own keys.
    """
    from ..decay_tree import Decay, Particle

    whole = bool(config) and "particle" in config
    if whole:
        particles = config["particle"]
        key = name
    else:
        particles = {particle: dict(entry) for particle, entry
                     in DEFAULT_CONFIG["particle"].items()}
        particles["res"].update({"model": name, **(config or {})})
        key = "res"
    if key not in particles:
        raise KeyError(f"config has no particle {key!r}")
    entry = dict(particles[key])
    entry.setdefault("model", name)
    parent = Particle(name, **{other: value for other, value in entry.items()
                               if other != "model"})
    decays = config.get("decay") if whole else DEFAULT_CONFIG["decay"]
    for row in (decays or {}).get(key) or []:
        if all(daughter in particles for daughter in row):
            Decay(parent, [Particle(daughter,
                                    **{other: value for other, value in
                                       particles[daughter].items()
                                       if other != "model"})
                           for daughter in row])
    return entry, (parent if parent._decays else None)


def model_curve(name, m=None, config=None, params=None):
    """``(m, A(m))`` for one particle at one parameter point.

    *config* is the particle's entry as it appears under ``particle:`` in a
    config file — ``model`` (default: *name*), ``mass``, ``width`` and the
    model's own keys (``mass_list``, ``knots``, ``points``, ``file`` …) — or a
    whole config (``particle:`` + ``decay:``), in which case the entry is
    ``particle[name]`` and the decay tree supplies the daughters the
    running-width models need for ``q0``, exactly as a :class:`Fitter` builds
    it.  *params* are runtime parameter values (default: the model's own
    defaults); *m* is the mass grid (default
    ``np.linspace(0.3, 1.6, 240)``).
    """
    from .base import ALL_MODELS, build_particle

    entry, derived = _resolve(name, config)
    if entry["model"] not in ALL_MODELS:
        raise KeyError(f"no registered particle model {entry['model']!r} "
                       f"(particle {name!r})")
    model = build_particle(name, **entry)
    if derived is not None:              # the config's decay tree (as a Fitter)
        model.register_parent(derived)
    if m is None:
        m = np.linspace(*_GRID)
    m = np.asarray(m, dtype=float)
    return m, _amplitude(model, m, params)


def _needs_log(intensities):
    """A log intensity axis when the plotted curves span >100x."""
    values = [P for P in intensities if np.size(P)]
    if not values:
        return False
    lo = min(float(np.min(P)) for P in values)
    hi = max(float(np.max(P)) for P in values)
    return lo > 0.0 and hi / lo > 100.0


def _drawn_intensities(ax):
    """``|A|²`` already plotted on *ax* (from the line data)."""
    return [np.asarray(line.get_ydata(), dtype=float)
            for line in ax.lines if len(line.get_ydata()) > 1]


def _argand(ax, m, A, normalize=False, label=None):
    """Draw one Argand curve on *ax* (extra calls overlay; the colour cycles)."""
    first = not ax.lines
    flat = float(np.ptp(A.real)) < 1e-9 and float(np.ptp(A.imag)) < 1e-9
    if normalize:
        A = A / max(float(np.max(np.abs(A))), 1e-300)
    line, = ax.plot(A.real, A.imag, lw=1.2, label=label)
    color = line.get_color()
    ax.plot([A.real[0]], [A.imag[0]], "o", ms=3, color=color)
    ax.plot([A.real[-1]], [A.imag[-1]], "s", ms=3, color=color)
    if flat and first:             # a constant amplitude: box, not data limits
        x0, y0 = float(A.real[0]), float(A.imag[0])
        ax.set_xlim(x0 - 0.5, x0 + 0.5)
        ax.set_ylim(y0 - 0.5, y0 + 0.5)
        ax.set_aspect("equal", adjustable="box")
    elif not flat:
        ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Re A")
    ax.set_ylabel("Im A")
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(fontsize=7, loc="best", framealpha=0.9)
    ax.grid(alpha=0.3)
    return color


def _intensity(ax, m, A, log=None, label=None, color=None):
    """Draw one ``|A|²`` curve on *ax*; ``log=None`` measures the axis range."""
    P = np.abs(A) ** 2
    kwargs = {} if color is None else {"color": color}
    ax.plot(m, P, lw=1.2, label=label, **kwargs)
    if log is None:
        log = _needs_log(_drawn_intensities(ax))
    ax.set_yscale("log" if log else "linear")
    ax.set_xlabel("m [GeV]")
    ax.set_ylabel("|A|²")
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(fontsize=7, loc="best", framealpha=0.9)
    ax.grid(alpha=0.3)
    return ax


def plot_argand(ax, name, m=None, config=None, params=None,
                normalize=False, label=None, title=None):
    """Draw one model's Argand curve on an existing *ax*.

    *label* names the curve in the legend (pass one when overlaying);
    *normalize* divides the curve by its own max|A|.
    """
    m, A = model_curve(name, m=m, config=config, params=params)
    _argand(ax, m, A, normalize=normalize, label=label)
    if title is not None:
        ax.set_title(title, fontsize=9)
    return ax


def plot_intensity(ax, name, m=None, config=None, params=None,
                   log=None, label=None, title=None):
    """Draw one model's intensity curve on an existing *ax*.

    ``log=None`` chooses a log axis when the plotted curves span more than two
    decades; ``log=True``/``False`` forces it.
    """
    m, A = model_curve(name, m=m, config=config, params=params)
    _intensity(ax, m, A, log=log, label=label)
    if title is not None:
        ax.set_title(title, fontsize=9)
    return ax


class ModelPlot:
    """The two panels a model was drawn into — the handle to compare on.

    ``argand`` / ``intensity`` are the `Axes`, ``figure`` is their figure; the
    object iterates as ``(argand, intensity)``.  ``plot_model`` returns one and
    accepts it back as ``ax=``, so nothing has to know what `matplotlib`
    returned::

        plot = tabpwa.plot_model("BW", config={"width": 0.05})
        tabpwa.plot_model("BW", config={"width": 0.2}, ax=plot)

    Build one around axes you already have with :meth:`from_axes`.
    """

    __slots__ = ("figure", "argand", "intensity")

    def __init__(self, figure, argand, intensity):
        self.figure = figure
        self.argand = argand
        self.intensity = intensity

    @classmethod
    def from_axes(cls, argand, intensity=None):
        """Wrap an existing Argand Axes (and optionally its intensity Axes).

        Without *intensity* the figure's other Axes is used, or one is added.
        """
        if intensity is None:
            others = [other for other in argand.figure.axes
                      if other is not argand]
            intensity = (others[0] if others
                         else argand.figure.add_subplot(1, 2, 2))
        return cls(argand.figure, argand, intensity)

    def __iter__(self):
        return iter((self.argand, self.intensity))

    def __repr__(self):
        return (f"ModelPlot(figure={self.figure!r}, argand={self.argand!r}, "
                f"intensity={self.intensity!r})")


def plot_model(name, m=None, config=None, params=None,
               normalize=False, ax=None, label=None, title=None, show=False,
               save=None):
    """Plot one particle model's Argand and intensity curves.

    Returns a :class:`ModelPlot` — the two panels (``.argand`` /
    ``.intensity``) and their ``.figure``.  With ``ax=None`` a new 1×2 figure
    is created (titled with the model name), so the returned object *is* the
    comparison handle::

        plot = tabpwa.plot_model("BW", config={"width": 0.05})
        tabpwa.plot_model("BW", config={"width": 0.2}, ax=plot)

    A second call with other ``params``/``config`` or another model compares
    on the same panels — then pass *label* to name the curve in the legend.
    *ax* is that :class:`ModelPlot` (use :meth:`ModelPlot.from_axes` to wrap
    axes you already have); anything else is a ``TypeError``.
    ``save`` is a path or a writable buffer; an ``.svg`` path gets a pinned
    hash salt and no timestamp, so rebuilds are byte-reproducible.
    *config* is the particle's config entry (or a whole config; see
    :func:`model_curve`), *params* overrides the runtime parameter values.
    *title* names the figure (default: the particle name) when this call
    creates it.  ``normalize`` divides the Argand curve by its own max|A|.
    ``show=True`` calls ``plt.show()``; the call never closes the figure (the
    caller owns it), so ``ax.figure`` stays valid for saving or further
    overlays.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    own = ax is None
    if label is None:
        label = name                 # curves name themselves by default
    if own:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2))
        plot = ModelPlot(fig, ax1, ax2)
    elif isinstance(ax, ModelPlot):
        plot = ax
        fig, ax1, ax2 = ax.figure, ax.argand, ax.intensity
    else:
        raise TypeError("ax must be a ModelPlot (the object plot_model "
                        "returns); wrap existing axes with ModelPlot.from_axes")
    m, A = model_curve(name, m=m, config=config, params=params)
    color = _argand(ax1, m, A, normalize=normalize, label=label)
    if own:
        ax1.set_title(title or name, fontsize=9)
    elif title is not None:
        ax1.set_title(title, fontsize=9)
    _intensity(ax2, m, A, label=label, color=color)
    if own:
        fig.tight_layout()
    if save is not None:
        buffer = hasattr(save, "write")
        target = save if buffer else str(save)
        fmt = ("svg" if buffer
               else Path(target).suffix.lstrip(".").lower() or "svg")
        extra = {"metadata": {"Date": None}} if fmt == "svg" else {}
        # A pinned hash salt makes the element ids reproducible, so two builds
        # produce byte-identical SVGs (the Date hint is the other churn source).
        with matplotlib.rc_context({"svg.hashsalt": "tabpwa"}):
            fig.savefig(target, format=fmt, **extra)
    if show:
        plt.show()
    return plot
